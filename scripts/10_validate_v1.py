"""Validate the v1 baseline locally (no Kaggle needed).

Run from the repository root:

    python3 scripts/10_validate_v1.py

Steps:
  1. Build the near-duplicate groups once (D-012).
  2. TUNE: on validation seeds 0-4, try thresholds 0.30-0.90 and keep the one
     with the best MAP@5 weighted to the test's species mix.
  3. REPORT: on *different* seeds (100-104), score v1 with that threshold and
     print the breakdown table that goes into PROJECT.md (v1 section).
  4. MISTAKES: sort every lost point into a kind of mistake and print examples.

Using different seeds for tuning and reporting keeps the reported score
honest: the threshold was not chosen on the exact splits we report.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, SiftStore, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_knn  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
THRESHOLDS = np.round(np.arange(0.30, 0.901, 0.005), 3)

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()   # leopard .564, hyena .436
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoint = train.viewpoint.fillna("(missing)").to_numpy()
groups = near_duplicate_groups(ids, Z)


def run(seed):
    """Split + identity ranking for one seed (threshold-independent part)."""
    s = make_split(train, groups, seed)
    names, scores = v1_knn.top_identities(Z[s.query], species[s.query], Z[s.gallery],
                                          ids[s.gallery], species[s.gallery])
    return s, names, scores


def weighted(points, sp):
    return sum(TEST_MIX[k] * points[sp == k].mean() for k in TEST_MIX)


# --------------------------------------------------------------------------
# 1. Tune the threshold
# --------------------------------------------------------------------------
tune_runs = [run(seed) for seed in TUNE_SEEDS]
curve = []
for t in THRESHOLDS:
    per_seed, per_sp = [], {k: [] for k in TEST_MIX}
    for s, names, scores in tune_runs:
        pts = map_at_5(v1_knn.place_new(names, scores, t), s.truth)
        sp = species[s.query]
        per_seed.append(weighted(pts, sp))
        for k in TEST_MIX:
            per_sp[k].append(pts[sp == k].mean())
    curve.append(dict(t=t, weighted=np.mean(per_seed),
                      **{k: np.mean(v) for k, v in per_sp.items()}))
curve = pd.DataFrame(curve)
best = curve.loc[curve.weighted.idxmax()]
print("== TUNING (seeds 0-4) ==")
print(f"best threshold overall: {best.t:.3f}  (test-mix weighted MAP@5 {best.weighted:.4f})")
for k in TEST_MIX:
    b = curve.loc[curve[k].idxmax()]
    print(f"best threshold for {k:7s} alone: {b.t:.3f}  (its MAP@5 {b[k]:.4f}; "
          f"with the shared threshold: {curve.loc[curve.weighted.idxmax(), k]:.4f})")
print("weighted MAP@5 near the best threshold:",
      ", ".join(f"{r.t:.2f}->{r.weighted:.3f}" for r in curve.iloc[::10].itertuples()))
T = float(best.t)
if abs(T - v1_knn.THRESHOLD) > 1e-9:
    print(f"!! update THRESHOLD in src/reid/models/v1_knn.py: {v1_knn.THRESHOLD} -> {T}")

# --------------------------------------------------------------------------
# 2. Report on separate seeds
# --------------------------------------------------------------------------
rows = {}


def add(name, value):
    rows.setdefault(name, []).append(value)


report = []
for seed in REPORT_SEEDS:
    s, names, scores = run(seed)
    guesses = v1_knn.place_new(names, scores, T)
    pts = map_at_5(guesses, s.truth)
    probe = map_at_5([[NEW]] * len(s.truth), s.truth)
    sp = species[s.query]
    is_new = s.truth == NEW
    add(("All validation queries", None), (pts.mean(), len(pts)))
    add(("Weighted to test species mix (56% leopard / 44% hyena)", None),
        (weighted(pts, sp), len(pts)))
    for k in ["hyena", "leopard"]:
        add((f"Species: {k}", None), (pts[sp == k].mean(), (sp == k).sum()))
    add(("Known animals", None), (pts[~is_new].mean(), (~is_new).sum()))
    add(("New animals", None), (pts[is_new].mean(), is_new.sum()))
    for lo, hi, label in [(1, 2, "1-2"), (3, 10, "3-10"), (11, 10**9, "11+")]:
        m = ~is_new & (s.n_in_gallery >= lo) & (s.n_in_gallery <= hi)
        add((f"Known animals with {label} photos in the gallery", None), (pts[m].mean(), m.sum()))
    add(("Reference: probe (new_individual for everyone)", None),
        (weighted(probe, sp), len(pts)))
    for k in ["hyena", "leopard"]:
        first_new = np.array([g[0] == NEW for g in guesses])[sp == k].mean()
        add((f"(not a score) share of {k} queries with new_individual first", None),
            (first_new, (sp == k).sum()))
    report.append((s, names, scores, guesses, pts))

print(f"\n== v1 VALIDATION (threshold {T:.3f}, seeds {REPORT_SEEDS[0]}-{REPORT_SEEDS[-1]}) ==")
print("| Group | MAP@5 (mean ± std over 5 seeds) | Queries per seed |")
print("|---|---|---|")
for (name, _), vals in rows.items():
    v = np.array([a for a, _ in vals])
    n = np.mean([b for _, b in vals])
    print(f"| {name} | {v.mean():.3f} ± {v.std(ddof=1):.3f} | {n:,.0f} |")

# --------------------------------------------------------------------------
# 3. Mistakes: where do the lost points go?
# --------------------------------------------------------------------------
sift = SiftStore("train")
n_kp = np.array([len(sift.get(i)[0]) for i in train.id])
lost = {}
examples = {}
extra = []
for s, names, scores, guesses, pts in report:
    is_new = s.truth == NEW
    said_new = scores[:, 0] < T
    gal_ids = ids[s.gallery]
    gal_vp = viewpoint[s.gallery]
    for j, q in enumerate(s.query):
        miss = 1 - pts[j]
        true_id = s.truth[j]
        if is_new[j]:
            kind = "B. New animal judged as known (new_individual only 2nd)" if not said_new[j] \
                else None
        elif said_new[j]:
            kind = "A. Known animal judged as new (best match below threshold)"
        else:
            kind = "C. Known animal, a different animal ranked above it"
        # side facts for the known-animal mistakes
        same_vp_in_gallery = (not is_new[j]) and np.any((gal_ids == true_id) &
                                                       (gal_vp == viewpoint[q]))
        extra.append(dict(new=is_new[j], pts=pts[j], same_vp=same_vp_in_gallery,
                          few_kp=n_kp[q] < 50, missing_vp=viewpoint[q] == "(missing)",
                          n_gal=s.n_in_gallery[j], sp=species[q]))
        if kind and miss > 0:
            lost[kind] = lost.get(kind, 0) + miss
            examples.setdefault(kind, []).append(
                (train.id[q], species[q], viewpoint[q], true_id, " ".join(guesses[j]),
                 float(scores[j, 0]), int(s.n_in_gallery[j])))
total_lost = sum(lost.values())
print("\n== WHERE THE LOST POINTS GO (all 5 report seeds) ==")
for kind in sorted(lost):
    print(f"{kind}: {lost[kind] / total_lost:.1%} of lost points "
          f"({len(examples[kind]):,} queries)")
rng = np.random.default_rng(0)
for kind in sorted(examples):
    print(f"\nExamples - {kind}")
    ex = examples[kind]
    for i in rng.choice(len(ex), size=min(4, len(ex)), replace=False):
        e = ex[i]
        print(f"  {e[0]} {e[1]:7s} view={e[2]:10s} truth={e[3]:14s} "
              f"best sim={e[5]:.3f} gallery photos of truth={e[6]:3d}  guesses: {e[4]}")

x = pd.DataFrame(extra)
k = x[~x.new]
print("\n== SIDE FACTS (known-animal queries) ==")
print(f"gallery has a photo of the true animal from the SAME viewpoint: "
      f"MAP@5 {k[k.same_vp].pts.mean():.3f} ({k.same_vp.mean():.1%} of queries); "
      f"NO same-viewpoint photo: {k[~k.same_vp].pts.mean():.3f}")
print(f"query has <50 SIFT keypoints: MAP@5 {k[k.few_kp].pts.mean():.3f} "
      f"({k.few_kp.mean():.1%} of queries); otherwise {k[~k.few_kp].pts.mean():.3f}")
print(f"query viewpoint missing: MAP@5 {k[k.missing_vp].pts.mean():.3f} "
      f"({k.missing_vp.mean():.1%}); otherwise {k[~k.missing_vp].pts.mean():.3f}")
n_ = x[x.new]
print(f"new-animal queries with <50 keypoints: MAP@5 {n_[n_.few_kp].pts.mean():.3f}; "
      f"otherwise {n_[~n_.few_kp].pts.mean():.3f}")

# Do the wrong top-1 guesses favour animals with many photos?
photos_per_animal = train.identity.value_counts()
big = set(photos_per_animal[photos_per_animal >= 51].index)
wrong_top1_big, wrong_top1 = 0, 0
for s, names, scores, guesses, pts in report:
    for j in range(len(s.query)):
        if names[j, 0] != s.truth[j]:   # top-ranked animal is not the right answer
            wrong_top1 += 1
            wrong_top1_big += names[j, 0] in big
gallery_share_big = np.mean([np.isin(ids[s.gallery], list(big)).mean() for s, *_ in report])
print(f"\nwhen the top-ranked animal is wrong, it is one of the {len(big)} animals with 51+ "
      f"photos in {wrong_top1_big / wrong_top1:.1%} of cases "
      f"(they are {len(big) / photos_per_animal.size:.1%} of animals, "
      f"{gallery_share_big:.1%} of gallery photos)")

# --------------------------------------------------------------------------
# 4. How much does the best threshold depend on the assumed share of new animals?
# --------------------------------------------------------------------------
print("\n== THRESHOLD vs ASSUMED NEW-ANIMAL SHARE (seeds 0-4) ==")
# 31% / 31% = the probe's public score (submission #1, 0.31113), split evenly across species
# because the probe gives one combined number.
for shares in [{"hyena": 0.25, "leopard": 0.45}, {"hyena": 0.31, "leopard": 0.31},
               {"hyena": 0.40, "leopard": 0.60}, {"hyena": 0.55, "leopard": 0.75}]:
    runs = []
    for seed in TUNE_SEEDS:
        s = make_split(train, groups, seed, new_share=shares)
        nm, sc = v1_knn.top_identities(Z[s.query], species[s.query], Z[s.gallery],
                                       ids[s.gallery], species[s.gallery])
        runs.append((s, nm, sc))
    res = []
    for t in THRESHOLDS:
        res.append(np.mean([weighted(map_at_5(v1_knn.place_new(nm, sc, t), s.truth),
                                     species[s.query]) for s, nm, sc in runs]))
    res = np.array(res)
    i = res.argmax()
    j = np.where(THRESHOLDS == T)[0][0]
    print(f"new share hyena {shares['hyena']:.0%} / leopard {shares['leopard']:.0%}: "
          f"best threshold {THRESHOLDS[i]:.3f} (MAP@5 {res[i]:.3f}); "
          f"with v1's {T:.3f}: {res[j]:.3f}")
