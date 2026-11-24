"""Last ideas on top of v1.8, paired on both rulers (31/31 splits).

Run from the repository root:

    python3 scripts/36_try_last_ideas.py

Rows:
  1. v1.8
  2. + hubness inputs for placement (CSLS, Lample et al. 2018): how similar the photo is to
     its 10 / 50 nearest catalogue photos, how similar each top animal's best photo is to its
     10 nearest query photos, and CSLS-corrected scores 2s - r_query - r_animal for the top 3
  3. + placement trained on 0.85 AND 0.72 splits (different-occasion known animals too)
  4. + top 4 animals re-sorted with a bonus for filtered spot counts (0.04 * log(1 + count))
  5. all three
Takes about 1-1.5 hours.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import SiftStore, cosine, load_global_features, load_tables, unit_length  # noqa: E402
from reid.keypoint_filter import FilteredCache, match_with_inliers, train_filter  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_5, v1_7, v1_8, v2_lda  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
RULERS = (0.85, 0.72)
GAMMA = 0.04
ROWS = {  # (hubness inputs, mixed training, filtered re-rank)
    "v1.8": (False, False, False),
    "+ hubness inputs": (True, False, False),
    "+ mixed 0.85/0.72 training": (False, True, False),
    "+ filtered-spot re-rank": (False, False, True),
    "all three": (True, True, True),
}

T0 = time.time()
train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z_raw = load_global_features(train.id)
X = v1_7.prepare_descriptors(Z_raw)
ids, species = train.identity.to_numpy(), train.species.to_numpy()
viewpoints, image_ids = train.viewpoint.fillna("(missing)").to_numpy(), train.id.to_numpy()
cache = v1_5._cache_for(SiftStore("train"))
GROUPS = {tau: near_duplicate_groups(ids, unit_length(Z_raw), tau) for tau in RULERS}
rng = np.random.default_rng(2026)
first_ids, second_ids = [], []
for sp in TEST_MIX:
    a = np.unique(ids[species == sp]); rng.shuffle(a); m = len(a) // 2
    first_ids.extend(a[:m]); second_ids.extend(a[m:])
HALVES = {"A": np.flatnonzero(np.isin(ids, first_ids)), "B": np.flatnonzero(np.isin(ids, second_ids))}


def weighted(points, qs):
    return sum(TEST_MIX[sp] * points[qs == sp].mean() for sp in TEST_MIX)


def hubness_and_spots(ranker, names, q, g, filtered):
    """Per query: hubness inputs (8 columns) and filtered spot counts for the top 5 animals."""
    n = len(q)
    hub = np.zeros((n, 8), np.float32); fspots = np.zeros((n, 5), np.float32)
    qP = v2_lda.project(X[q], species[q], ranker.projectors)
    for sp, d in ranker.per_species.items():
        qi = np.flatnonzero(species[q] == sp)
        if not len(qi):
            continue
        gi = d["g"]
        photo = ((1 - v1_7.LDA_ALPHA) * cosine(X[q[qi]], ranker.gallery_X[gi])
                 + v1_7.LDA_ALPHA * cosine(qP[qi], ranker.gallery_P[gi]))
        srt = -np.sort(-photo, axis=1)
        r_q10, r_q50 = srt[:, :10].mean(1), srt[:, :50].mean(1)
        r_photo = -np.sort(-photo, axis=0)[:10].mean(0)          # each catalogue photo vs its 10 nearest queries
        a_index = {a: k for k, a in enumerate(d["animals"])}
        for li, r in enumerate(qi):
            top = [a_index[a] for a in names[r] if isinstance(a, str)]
            hub[r, 0], hub[r, 1] = r_q10[li], r_q50[li]
            q_xy, q_desc = filtered.get(image_ids[q[r]])
            for j, k in enumerate(top[:5]):
                s0, s1 = d["starts"][k], d["ends"][k]
                best = s0 + int(np.argmax(photo[li, s0:s1]))
                if j < 3:
                    hub[r, 2 + j] = r_photo[best]
                    hub[r, 5 + j] = 2 * photo[li, best] - r_q10[li] - r_photo[best]
                take = min(3, s1 - s0)
                for c in np.argpartition(-photo[li, s0:s1], take - 1)[:take]:
                    g_xy, g_desc = filtered.get(image_ids[g[gi[s0 + c]]])
                    fspots[r, j] = max(fspots[r, j], match_with_inliers(q_xy, q_desc, g_xy, g_desc)[0])
    return hub, fspots


RUNS = {}


def run(half, seed, tau, filtered):
    key = (half, seed, tau)
    if key not in RUNS:
        pool, external = HALVES[half], HALVES["B" if half == "A" else "A"]
        split = make_split(train.iloc[pool].reset_index(drop=True), GROUPS[tau][pool], seed, new_share=NEW_SHARE)
        q = pool[split.query]; g = np.concatenate((external, pool[split.gallery]))
        ranker = v1_7.Ranker().fit(X[g], ids[g], species[g])
        names, scores, inliers = ranker.rank(X[q], species[q], image_ids[q], cache, image_ids[g], cache)
        hub, fspots = hubness_and_spots(ranker, names, q, g, filtered)
        out = {}
        for rerank in (False, True):
            nm, sc, il = names.copy(), scores.copy(), inliers.copy()
            if rerank:                                   # re-sort the top 4 with the filtered-spot bonus
                bonus = sc[:, :4] + GAMMA * np.log1p(fspots[:, :4])
                order = np.argsort(-bonus, axis=1)
                nm[:, :4] = np.take_along_axis(names[:, :4], order, 1)
                sc[:, :4] = np.take_along_axis(bonus, order, 1)
                il = np.take_along_axis(inliers, order, 1)
            F = v1_8.placement_features(ranker, nm, sc, il, X[q], species[q], viewpoints[q], image_ids[q],
                                        ids[g], viewpoints[g], image_ids[g], filtered)
            out[rerank] = (F, nm)
        RUNS[key] = (out, hub, split.truth, species[q])
        print(f"    ran {key} [{time.time() - T0:.0f}s]", flush=True)
    return RUNS[key]


def rows_for(item, use_hub, rerank):
    out, hub, truth, qs = item
    F, nm = out[rerank]
    return (np.column_stack([F, hub]) if use_hub else F), nm, truth, qs


results = {}
for fold, (th, rh) in {"A→B": ("A", "B"), "B→A": ("B", "A")}.items():
    filtered = FilteredCache(train_filter(HALVES[th], X, ids, species, GROUPS[0.85], image_ids, cache), cache)
    for row, (use_hub, mixed, rerank) in ROWS.items():
        taus = (0.85, 0.72) if mixed else (0.85,)
        tune = [rows_for(run(th, s, t, filtered), use_hub, rerank) for t in taus for s in v1_8.TRAIN_SEEDS]
        model = v1_7.fit_placement(np.vstack([t[0] for t in tune]),
                                   np.concatenate([v1_4_new_rank.training_labels(t[1], t[2]) for t in tune]))
        for tau in RULERS:
            scores = []
            for s in REPORT_SEEDS:
                F, nm, truth, qs = rows_for(run(rh, s, tau, filtered), use_hub, rerank)
                pts = map_at_5(v1_4_new_rank.make_predictions(nm, v1_7.placement_probabilities(model, F)), truth)
                scores.append(weighted(pts, qs))
            results[(row, fold, tau)] = np.array(scores)
        print(f"{row:<30} {fold}: ruler 0.85 {results[(row, fold, 0.85)].mean():.3f}, "
              f"ruler 0.72 {results[(row, fold, 0.72)].mean():.3f}  [{time.time() - T0:.0f}s]", flush=True)
    RUNS.clear()

print("\n| Row | change 0.85 (A→B / B→A) | change 0.72, ≈ Kaggle (A→B / B→A) |")
print("|---|---:|---:|")
for row in ROWS:
    cells = []
    for tau in RULERS:
        d = [results[(row, f, tau)] - results[("v1.8", f, tau)] for f in ("A→B", "B→A")]
        cells.append(" / ".join(f"{x.mean():+.3f} ± {x.std(ddof=1):.3f}" for x in d))
    print(f"| {row} | {cells[0]} | {cells[1]} |")
