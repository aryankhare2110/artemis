"""Does training v1.8's placement on the measured per-species new shares help? (D-033)

Run from the repository root:

    python3 scripts/35_validate_species_share.py

Probe 2 measured about 40% new hyenas and 24% new leopards on the test (probe 1: 31% overall).
Rows (same ranking, same report splits):
  - v1.8 as submitted: placement trained on 31% / 31% splits
  - v1.8 with placement trained on 40% / 24% splits
Report splits use the measured 40% / 24% mix, on both rulers (groups at 0.85 and 0.72, D-030),
D-021 folds, paired. Takes about 40 minutes.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import SiftStore, load_global_features, load_tables, unit_length  # noqa: E402
from reid.keypoint_filter import FilteredCache, train_filter  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_5, v1_7, v1_8  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

REPORT_SEEDS = [100, 101, 102, 103, 104]
RULERS = (0.85, 0.72)
SHARE_OLD = {"hyena": 0.31, "leopard": 0.31}
SHARE_MEASURED = {"hyena": 0.40, "leopard": 0.24}
ROWS = {"v1.8 (placement trained 31/31)": SHARE_OLD, "v1.8, placement trained 40/24": SHARE_MEASURED}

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
    animal_ids = np.unique(ids[species == sp]); rng.shuffle(animal_ids); mid = len(animal_ids) // 2
    first_ids.extend(animal_ids[:mid]); second_ids.extend(animal_ids[mid:])
HALVES = {"A": np.flatnonzero(np.isin(ids, first_ids)), "B": np.flatnonzero(np.isin(ids, second_ids))}


def weighted(points, qs):
    return sum(TEST_MIX[sp] * points[qs == sp].mean() for sp in TEST_MIX)


RUNS = {}


def run(half, seed, tau, share, filtered):
    key = (half, seed, tau, share["hyena"])
    if key not in RUNS:
        pool, external = HALVES[half], HALVES["B" if half == "A" else "A"]
        split = make_split(train.iloc[pool].reset_index(drop=True), GROUPS[tau][pool], seed, new_share=share)
        q = pool[split.query]; g = np.concatenate((external, pool[split.gallery]))
        ranker = v1_7.Ranker().fit(X[g], ids[g], species[g])
        names, scores, inliers = ranker.rank(X[q], species[q], image_ids[q], cache, image_ids[g], cache)
        F = v1_8.placement_features(ranker, names, scores, inliers, X[q], species[q], viewpoints[q],
                                    image_ids[q], ids[g], viewpoints[g], image_ids[g], filtered)
        RUNS[key] = (F, names, split.truth, species[q])
        print(f"    ran {key} [{time.time() - T0:.0f}s]", flush=True)
    return RUNS[key]


results = {}
for fold, (tune_half, report_half) in {"A→B": ("A", "B"), "B→A": ("B", "A")}.items():
    filtered = FilteredCache(train_filter(HALVES[tune_half], X, ids, species, GROUPS[0.85], image_ids, cache), cache)
    for row, share in ROWS.items():
        tune = [run(tune_half, s, 0.85, share, filtered) for s in v1_8.TRAIN_SEEDS]
        model = v1_7.fit_placement(np.vstack([t[0] for t in tune]),
                                   np.concatenate([v1_4_new_rank.training_labels(t[1], t[2]) for t in tune]))
        for tau in RULERS:
            scores, per_species = [], {sp: [] for sp in TEST_MIX}
            for s in REPORT_SEEDS:
                F, names, truth, qs = run(report_half, s, tau, SHARE_MEASURED, filtered)
                pts = map_at_5(v1_4_new_rank.make_predictions(names, v1_7.placement_probabilities(model, F)), truth)
                scores.append(weighted(pts, qs))
                for sp in TEST_MIX:
                    per_species[sp].append(pts[qs == sp].mean())
            results[(row, fold, tau)] = np.array(scores)
            print(f"{row:<34} {fold} ruler {tau}: {np.mean(scores):.3f}  (hyena {np.mean(per_species['hyena']):.3f}, "
                  f"leopard {np.mean(per_species['leopard']):.3f})  [{time.time() - T0:.0f}s]", flush=True)
    RUNS.clear()

print("\n| Row | change 0.85 (A→B / B→A) | change 0.72, ≈ Kaggle (A→B / B→A) |")
print("|---|---:|---:|")
base = list(ROWS)[0]
for row in ROWS:
    cells = []
    for tau in RULERS:
        d = [results[(row, f, tau)] - results[(base, f, tau)] for f in ("A→B", "B→A")]
        cells.append(" / ".join(f"{x.mean():+.3f} ± {x.std(ddof=1):.3f}" for x in d))
    print(f"| {row} | {cells[0]} | {cells[1]} |")
