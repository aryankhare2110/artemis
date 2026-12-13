"""Validate v1.8 against v1.7 on the D-021 folds, on both rulers (paired).

Run from the repository root:

    python3 scripts/33_validate_v1_5.py

Placement models are trained on splits grouped at 0.85, as for the submissions. Every row
is reported on report splits grouped at 0.85 (old ruler) and at 0.72 (test-like ruler,
which tracks Kaggle within about 0.01-0.015, D-030). The keypoint filter for fold X→Y is
trained only on catalogue photos of half X. Takes about 30 minutes.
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

PARTITION_SEED = 2026
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
RULERS = (0.85, 0.72)

T0 = time.time()
train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z_raw = load_global_features(train.id)
X = v1_7.prepare_descriptors(Z_raw)
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
image_ids = train.id.to_numpy()
cache = v1_5._cache_for(SiftStore("train"))
GROUPS = {tau: near_duplicate_groups(ids, unit_length(Z_raw), tau) for tau in RULERS}

rng = np.random.default_rng(PARTITION_SEED)
first_ids, second_ids = [], []
for sp in TEST_MIX:
    animal_ids = np.unique(ids[species == sp])
    rng.shuffle(animal_ids)
    mid = len(animal_ids) // 2
    first_ids.extend(animal_ids[:mid])
    second_ids.extend(animal_ids[mid:])
HALVES = {"A": np.flatnonzero(np.isin(ids, first_ids)), "B": np.flatnonzero(np.isin(ids, second_ids))}


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


RUNS = {}


def run(half, seed, tau, filtered_cache):
    """Rank one split with v1.7's ranker and compute v1.7 and v1.8 placement inputs."""
    key = (half, seed, tau)
    if key not in RUNS:
        pool, external = HALVES[half], HALVES["B" if half == "A" else "A"]
        groups = GROUPS[tau]
        split = make_split(train.iloc[pool].reset_index(drop=True), groups[pool], seed, new_share=NEW_SHARE)
        q = pool[split.query]
        g = np.concatenate((external, pool[split.gallery]))
        ranker = v1_7.Ranker().fit(X[g], ids[g], species[g])
        names, scores, inliers = ranker.rank(X[q], species[q], image_ids[q], cache, image_ids[g], cache)
        f17 = v1_7.placement_features(names, scores, inliers, ids[g], species[q], viewpoints[q], X[q])
        f18 = v1_8.placement_features(ranker, names, scores, inliers, X[q], species[q], viewpoints[q],
                                      image_ids[q], ids[g], viewpoints[g], image_ids[g], filtered_cache)
        RUNS[key] = (split.truth, species[q], names, f17, f18)
        print(f"    ran {key} [{time.time() - T0:.0f}s]", flush=True)
    return RUNS[key]


ROWS = {"v1.7": (v1_7.TRAIN_SEEDS, 3), "v1.8": (v1_8.TRAIN_SEEDS, 4)}  # (training splits, feature column in run())
results = {}
for fold, (tune_half, report_half) in {"A→B": ("A", "B"), "B→A": ("B", "A")}.items():
    filt = FilteredCache(train_filter(HALVES[tune_half], X, ids, species, GROUPS[0.85], image_ids, cache), cache)
    for row, (seeds, col) in ROWS.items():
        tune = [run(tune_half, s, 0.85, filt) for s in seeds]
        model = v1_7.fit_placement(np.vstack([t[col] for t in tune]),
                                   np.concatenate([v1_4_new_rank.training_labels(t[2], t[0]) for t in tune]))
        for tau in RULERS:
            scores = []
            for s in REPORT_SEEDS:
                truth, qs, names, *feats = run(report_half, s, tau, filt)
                probs = v1_7.placement_probabilities(model, feats[col - 3])
                scores.append(weighted(map_at_5(v1_4_new_rank.make_predictions(names, probs), truth), qs))
            results[(row, fold, tau)] = np.array(scores)
        print(f"{row} {fold}: ruler 0.85 {results[(row, fold, 0.85)].mean():.3f}, "
              f"ruler 0.72 {results[(row, fold, 0.72)].mean():.3f}  [{time.time() - T0:.0f}s]", flush=True)
    RUNS.clear()

print("\n| Model | 0.85 A→B | 0.85 B→A | change 0.85 | 0.72 A→B | 0.72 B→A | change 0.72 (≈ Kaggle) |")
print("|---|---:|---:|---:|---:|---:|---:|")
for row in ROWS:
    cells = []
    for tau in RULERS:
        v = [results[(row, f, tau)] for f in ("A→B", "B→A")]
        b = [results[("v1.7", f, tau)] for f in ("A→B", "B→A")]
        cells += [f"{v[0].mean():.3f} ± {v[0].std(ddof=1):.3f}", f"{v[1].mean():.3f} ± {v[1].std(ddof=1):.3f}",
                  " / ".join(f"{(x - y).mean():+.3f} ± {(x - y).std(ddof=1):.3f}" for x, y in zip(v, b))]
    print(f"| {row} | " + " | ".join(cells) + " |")
