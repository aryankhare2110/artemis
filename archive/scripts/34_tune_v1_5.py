"""Tune v1.8's untuned settings, paired against v1.8 on both rulers.

Run from the repository root:

    python3 scripts/34_tune_v1_5.py

Rows change one setting each:
  - boosted-tree placement: learning rate / number of trees, tree size, leaf size, L2
  - keypoint filter: keep 30% of keypoints instead of 50%
  - PLDA: 100 or 250 PCA dimensions instead of 150
Same D-021 folds, placement trained on 0.85 splits, reported on 0.85 and 0.72 (D-030).
Takes about an hour.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid import keypoint_filter  # noqa: E402
from reid.data import SiftStore, load_global_features, load_tables, unit_length  # noqa: E402
from reid.keypoint_filter import FilteredCache, train_filter  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_5, v1_7, v1_8  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
RULERS = (0.85, 0.72)
BASE_HGB = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)

# name -> (feature variant, placement settings)
ROWS = {
    "v1.8": ("base", {}),
    "trees: learning rate 0.03, 500 trees": ("base", dict(learning_rate=0.03, max_iter=500)),
    "trees: learning rate 0.1, 150 trees": ("base", dict(learning_rate=0.1, max_iter=150)),
    "trees: 7 leaves": ("base", dict(max_leaf_nodes=7)),
    "trees: 31 leaves": ("base", dict(max_leaf_nodes=31)),
    "trees: min 80 per leaf, L2 3": ("base", dict(min_samples_leaf=80, l2_regularization=3.0)),
    "filter keeps 30%": ("keep30", {}),
    "PLDA 100 dims": ("plda100", {}),
    "PLDA 250 dims": ("plda250", {}),
}
VARIANTS = {"base": (0.5, 150), "keep30": (0.3, 150), "plda100": (0.5, 100), "plda250": (0.5, 250)}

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


RANKED, FEATS = {}, {}


def features(half, seed, tau, variant, caches):
    key = (half, seed, tau)
    if key not in RANKED:
        pool, external = HALVES[half], HALVES["B" if half == "A" else "A"]
        split = make_split(train.iloc[pool].reset_index(drop=True), GROUPS[tau][pool], seed, new_share=NEW_SHARE)
        q = pool[split.query]; g = np.concatenate((external, pool[split.gallery]))
        ranker = v1_7.Ranker().fit(X[g], ids[g], species[g])
        out = ranker.rank(X[q], species[q], image_ids[q], cache, image_ids[g], cache)
        RANKED[key] = (split, q, g, ranker, out)
        print(f"    ranked {key} [{time.time() - T0:.0f}s]", flush=True)
    fkey = key + (variant,)
    if fkey not in FEATS:
        split, q, g, ranker, (names, scores, inliers) = RANKED[key]
        keep, dims = VARIANTS[variant]
        keypoint_filter.KEEP_FRACTION, v1_8.PLDA_DIM = keep, dims
        F = v1_8.placement_features(ranker, names, scores, inliers, X[q], species[q], viewpoints[q],
                                    image_ids[q], ids[g], viewpoints[g], image_ids[g], caches[keep])
        FEATS[fkey] = (F, names, split.truth, species[q])
    return FEATS[fkey]


def fit(F, y, settings):
    return HistGradientBoostingClassifier(random_state=0, **{**BASE_HGB, **settings}).fit(F, y)


def probabilities(model, F):
    P = np.zeros((len(F), v1_4_new_rank.N_CLASSES))
    P[:, model.classes_.astype(int)] = model.predict_proba(F)
    return P


results = {}
for fold, (tune_half, report_half) in {"A→B": ("A", "B"), "B→A": ("B", "A")}.items():
    filter_model = train_filter(HALVES[tune_half], X, ids, species, GROUPS[0.85], image_ids, cache)
    caches = {}
    for keep in {0.5, 0.3}:
        keypoint_filter.KEEP_FRACTION = keep
        caches[keep] = FilteredCache(filter_model, cache)
    for row, (variant, settings) in ROWS.items():
        tune = [features(tune_half, s, 0.85, variant, caches) for s in v1_8.TRAIN_SEEDS]
        model = fit(np.vstack([t[0] for t in tune]),
                    np.concatenate([v1_4_new_rank.training_labels(t[1], t[2]) for t in tune]), settings)
        for tau in RULERS:
            scores = []
            for s in REPORT_SEEDS:
                F, names, truth, qs = features(report_half, s, tau, variant, caches)
                guesses = v1_4_new_rank.make_predictions(names, probabilities(model, F))
                scores.append(weighted(map_at_5(guesses, truth), qs))
            results[(row, fold, tau)] = np.array(scores)
        print(f"{row:<40} {fold}: ruler 0.85 {results[(row, fold, 0.85)].mean():.3f}, "
              f"ruler 0.72 {results[(row, fold, 0.72)].mean():.3f}  [{time.time() - T0:.0f}s]", flush=True)
    RANKED.clear(); FEATS.clear()

print("\n| Row | change 0.85 (A→B / B→A) | change 0.72, ≈ Kaggle (A→B / B→A) |")
print("|---|---:|---:|")
for row in ROWS:
    cells = []
    for tau in RULERS:
        d = [results[(row, f, tau)] - results[("v1.8", f, tau)] for f in ("A→B", "B→A")]
        cells.append(" / ".join(f"{x.mean():+.3f} ± {x.std(ddof=1):.3f}" for x in d))
    print(f"| {row} | {cells[0]} | {cells[1]} |")
