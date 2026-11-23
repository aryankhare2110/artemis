"""Validate v1.7 against v1.6 on the D-021 animal folds (same splits, paired).

Run from the repository root:

    python3 scripts/32_validate_v1_7.py

v1.6 is v1.7 with the additions switched off (no MLP blend, no SIFT bonus, no test
twins, logistic placement), so both rows use src/reid/models/v1_7.py, the same code
that writes the submission (scripts/20_make_submission.py v1.7).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, SiftStore, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_5, v1_7  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}

# Each row: settings applied to the v1_7 module before running.
V17 = {k: getattr(v1_7, k) for k in
       ["SIGNED_SQRT", "MLP_WEIGHT", "SIFT_GAMMA", "SHORTLIST", "N_PHOTOS", "TWINS", "PLACEMENT", "TRAIN_SEEDS"]}
ROWS = {
    "v1.6": dict(V17, SIGNED_SQRT=False, MLP_WEIGHT=0.0, SIFT_GAMMA=0.0, SHORTLIST=8, N_PHOTOS=3,
                 TWINS=False, PLACEMENT="logistic", TRAIN_SEEDS=[0, 1, 2, 3, 4]),
    "v1.7 (boosted placement)": V17,
    "v1.7, logistic placement": dict(V17, PLACEMENT="logistic"),
    "v1.7, MLP placement": dict(V17, PLACEMENT="mlp"),
    "v1.7, SIFT on 15 animals x 5 photos": dict(V17, SHORTLIST=15, N_PHOTOS=5),
}

T0 = time.time()
train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z_raw = load_global_features(train.id)
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
image_ids = train.id.to_numpy()
cache = v1_5._cache_for(SiftStore("train"))
# Splits always come from the plain descriptor, so every row is scored on the same queries.
groups = near_duplicate_groups(ids, unit_length(Z_raw))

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


FITTED, RANKED = {}, {}  # rows with the same ranking settings share the slow work


def run(X, groups, query_half, seed):
    """One split: query photos from one half, the other half stays in the catalogue."""
    fit_key = (v1_7.SIGNED_SQRT, v1_7.MLP_WEIGHT, query_half, seed)
    if fit_key not in FITTED:
        query_pool = HALVES[query_half]
        external = HALVES["B" if query_half == "A" else "A"]
        local = train.iloc[query_pool].reset_index(drop=True)
        split = make_split(local, groups[query_pool], seed, new_share=NEW_SHARE)
        q = query_pool[split.query]
        g = np.concatenate((external, query_pool[split.gallery]))
        FITTED[fit_key] = (split, q, g, v1_7.Ranker().fit(X[g], ids[g], species[g]))
    split, q, g, ranker = FITTED[fit_key]
    rank_key = fit_key + (v1_7.SIFT_GAMMA, v1_7.SHORTLIST, v1_7.N_PHOTOS)
    if rank_key not in RANKED:
        RANKED[rank_key] = ranker.rank(X[q], species[q], image_ids[q], cache, image_ids[g], cache)
    names, scores, inliers = RANKED[rank_key]
    features = v1_7.placement_features(names, scores, inliers, ids[g], species[q], viewpoints[q], X[q])
    return split.truth, species[q], names, features


results = {}
for row, settings in ROWS.items():
    for key, value in settings.items():
        setattr(v1_7, key, value)
    X = v1_7.prepare_descriptors(Z_raw)
    for fold, (tune_half, report_half) in {"A→B": ("A", "B"), "B→A": ("B", "A")}.items():
        tune = [run(X, groups, tune_half, s) for s in v1_7.TRAIN_SEEDS]
        model = v1_7.fit_placement(
            np.vstack([t[3] for t in tune]),
            np.concatenate([v1_4_new_rank.training_labels(t[2], t[0]) for t in tune]),
        )
        scores, known_first = [], []
        for s in REPORT_SEEDS:
            truth, qs, names, features = run(X, groups, report_half, s)
            guesses = v1_4_new_rank.make_predictions(names, v1_7.placement_probabilities(model, features))
            scores.append(weighted(map_at_5(guesses, truth), qs))
            known = truth != NEW
            known_first.append(np.mean(names[known, 0] == truth[known]))
        results[(row, fold)] = np.array(scores)
        print(f"{row} {fold}: {np.mean(scores):.3f} ± {np.std(scores, ddof=1):.3f}, "
              f"known animal ranked 1st {np.mean(known_first):.1%}  [{time.time() - T0:.0f}s]", flush=True)

print("\n| Model | A→B | B→A | Paired change vs v1.6 (A→B / B→A) |")
print("|---|---:|---:|---:|")
for row in ROWS:
    cells = [f"{results[(row, f)].mean():.3f} ± {results[(row, f)].std(ddof=1):.3f}" for f in ["A→B", "B→A"]]
    deltas = [results[(row, f)] - results[("v1.6", f)] for f in ["A→B", "B→A"]]
    change = " / ".join(f"{d.mean():+.3f} ± {d.std(ddof=1):.3f}" for d in deltas)
    print(f"| {row} | {cells[0]} | {cells[1]} | {change} |")
