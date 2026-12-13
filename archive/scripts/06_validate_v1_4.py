"""Validate learned new_individual placement on disjoint query identities.

Run from the repository root:

    python3 scripts/06_validate_v1_4.py

The rank-placement model is trained on simulated queries from one identity
half and reported on the other; the fold is then reversed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_knn  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
groups = near_duplicate_groups(ids, Z)

rng = np.random.default_rng(PARTITION_SEED)
first_half_ids, second_half_ids = [], []
for sp in TEST_MIX:
    species_ids = np.unique(ids[species == sp])
    rng.shuffle(species_ids)
    midpoint = len(species_ids) // 2
    first_half_ids.extend(species_ids[:midpoint])
    second_half_ids.extend(species_ids[midpoint:])

first_half = np.flatnonzero(np.isin(ids, first_half_ids))
second_half = np.flatnonzero(np.isin(ids, second_half_ids))


def make_run(query_pool, external_gallery, seed):
    local_train = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local_train, groups[query_pool], seed, new_share=NEW_SHARE)
    query_rows = query_pool[split.query]
    gallery_rows = np.concatenate((external_gallery, query_pool[split.gallery]))
    names, scores = v1_knn.top_identities(
        Z[query_rows], species[query_rows], Z[gallery_rows],
        ids[gallery_rows], species[gallery_rows],
    )
    candidate_counts = v1_4_new_rank.candidate_counts(names, ids[gallery_rows])
    features = v1_4_new_rank.build_features(
        scores, candidate_counts, species[query_rows], viewpoints[query_rows]
    )
    return {
        "truth": split.truth,
        "names": names,
        "scores": scores,
        "species": species[query_rows],
        "features": features,
    }


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


def mean_std(values):
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


folds = [
    ("A tune / B report", first_half, second_half),
    ("B tune / A report", second_half, first_half),
]
print(f"New share: hyena {NEW_SHARE['hyena']:.0%}, leopard {NEW_SHARE['leopard']:.0%}")
print("Scores are report-seed MAP@5 mean ± standard deviation.")
print("| Fold | training queries | v1 weighted | v1.4 weighted | paired change | v1.4 H/L | "
      "new at ranks 1-5 |")
print("|---|---:|---:|---:|---:|---:|---|")

for name, tune_pool, report_pool in folds:
    tune_runs = [make_run(tune_pool, report_pool, seed) for seed in TUNE_SEEDS]
    report_runs = [make_run(report_pool, tune_pool, seed) for seed in REPORT_SEEDS]
    model = v1_4_new_rank.fit(
        np.vstack([run["features"] for run in tune_runs]),
        np.concatenate([
            v1_4_new_rank.training_labels(run["names"], run["truth"])
            for run in tune_runs
        ]),
    )

    baseline, learned = [], []
    species_scores = {sp: [] for sp in TEST_MIX}
    rank_counts = np.zeros(5, dtype=np.int64)
    n_queries = 0
    for run in report_runs:
        old_guesses = v1_knn.place_new(run["names"], run["scores"])
        probabilities = v1_4_new_rank.class_probabilities(model, run["features"])
        new_guesses = v1_4_new_rank.make_predictions(run["names"], probabilities)
        old_points = map_at_5(old_guesses, run["truth"])
        new_points = map_at_5(new_guesses, run["truth"])
        baseline.append(weighted(old_points, run["species"]))
        learned.append(weighted(new_points, run["species"]))
        for sp in TEST_MIX:
            species_scores[sp].append(new_points[run["species"] == sp].mean())
        positions = v1_4_new_rank.choose_new_positions(probabilities)
        rank_counts += np.bincount(positions - 1, minlength=5)
        n_queries += len(positions)

    baseline = np.asarray(baseline)
    learned = np.asarray(learned)
    delta = learned - baseline
    rank_share = rank_counts / n_queries
    print(
        f"| {name} | {sum(len(run['truth']) for run in tune_runs):,} | "
        f"{mean_std(baseline)} | {mean_std(learned)} | "
        f"{delta.mean():+.3f} ± {delta.std(ddof=1):.3f} | "
        f"{mean_std(np.asarray(species_scores['hyena']))} / "
        f"{mean_std(np.asarray(species_scores['leopard']))} | "
        f"{', '.join(f'{share:.0%}' for share in rank_share)} |"
    )
