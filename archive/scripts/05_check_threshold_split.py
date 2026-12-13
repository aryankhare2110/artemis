"""Compare v1 thresholds with query identities kept disjoint for tuning/reporting.

Run from the repository root:

    python3 scripts/05_check_threshold_split.py

The v1 ranking model stays unchanged. Each fold tunes thresholds using queries
from one identity half and reports on the other. The opposite half remains in
the gallery; rows excluded by the existing split rules stay excluded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_knn  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
THRESHOLDS = np.round(np.arange(0.30, 0.901, 0.005), 3)
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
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


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


def make_run(query_pool, external_gallery, seed):
    local_train = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local_train, groups[query_pool], seed, new_share=NEW_SHARE)
    query_rows = query_pool[split.query]
    gallery_rows = np.concatenate((external_gallery, query_pool[split.gallery]))
    names, scores = v1_knn.top_identities(
        Z[query_rows], species[query_rows], Z[gallery_rows],
        ids[gallery_rows], species[gallery_rows],
    )
    return split.truth, names, scores, species[query_rows]


def predict(run_data, thresholds):
    truth, names, scores, query_species = run_data
    if isinstance(thresholds, dict):
        guesses = [[] for _ in query_species]
        for sp, threshold in thresholds.items():
            rows = np.flatnonzero(query_species == sp)
            for row, row_guesses in zip(
                rows, v1_knn.place_new(names[rows], scores[rows], threshold)
            ):
                guesses[row] = row_guesses
    else:
        guesses = v1_knn.place_new(names, scores, thresholds)
    return map_at_5(guesses, truth), query_species


def score(run_data, thresholds):
    points, query_species = predict(run_data, thresholds)
    return {
        "weighted": weighted(points, query_species),
        **{
            sp: points[query_species == sp].mean()
            for sp in TEST_MIX
        },
    }


def mean_std(values):
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


folds = [
    ("A tune / B report", first_half, second_half),
    ("B tune / A report", second_half, first_half),
]
print(f"New share: hyena {NEW_SHARE['hyena']:.0%}, leopard {NEW_SHARE['leopard']:.0%}")
print(f"Fixed v1 threshold: {v1_knn.THRESHOLD:.3f}")
print("Scores are report-seed MAP@5 mean ± standard deviation.")
print("| Fold | fixed v1 weighted | shared threshold (weighted MAP@5) | "
      "species thresholds H/L (weighted MAP@5) |")
print("|---|---:|---:|---:|")

for name, tune_pool, report_pool in folds:
    tune_runs = [
        make_run(tune_pool, report_pool, seed)
        for seed in TUNE_SEEDS
    ]
    report_runs = [
        make_run(report_pool, tune_pool, seed)
        for seed in REPORT_SEEDS
    ]

    tune_curves = {metric: [] for metric in ("weighted", "hyena", "leopard")}
    for candidate in THRESHOLDS:
        values = [score(run_data, candidate) for run_data in tune_runs]
        for metric in tune_curves:
            tune_curves[metric].append(np.mean([value[metric] for value in values]))

    shared_threshold = float(THRESHOLDS[int(np.argmax(tune_curves["weighted"]))])
    species_thresholds = {
        sp: float(THRESHOLDS[int(np.argmax(tune_curves[sp]))])
        for sp in TEST_MIX
    }
    fixed_scores = np.array([
        score(run_data, v1_knn.THRESHOLD)["weighted"]
        for run_data in report_runs
    ])
    shared_scores = np.array([
        score(run_data, shared_threshold)["weighted"]
        for run_data in report_runs
    ])
    species_scores = np.array([
        score(run_data, species_thresholds)["weighted"]
        for run_data in report_runs
    ])
    print(
        f"| {name} | {mean_std(fixed_scores)} | "
        f"{shared_threshold:.3f} ({mean_std(shared_scores)}) | "
        f"{species_thresholds['hyena']:.3f}/{species_thresholds['leopard']:.3f} "
        f"({mean_std(species_scores)}) |"
    )
