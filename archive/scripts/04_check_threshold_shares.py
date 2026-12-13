"""Check v1 validation sensitivity to plausible new-animal shares.

Run from the repository root:

    python3 scripts/04_check_threshold_shares.py

The v1 ranking model is unchanged. For each mix, the script tunes shared and
per-species thresholds on seeds 0-4, then reports them on seeds 100-104.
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

TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
THRESHOLDS = np.round(np.arange(0.30, 0.901, 0.005), 3)
SCENARIOS = {
    "28/28": {"hyena": 0.28, "leopard": 0.28},
    "20/40": {"hyena": 0.20, "leopard": 0.40},
    "31/31": {"hyena": 0.31, "leopard": 0.31},
    "40/24": {"hyena": 0.40, "leopard": 0.24},
    "35/35": {"hyena": 0.35, "leopard": 0.35},
}

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
groups = near_duplicate_groups(ids, Z)


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


def run(seed, new_share):
    split = make_split(train, groups, seed, new_share=new_share)
    names, scores = v1_knn.top_identities(
        Z[split.query], species[split.query], Z[split.gallery],
        ids[split.gallery], species[split.gallery],
    )
    return split, names, scores, species[split.query]


def predict(run_data, thresholds):
    split, names, scores, query_species = run_data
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
    return map_at_5(guesses, split.truth), query_species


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


print(f"Test species mix: hyena {TEST_MIX['hyena']:.1%}, leopard {TEST_MIX['leopard']:.1%}")
print(f"Fixed v1 threshold: {v1_knn.THRESHOLD:.3f}")
print("Scores are report-seed MAP@5 mean ± standard deviation.")
print("| Scenario | overall new | fixed weighted | fixed hyena | fixed leopard | "
      "shared threshold (weighted) | species thresholds H/L | species weighted |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")

for name, new_share in SCENARIOS.items():
    overall_new = sum(TEST_MIX[sp] * new_share[sp] for sp in TEST_MIX)
    tune_runs = [run(seed, new_share) for seed in TUNE_SEEDS]
    report_runs = [run(seed, new_share) for seed in REPORT_SEEDS]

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

    fixed_report = [score(run_data, v1_knn.THRESHOLD) for run_data in report_runs]
    shared_report = [score(run_data, shared_threshold) for run_data in report_runs]
    species_report = [score(run_data, species_thresholds) for run_data in report_runs]
    fixed_weighted = np.array([result["weighted"] for result in fixed_report])
    fixed_hyena = np.array([result["hyena"] for result in fixed_report])
    fixed_leopard = np.array([result["leopard"] for result in fixed_report])
    shared_weighted = np.array([result["weighted"] for result in shared_report])
    species_weighted = np.array([result["weighted"] for result in species_report])
    print(
        f"| {name} | {overall_new:.1%} | "
        f"{mean_std(fixed_weighted)} | "
        f"{mean_std(fixed_hyena)} | "
        f"{mean_std(fixed_leopard)} | "
        f"{shared_threshold:.3f} ({mean_std(shared_weighted)}) | "
        f"{species_thresholds['hyena']:.3f}/{species_thresholds['leopard']:.3f} | "
        f"{mean_std(species_weighted)} |"
    )
