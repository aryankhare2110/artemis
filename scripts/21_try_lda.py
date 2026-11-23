"""Try a PCA→LDA projection on top of v1 ranking (candidate for v2).

Run from the repository root:

    /usr/local/bin/python3 scripts/21_try_lda.py

Fits the projection on the gallery only, ranks like v1 (optionally fused with
the original cosine), retunes the new_individual threshold, and reports on the
D-021 animal folds with a 31% new share.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_knn, v2_lda  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
TUNE_SEEDS = [0, 1, 2]
REPORT_SEEDS = [100, 101, 102]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
THRESHOLDS = np.round(np.arange(0.35, 0.701, 0.025), 3)

CONFIGS = [
    # (pca_dim, lda_dim, alpha)  alpha=0 → pure original, 1 → pure LDA
    (128, 32, 0.0),
    (128, 32, 0.5),
    (128, 32, 1.0),
    (256, 64, 0.5),
    (256, 64, 1.0),
    (256, 128, 0.5),
    (512, 128, 0.5),
]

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
    mid = len(species_ids) // 2
    first_half_ids.extend(species_ids[:mid])
    second_half_ids.extend(species_ids[mid:])
first_half = np.flatnonzero(np.isin(ids, first_half_ids))
second_half = np.flatnonzero(np.isin(ids, second_half_ids))


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


def prepare_run(query_pool, external_gallery, seed, pca_dim, lda_dim, alpha):
    """Build one split and cache ranked (names, scores) for a threshold sweep."""
    local = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local, groups[query_pool], seed, new_share=NEW_SHARE)
    q = query_pool[split.query]
    g = np.concatenate((external_gallery, query_pool[split.gallery]))
    if alpha == 0.0:
        names, scores = v1_knn.top_identities(Z[q], species[q], Z[g], ids[g], species[g])
    else:
        projectors = v2_lda.fit_projectors(
            Z[g], ids[g], species[g], pca_dim=pca_dim, lda_dim=lda_dim,
        )
        qP = v2_lda.project(Z[q], species[q], projectors)
        gP = v2_lda.project(Z[g], species[g], projectors)
        names, scores = v2_lda.fused_top_identities(
            Z[q], qP, species[q], Z[g], gP, ids[g], species[g], alpha=alpha,
        )
    return {
        "truth": split.truth,
        "species": species[q],
        "names": names,
        "scores": scores,
    }


def eval_run(run, threshold):
    preds = v1_knn.place_new(run["names"], run["scores"], threshold)
    points = map_at_5(preds, run["truth"])
    w = weighted(points, run["species"])
    known = points[run["truth"] != NEW]
    new = points[run["truth"] == NEW]
    return w, float(known.mean()) if len(known) else 0.0, float(new.mean()) if len(new) else 0.0


def tune_threshold(tune_runs):
    best_t, best_s = v1_knn.THRESHOLD, -1.0
    for t in THRESHOLDS:
        mean = float(np.mean([eval_run(run, t)[0] for run in tune_runs]))
        if mean > best_s:
            best_s, best_t = mean, t
    return best_t, best_s


folds = [
    ("A→B", first_half, second_half),
    ("B→A", second_half, first_half),
]

print(f"New share 31/31. Tune seeds {TUNE_SEEDS}, report seeds {REPORT_SEEDS}.")
print("| config (pca/lda/α) | fold | thr | tune | report | known | new | Δ vs α=0 |")
print("|---|---|---:|---:|---:|---:|---:|---:|")

ref_report = {}

for pca_dim, lda_dim, alpha in CONFIGS:
    label = f"{pca_dim}/{lda_dim}/{alpha:.1f}"
    for fold_name, tune_pool, report_pool in folds:
        t0 = time.time()
        tune_runs = [
            prepare_run(tune_pool, report_pool, seed, pca_dim, lda_dim, alpha)
            for seed in TUNE_SEEDS
        ]
        thr, tune_score = tune_threshold(tune_runs)
        reports, knowns, news = [], [], []
        for seed in REPORT_SEEDS:
            run = prepare_run(report_pool, tune_pool, seed, pca_dim, lda_dim, alpha)
            w, k, n = eval_run(run, thr)
            reports.append(w)
            knowns.append(k)
            news.append(n)
        report_mean = float(np.mean(reports))
        report_std = float(np.std(reports, ddof=1)) if len(reports) > 1 else 0.0
        if alpha == 0.0:
            ref_report[fold_name] = report_mean
            delta = 0.0
        else:
            delta = report_mean - ref_report[fold_name]
        print(
            f"| {label} | {fold_name} | {thr:.3f} | {tune_score:.3f} | "
            f"{report_mean:.3f}±{report_std:.3f} | {np.mean(knowns):.3f} | "
            f"{np.mean(news):.3f} | {delta:+.3f} |  ({time.time()-t0:.0f}s)"
        )
        sys.stdout.flush()
