"""Best LDA fusion + v1.4 new_individual placement.

Run from the repository root:

    /usr/local/bin/python3 scripts/22_try_lda_v1_4.py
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
from reid.models import v1_4_new_rank, v1_knn, v2_lda  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}

# From script 21: 512/128/0.5 was best; sweep nearby alphas and dims.
CONFIGS = [
    ("v1", None, None, 0.0),
    ("lda", 512, 128, 0.35),
    ("lda", 512, 128, 0.50),
    ("lda", 512, 128, 0.65),
    ("lda", 768, 128, 0.50),
    ("lda", 512, 200, 0.50),
]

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
    mid = len(species_ids) // 2
    first_half_ids.extend(species_ids[:mid])
    second_half_ids.extend(species_ids[mid:])
first_half = np.flatnonzero(np.isin(ids, first_half_ids))
second_half = np.flatnonzero(np.isin(ids, second_half_ids))


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


def prepare_run(query_pool, external_gallery, seed, pca_dim, lda_dim, alpha):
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
    counts = v1_4_new_rank.candidate_counts(names, ids[g])
    features = v1_4_new_rank.build_features(scores, counts, species[q], viewpoints[q])
    return {
        "truth": split.truth,
        "species": species[q],
        "names": names,
        "scores": scores,
        "features": features,
    }


def eval_v1(run, threshold=v1_knn.THRESHOLD):
    preds = v1_knn.place_new(run["names"], run["scores"], threshold)
    return weighted(map_at_5(preds, run["truth"]), run["species"])


def eval_v1_4(run, model):
    probs = v1_4_new_rank.class_probabilities(model, run["features"])
    preds = v1_4_new_rank.make_predictions(run["names"], probs)
    points = map_at_5(preds, run["truth"])
    known = points[run["truth"] != NEW]
    new = points[run["truth"] == NEW]
    return (
        weighted(points, run["species"]),
        float(known.mean()) if len(known) else 0.0,
        float(new.mean()) if len(new) else 0.0,
    )


folds = [
    ("A→B", first_half, second_half),
    ("B→A", second_half, first_half),
]

print("31/31 new. Full D-021 seeds. Ranking = LDA fusion; placement = v1.4.")
print("| config | fold | v1-place | v1.4-place | known | new | Δv1.4 vs v1-cfg |")
print("|---|---|---:|---:|---:|---:|---:|")

for kind, pca_dim, lda_dim, alpha in CONFIGS:
    label = "v1" if kind == "v1" else f"lda {pca_dim}/{lda_dim}/α={alpha:.2f}"
    for fold_name, tune_pool, report_pool in folds:
        t0 = time.time()
        tune_runs = [
            prepare_run(tune_pool, report_pool, s, pca_dim, lda_dim, alpha)
            for s in TUNE_SEEDS
        ]
        report_runs = [
            prepare_run(report_pool, tune_pool, s, pca_dim, lda_dim, alpha)
            for s in REPORT_SEEDS
        ]
        model = v1_4_new_rank.fit(
            np.vstack([r["features"] for r in tune_runs]),
            np.concatenate([
                v1_4_new_rank.training_labels(r["names"], r["truth"]) for r in tune_runs
            ]),
        )
        v1_scores = [eval_v1(r) for r in report_runs]
        v1_4 = [eval_v1_4(r, model) for r in report_runs]
        v1_4_w = np.array([x[0] for x in v1_4])
        print(
            f"| {label} | {fold_name} | {np.mean(v1_scores):.3f}±{np.std(v1_scores, ddof=1):.3f} | "
            f"{v1_4_w.mean():.3f}±{v1_4_w.std(ddof=1):.3f} | "
            f"{np.mean([x[1] for x in v1_4]):.3f} | {np.mean([x[2] for x in v1_4]):.3f} | "
            f"{v1_4_w.mean() - np.mean(v1_scores):+.3f} |  ({time.time()-t0:.0f}s)"
        )
        sys.stdout.flush()
