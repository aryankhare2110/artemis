"""Query expansion / database-side augmentation on LDA-fused scores.

1. QE: average the query with its top-m gallery photos, re-rank.
2. AQE: average the query with top-m photos of its top-1 animal only.
3. Dual: expand both query and each animal's prototype.

Then v1.4 placement. Run:

    /usr/local/bin/python3 scripts/25_try_query_expansion.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, cosine, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_knn, v2_lda  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
TUNE_SEEDS = [0, 1, 2]
REPORT_SEEDS = [100, 101, 102]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
PCA_DIM, LDA_DIM, ALPHA = 512, 128, 0.5

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
groups = near_duplicate_groups(ids, Z)

rng = np.random.default_rng(PARTITION_SEED)
first_ids, second_ids = [], []
for sp in TEST_MIX:
    sid = np.unique(ids[species == sp])
    rng.shuffle(sid)
    mid = len(sid) // 2
    first_ids.extend(sid[:mid])
    second_ids.extend(sid[mid:])
first_half = np.flatnonzero(np.isin(ids, first_ids))
second_half = np.flatnonzero(np.isin(ids, second_ids))


def weighted(points, qs):
    return sum(TEST_MIX[sp] * points[qs == sp].mean() for sp in TEST_MIX)


def fused_photo_sims(qZ, qP, gZ, gP):
    return (1 - ALPHA) * cosine(qZ, gZ) + ALPHA * cosine(qP, gP)


def rank_from_sims(S, gallery_ids, gallery_species, query_species, k=5):
    n = len(S)
    names = np.empty((n, k), dtype=object)
    scores = np.full((n, k), -np.inf, dtype=np.float32)
    # S is (n_query, n_gallery) but gallery may be mixed species — handle per species
    for sp in np.unique(query_species):
        q = np.where(query_species == sp)[0]
        g = np.where(gallery_species == sp)[0]
        g = g[np.argsort(gallery_ids[g], kind="stable")]
        animals, starts = np.unique(gallery_ids[g], return_index=True)
        best = np.maximum.reduceat(S[np.ix_(q, g)], starts, axis=1)
        kk = min(k, len(animals))
        top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
        top_scores = np.take_along_axis(best, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        names[q, :kk] = animals[top]
        scores[q, :kk] = np.take_along_axis(top_scores, order, axis=1)
    return names, scores


def expand_queries(qZ, qP, gZ, gP, gallery_ids, gallery_species, query_species, mode, m):
    """Return expanded (qZ_e, qP_e) unit-length."""
    S = fused_photo_sims(qZ, qP, gZ, gP)
    qZ_e = qZ.copy()
    qP_e = qP.copy()
    for i in range(len(qZ)):
        sp = query_species[i]
        g = np.where(gallery_species == sp)[0]
        sims = S[i, g]
        if mode == "qe":
            take = min(m, len(g))
            choice = np.argpartition(-sims, take - 1)[:take]
            photos_Z = gZ[g[choice]]
            photos_P = gP[g[choice]]
        elif mode == "aqe":
            # top animal's top-m photos
            g_sorted = g[np.argsort(gallery_ids[g], kind="stable")]
            animals, starts = np.unique(gallery_ids[g_sorted], return_index=True)
            best = np.maximum.reduceat(S[i:i+1, g_sorted], starts, axis=1)[0]
            top_animal = animals[np.argmax(best)]
            photos = g[gallery_ids[g] == top_animal]
            ps = S[i, photos]
            take = min(m, len(photos))
            choice = np.argpartition(-ps, take - 1)[:take]
            photos_Z = gZ[photos[choice]]
            photos_P = gP[photos[choice]]
        else:
            raise ValueError(mode)
        qZ_e[i] = unit_length((qZ[i] + photos_Z.sum(0)).reshape(1, -1))[0]
        qP_e[i] = unit_length((qP[i] + photos_P.sum(0)).reshape(1, -1))[0]
    return qZ_e, qP_e


CONFIGS = [
    ("baseline", None, 0),
    ("qe", "qe", 1),
    ("qe", "qe", 3),
    ("qe", "qe", 5),
    ("aqe", "aqe", 1),
    ("aqe", "aqe", 3),
    ("aqe", "aqe", 5),
]


def prepare(query_pool, external, seed, mode, m):
    local = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local, groups[query_pool], seed, new_share=NEW_SHARE)
    q = query_pool[split.query]
    g = np.concatenate((external, query_pool[split.gallery]))
    projectors = v2_lda.fit_projectors(Z[g], ids[g], species[g], PCA_DIM, LDA_DIM)
    qP = v2_lda.project(Z[q], species[q], projectors)
    gP = v2_lda.project(Z[g], species[g], projectors)
    qZ, gZ = Z[q], Z[g]
    if mode is not None:
        qZ, qP = expand_queries(
            qZ, qP, gZ, gP, ids[g], species[g], species[q], mode, m,
        )
    S = fused_photo_sims(qZ, qP, gZ, gP)
    names, scores = rank_from_sims(S, ids[g], species[g], species[q])
    counts = v1_4_new_rank.candidate_counts(names, ids[g])
    feats = v1_4_new_rank.build_features(scores, counts, species[q], viewpoints[q])
    return {"truth": split.truth, "species": species[q], "names": names,
            "features": feats}


folds = [("A→B", first_half, second_half), ("B→A", second_half, first_half)]
print("| config | fold | MAP@5 | known | new |")
print("|---|---|---:|---:|---:|")

for fold_name, tune_pool, report_pool in folds:
    for label, mode, m in CONFIGS:
        name = label if mode is None else f"{mode}-m{m}"
        t0 = time.time()
        tune = [prepare(tune_pool, report_pool, s, mode, m) for s in TUNE_SEEDS]
        report = [prepare(report_pool, tune_pool, s, mode, m) for s in REPORT_SEEDS]
        model = v1_4_new_rank.fit(
            np.vstack([r["features"] for r in tune]),
            np.concatenate([
                v1_4_new_rank.training_labels(r["names"], r["truth"]) for r in tune
            ]),
        )
        ws, ks, ns = [], [], []
        for r in report:
            probs = v1_4_new_rank.class_probabilities(model, r["features"])
            preds = v1_4_new_rank.make_predictions(r["names"], probs)
            pts = map_at_5(preds, r["truth"])
            ws.append(weighted(pts, r["species"]))
            known = pts[r["truth"] != NEW]
            new = pts[r["truth"] == NEW]
            ks.append(known.mean() if len(known) else 0.0)
            ns.append(new.mean() if len(new) else 0.0)
        print(
            f"| {name} | {fold_name} | {np.mean(ws):.3f}±{np.std(ws, ddof=1):.3f} | "
            f"{np.mean(ks):.3f} | {np.mean(ns):.3f} |  ({time.time()-t0:.0f}s)"
        )
        sys.stdout.flush()
