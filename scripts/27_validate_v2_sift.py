"""Full D-021 check: LDA fused ranking + SIFT features into v1.4 placement.

This is v1.5's placement idea on v2's ranking (no cosine+SIFT score bonus).

Run:

    /usr/local/bin/python3 scripts/27_validate_v2_sift.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import (  # noqa: E402
    NEW, SiftStore, cosine, load_global_features, load_tables, unit_length,
)
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_5, v1_knn, v2_lda  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
PCA_DIM, LDA_DIM, ALPHA = 512, 128, 0.5
N_PHOTOS = 3

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
image_ids = train.id.to_numpy()
groups = near_duplicate_groups(ids, Z)
store = SiftStore("train")
cache = v1_5._cache_for(store)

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


def inliers_for_top4(query_row, gallery_rows, names_row, photo_sims):
    q_xy, q_desc = cache.get(image_ids[query_row])
    out = np.zeros(4, dtype=np.float32)
    for j in range(min(4, len(names_row))):
        animal = names_row[j]
        if animal is None:
            continue
        mask = ids[gallery_rows] == animal
        idxs = np.flatnonzero(mask)
        if not len(idxs):
            continue
        sims = photo_sims[idxs]
        take = min(N_PHOTOS, len(idxs))
        choice = np.argpartition(-sims, take - 1)[:take]
        best = 0
        for c in choice:
            g_xy, g_desc = cache.get(image_ids[gallery_rows[idxs[c]]])
            best = max(best, v1_5._match_inliers(q_xy, q_desc, g_xy, g_desc))
        out[j] = best
    return out


def prepare(query_pool, external, seed, use_sift: bool):
    local = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local, groups[query_pool], seed, new_share=NEW_SHARE)
    q = query_pool[split.query]
    g = np.concatenate((external, query_pool[split.gallery]))
    projectors = v2_lda.fit_projectors(Z[g], ids[g], species[g], PCA_DIM, LDA_DIM)
    qP = v2_lda.project(Z[q], species[q], projectors)
    gP = v2_lda.project(Z[g], species[g], projectors)
    names, scores = v2_lda.fused_top_identities(
        Z[q], qP, species[q], Z[g], gP, ids[g], species[g], alpha=ALPHA,
    )
    counts = v1_4_new_rank.candidate_counts(names, ids[g])
    if not use_sift:
        feats = v1_4_new_rank.build_features(scores, counts, species[q], viewpoints[q])
    else:
        inliers = np.zeros((len(q), 4), dtype=np.float32)
        for sp in np.unique(species[q]):
            qi = np.where(species[q] == sp)[0]
            gi = np.where(species[g] == sp)[0]
            S = (1 - ALPHA) * cosine(Z[q[qi]], Z[g[gi]]) + ALPHA * cosine(qP[qi], gP[gi])
            for local_i, global_i in enumerate(qi):
                photo_sims = np.full(len(g), -np.inf, dtype=np.float32)
                photo_sims[gi] = S[local_i]
                inliers[global_i] = inliers_for_top4(
                    q[global_i], g, names[global_i], photo_sims,
                )
        feats = v1_5.build_features(scores, counts, species[q], viewpoints[q], inliers)
    return {"truth": split.truth, "species": species[q], "names": names, "features": feats}


folds = [("A→B", first_half, second_half), ("B→A", second_half, first_half)]
print("| model | fold | MAP@5 | known | new |")
print("|---|---|---:|---:|---:|")

for use_sift, label in [(False, "v2 (LDA+v1.4)"), (True, "v2.1 (LDA+v1.4+sift)")]:
    for fold_name, tune_pool, report_pool in folds:
        t0 = time.time()
        tune = [prepare(tune_pool, report_pool, s, use_sift) for s in TUNE_SEEDS]
        report = [prepare(report_pool, tune_pool, s, use_sift) for s in REPORT_SEEDS]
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
            f"| {label} | {fold_name} | {np.mean(ws):.3f}±{np.std(ws, ddof=1):.3f} | "
            f"{np.mean(ks):.3f} | {np.mean(ns):.3f} |  ({time.time()-t0:.0f}s)"
        )
        sys.stdout.flush()
