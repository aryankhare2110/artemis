"""LDA fused cosine + tuned SIFT inlier bonus, then v1.4 placement.

For each query, take the top SHORTLIST animals by LDA-fused score. Match SIFT
against each animal's N_PHOTOS closest catalogue photos. Add
γ · log1p(best_inliers) to the fused score and re-sort. Placement uses v1.4.

Run:

    /usr/local/bin/python3 scripts/17_try_lda_sift_bonus.py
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
TUNE_SEEDS = [0, 1, 2]
REPORT_SEEDS = [100, 101, 102]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
PCA_DIM, LDA_DIM, ALPHA = 512, 128, 0.5
SHORTLIST = 8
N_PHOTOS = 3
GAMMAS = [0.0, 0.02, 0.05, 0.08, 0.12]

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


def sift_inliers_for(query_row, gallery_rows, animal_names, fused_photo_sims):
    """Best lined-up spot count for each shortlisted animal."""
    q_xy, q_desc = cache.get(image_ids[query_row])
    out = np.zeros(len(animal_names), dtype=np.float32)
    for j, animal in enumerate(animal_names):
        if animal is None:
            continue
        # gallery photos of this animal among gallery_rows
        mask = ids[gallery_rows] == animal
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            continue
        sims = fused_photo_sims[idxs]
        take = min(N_PHOTOS, len(idxs))
        choice = np.argpartition(-sims, take - 1)[:take]
        best = 0
        for c in choice:
            g_xy, g_desc = cache.get(image_ids[gallery_rows[idxs[c]]])
            best = max(best, v1_5._match_inliers(q_xy, q_desc, g_xy, g_desc))
        out[j] = best
    return out


def prepare(query_pool, external, seed):
    local = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local, groups[query_pool], seed, new_share=NEW_SHARE)
    q = query_pool[split.query]
    g = np.concatenate((external, query_pool[split.gallery]))
    projectors = v2_lda.fit_projectors(Z[g], ids[g], species[g], PCA_DIM, LDA_DIM)
    qP = v2_lda.project(Z[q], species[q], projectors)
    gP = v2_lda.project(Z[g], species[g], projectors)

    # shortlist + per-photo fused sims for SIFT photo selection
    names_s, scores_s = v2_lda.fused_top_identities(
        Z[q], qP, species[q], Z[g], gP, ids[g], species[g],
        alpha=ALPHA, k=SHORTLIST,
    )
    inliers = np.zeros((len(q), SHORTLIST), dtype=np.float32)
    # per-query fused photo similarities (for picking which photos to match)
    for sp in np.unique(species[q]):
        qi = np.where(species[q] == sp)[0]
        gi = np.where(species[g] == sp)[0]
        S0 = cosine(Z[q[qi]], Z[g[gi]])
        S1 = cosine(qP[qi], gP[gi])
        S = (1 - ALPHA) * S0 + ALPHA * S1
        for local_i, global_i in enumerate(qi):
            # map shortlist animals → inliers using S rows
            # need gallery indices relative to full g, not gi
            # rebuild animal photo sims on full g for this query
            g_all = np.where(species[g] == sp)[0]
            photo_sims = np.full(len(g), -np.inf, dtype=np.float32)
            photo_sims[g_all] = S[local_i]
            inliers[global_i] = sift_inliers_for(
                q[global_i], g, names_s[global_i], photo_sims,
            )
    return {
        "truth": split.truth,
        "species": species[q],
        "viewpoints": viewpoints[q],
        "g_ids": ids[g],
        "names_s": names_s,
        "scores_s": scores_s,
        "inliers": inliers,
    }


def apply_gamma(run, gamma):
    boosted = run["scores_s"] + gamma * np.log1p(run["inliers"])
    order = np.argsort(-boosted, axis=1)
    names = np.take_along_axis(run["names_s"], order, axis=1)[:, :5]
    scores = np.take_along_axis(boosted, order, axis=1)[:, :5]
    counts = v1_4_new_rank.candidate_counts(names, run["g_ids"])
    # also feed sift to placement (v1.5-style) using reordered inliers
    inl = np.take_along_axis(run["inliers"], order, axis=1)[:, :4]
    feats = v1_5.build_features(scores, counts, run["species"], run["viewpoints"], inl)
    return names, scores, feats


folds = [("A→B", first_half, second_half), ("B→A", second_half, first_half)]
print("| γ | fold | MAP@5 | known | new | Δ vs γ=0 |")
print("|---:|---|---:|---:|---:|---:|")

ref = {}
for fold_name, tune_pool, report_pool in folds:
    t0 = time.time()
    print(f"# preparing {fold_name} …", flush=True)
    tune_runs = [prepare(tune_pool, report_pool, s) for s in TUNE_SEEDS]
    report_runs = [prepare(report_pool, tune_pool, s) for s in REPORT_SEEDS]
    print(f"# prepared in {time.time()-t0:.0f}s", flush=True)

    for gamma in GAMMAS:
        # fit placement on tune
        built = [apply_gamma(r, gamma) for r in tune_runs]
        model = v1_4_new_rank.fit(
            np.vstack([b[2] for b in built]),
            np.concatenate([
                v1_4_new_rank.training_labels(b[0], r["truth"])
                for b, r in zip(built, tune_runs)
            ]),
        )
        ws, ks, ns = [], [], []
        for r in report_runs:
            names, scores, feats = apply_gamma(r, gamma)
            probs = v1_4_new_rank.class_probabilities(model, feats)
            preds = v1_4_new_rank.make_predictions(names, probs)
            pts = map_at_5(preds, r["truth"])
            ws.append(weighted(pts, r["species"]))
            known = pts[r["truth"] != NEW]
            new = pts[r["truth"] == NEW]
            ks.append(known.mean() if len(known) else 0.0)
            ns.append(new.mean() if len(new) else 0.0)
        mean = float(np.mean(ws))
        if gamma == 0.0:
            ref[fold_name] = mean
            delta = 0.0
        else:
            delta = mean - ref[fold_name]
        print(
            f"| {gamma:.2f} | {fold_name} | {mean:.3f}±{np.std(ws, ddof=1):.3f} | "
            f"{np.mean(ks):.3f} | {np.mean(ns):.3f} | {delta:+.3f} |"
        )
        sys.stdout.flush()
