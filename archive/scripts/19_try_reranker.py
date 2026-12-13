"""Learn a re-ranker over LDA-fused shortlist candidates (HistGradientBoosting).

For each query we take the top SHORTLIST animals by fused cosine. Each
(query, animal) pair gets features; a classifier predicts P(match). Animals
are re-ordered by that probability, then new_individual is placed with v1.4.

Run:

    /usr/local/bin/python3 scripts/19_try_reranker.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, cosine, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_knn, v2_lda  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
PCA_DIM, LDA_DIM, ALPHA = 512, 128, 0.5
SHORTLIST = 12

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
groups = near_duplicate_groups(ids, Z)

VIEWPOINTS = v1_4_new_rank.VIEWPOINTS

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


def viewpoint_match_flag(query_vp, animal, gallery_rows):
    """1 if the animal has any gallery photo with the query's viewpoint."""
    if query_vp == "(missing)":
        return 0.0
    mask = (ids[gallery_rows] == animal) & (viewpoints[gallery_rows] == query_vp)
    return 1.0 if mask.any() else 0.0


def build_candidate_table(query_pool, external, seed):
    local = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local, groups[query_pool], seed, new_share=NEW_SHARE)
    q = query_pool[split.query]
    g = np.concatenate((external, query_pool[split.gallery]))
    projectors = v2_lda.fit_projectors(Z[g], ids[g], species[g], PCA_DIM, LDA_DIM)
    qP = v2_lda.project(Z[q], species[q], projectors)
    gP = v2_lda.project(Z[g], species[g], projectors)

    names, fused = v2_lda.fused_top_identities(
        Z[q], qP, species[q], Z[g], gP, ids[g], species[g],
        alpha=ALPHA, k=SHORTLIST,
    )
    # also raw and projected best per shortlisted animal
    counts = dict(zip(*np.unique(ids[g], return_counts=True)))

    rows_X, rows_y, meta = [], [], []
    for i in range(len(q)):
        sp = species[q[i]]
        vp = viewpoints[q[i]]
        truth = split.truth[i]
        # per-animal orig / proj best among gallery of same species
        g_sp = np.where(species[g] == sp)[0]
        g_sp = g_sp[np.argsort(ids[g][g_sp], kind="stable")]
        animals_all, starts = np.unique(ids[g][g_sp], return_index=True)
        S0 = cosine(Z[q[i]:q[i]+1], Z[g][g_sp])[0]
        S1 = cosine(qP[i:i+1], gP[g_sp])[0]
        best0 = np.maximum.reduceat(S0, starts)
        best1 = np.maximum.reduceat(S1, starts)
        lookup0 = dict(zip(animals_all, best0))
        lookup1 = dict(zip(animals_all, best1))

        for rank, animal in enumerate(names[i]):
            if animal is None:
                continue
            o = float(lookup0.get(animal, -1.0))
            p = float(lookup1.get(animal, -1.0))
            f = float(fused[i, rank])
            n_gal = float(counts.get(animal, 0))
            same_vp = viewpoint_match_flag(vp, animal, g)
            feat = [
                f, o, p, f - o, f - p, o - p,
                np.log1p(n_gal), same_vp, float(rank),
                float(sp == "hyena"),
            ]
            # gaps to next fused score
            if rank + 1 < SHORTLIST and names[i, rank + 1] is not None:
                feat.append(f - float(fused[i, rank + 1]))
            else:
                feat.append(0.0)
            # viewpoint one-hot
            feat.extend(float(vp == v) for v in VIEWPOINTS)
            rows_X.append(feat)
            rows_y.append(1 if animal == truth else 0)
            meta.append((i, rank, animal, f, truth, sp))

    return {
        "X": np.asarray(rows_X, dtype=np.float32),
        "y": np.asarray(rows_y, dtype=np.int64),
        "meta": meta,
        "truth": split.truth,
        "species": species[q],
        "viewpoints": viewpoints[q],
        "names": names,
        "fused": fused,
        "g_ids": ids[g],
        "n_query": len(q),
    }


def rerank_with_model(run, clf):
    """Return (names_5, scores_5, features_for_v1_4)."""
    proba = clf.predict_proba(run["X"])[:, 1]
    # group by query
    n = run["n_query"]
    names = np.empty((n, 5), dtype=object)
    scores = np.full((n, 5), -np.inf, dtype=np.float32)
    # collect candidates per query
    by_q = [[] for _ in range(n)]
    for row_idx, (qi, rank, animal, fused_s, truth, sp) in enumerate(run["meta"]):
        by_q[qi].append((proba[row_idx], animal, fused_s))
    for qi, cands in enumerate(by_q):
        cands.sort(key=lambda t: -t[0])
        for j, (pr, animal, _) in enumerate(cands[:5]):
            names[qi, j] = animal
            scores[qi, j] = pr
    counts = v1_4_new_rank.candidate_counts(names, run["g_ids"])
    feats = v1_4_new_rank.build_features(
        scores, counts, run["species"], run["viewpoints"],
    )
    return names, scores, feats


def baseline_v1_4(run, model):
    names = run["names"][:, :5]
    scores = run["fused"][:, :5]
    counts = v1_4_new_rank.candidate_counts(names, run["g_ids"])
    feats = v1_4_new_rank.build_features(
        scores, counts, run["species"], run["viewpoints"],
    )
    probs = v1_4_new_rank.class_probabilities(model, feats)
    return v1_4_new_rank.make_predictions(names, probs)


folds = [("A→B", first_half, second_half), ("B→A", second_half, first_half)]
print("| fold | LDA+v1.4 | re-rank+v1.4 | known | new | Δ |")
print("|---|---:|---:|---:|---:|---:|")

for fold_name, tune_pool, report_pool in folds:
    t0 = time.time()
    tune_runs = [build_candidate_table(tune_pool, report_pool, s) for s in TUNE_SEEDS]
    report_runs = [build_candidate_table(report_pool, tune_pool, s) for s in REPORT_SEEDS]

    X_train = np.vstack([r["X"] for r in tune_runs])
    y_train = np.concatenate([r["y"] for r in tune_runs])
    clf = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.08, max_iter=200,
        l2_regularization=1.0, random_state=0,
    )
    clf.fit(X_train, y_train)

    # placement model on re-ranked tune features
    tune_built = [rerank_with_model(r, clf) for r in tune_runs]
    place_model = v1_4_new_rank.fit(
        np.vstack([b[2] for b in tune_built]),
        np.concatenate([
            v1_4_new_rank.training_labels(b[0], r["truth"])
            for b, r in zip(tune_built, tune_runs)
        ]),
    )
    # baseline placement on fused (no re-rank)
    base_feats = []
    base_labels = []
    for r in tune_runs:
        names = r["names"][:, :5]
        scores = r["fused"][:, :5]
        counts = v1_4_new_rank.candidate_counts(names, r["g_ids"])
        base_feats.append(v1_4_new_rank.build_features(
            scores, counts, r["species"], r["viewpoints"],
        ))
        base_labels.append(v1_4_new_rank.training_labels(names, r["truth"]))
    base_model = v1_4_new_rank.fit(np.vstack(base_feats), np.concatenate(base_labels))

    base_ws, rr_ws, ks, ns = [], [], [], []
    for r in report_runs:
        base_preds = baseline_v1_4(r, base_model)
        base_pts = map_at_5(base_preds, r["truth"])
        base_ws.append(weighted(base_pts, r["species"]))

        names, scores, feats = rerank_with_model(r, clf)
        probs = v1_4_new_rank.class_probabilities(place_model, feats)
        preds = v1_4_new_rank.make_predictions(names, probs)
        pts = map_at_5(preds, r["truth"])
        rr_ws.append(weighted(pts, r["species"]))
        known = pts[r["truth"] != NEW]
        new = pts[r["truth"] == NEW]
        ks.append(known.mean() if len(known) else 0.0)
        ns.append(new.mean() if len(new) else 0.0)

    print(
        f"| {fold_name} | {np.mean(base_ws):.3f}±{np.std(base_ws, ddof=1):.3f} | "
        f"{np.mean(rr_ws):.3f}±{np.std(rr_ws, ddof=1):.3f} | "
        f"{np.mean(ks):.3f} | {np.mean(ns):.3f} | "
        f"{np.mean(rr_ws) - np.mean(base_ws):+.3f} |  ({time.time()-t0:.0f}s)"
    )
    sys.stdout.flush()
