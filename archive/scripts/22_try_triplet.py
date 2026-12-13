"""Identity-balanced linear triplet embedding (allowed: metric learning).

LDA is dominated by animals with hundreds of photos. Here every animal with
≥2 photos is sampled equally. Projection is PCA → linear map, trained with
a cosine triplet loss. Rank like v1 on the fused original+embedded cosine.

Run:

    /usr/local/bin/python3 scripts/22_try_triplet.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, cosine, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_knn  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
TUNE_SEEDS = [0, 1, 2]
REPORT_SEEDS = [100, 101, 102]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
PCA_DIM = 256
EMB_DIM = 64
MARGIN = 0.2
STEPS = 4000
BATCH_IDS = 32
LR = 0.05
ALPHA = 0.5  # fuse with original cosine

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
groups = near_duplicate_groups(ids, Z)

rng0 = np.random.default_rng(PARTITION_SEED)
first_ids, second_ids = [], []
for sp in TEST_MIX:
    sid = np.unique(ids[species == sp])
    rng0.shuffle(sid)
    mid = len(sid) // 2
    first_ids.extend(sid[:mid])
    second_ids.extend(sid[mid:])
first_half = np.flatnonzero(np.isin(ids, first_ids))
second_half = np.flatnonzero(np.isin(ids, second_ids))


def weighted(points, qs):
    return sum(TEST_MIX[sp] * points[qs == sp].mean() for sp in TEST_MIX)


def fit_embedder(X, labels, seed=0):
    """PCA then a linear map trained with identity-balanced triplets."""
    counts = {lab: n for lab, n in zip(*np.unique(labels, return_counts=True))}
    usable = np.array([lab for lab, n in counts.items() if n >= 2])
    if len(usable) < 8:
        return None, None
    pca = PCA(n_components=min(PCA_DIM, X.shape[0] - 1, X.shape[1]), random_state=0)
    Xp = pca.fit_transform(X).astype(np.float32)
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.02, size=(Xp.shape[1], EMB_DIM)).astype(np.float32)
    by_id = {lab: np.where(labels == lab)[0] for lab in usable}
    id_list = np.array(list(by_id))
    for step in range(STEPS):
        chosen = rng.choice(id_list, size=min(BATCH_IDS, len(id_list)), replace=False)
        anchors, pos, neg = [], [], []
        for lab in chosen:
            rows = by_id[lab]
            a, p = rng.choice(rows, size=2, replace=False)
            other = rng.choice(id_list[id_list != lab])
            n = rng.choice(by_id[other])
            anchors.append(Xp[a]); pos.append(Xp[p]); neg.append(Xp[n])
        A = np.stack(anchors); P = np.stack(pos); N = np.stack(neg)
        def proj(M):
            Y = M @ W
            return unit_length(Y)
        Ea, Ep, En = proj(A), proj(P), proj(N)
        sp = (Ea * Ep).sum(1)
        sn = (Ea * En).sum(1)
        loss = np.maximum(0.0, MARGIN + sn - sp)
        active = loss > 0
        if not active.any():
            continue
        # d(cos(u,v))/dW with u=A W, v=P W, both unit: backprop through linear only
        # gradient of cosine wrt Ea is Ep (since both unit); ignore re-norm for speed
        gE_a = np.zeros_like(Ea); gE_p = np.zeros_like(Ep); gE_n = np.zeros_like(En)
        gE_a[active] += (En[active] - Ep[active])
        gE_p[active] += -Ea[active]
        gE_n[active] += Ea[active]
        gW = A.T @ gE_a + P.T @ gE_p + N.T @ gE_n
        gW /= max(int(active.sum()), 1)
        W -= LR * gW.astype(np.float32)
        if (step + 1) % 1000 == 0:
            W *= 0.99  # light decay
    return pca, W


def embed(X, pca, W):
    return unit_length((pca.transform(X) @ W).astype(np.float32))


def fused_rank(qZ, qE, qsp, gZ, gE, gid, gsp, alpha=ALPHA, k=5):
    n = len(qZ)
    names = np.empty((n, k), dtype=object)
    scores = np.full((n, k), -np.inf, dtype=np.float32)
    for sp in np.unique(qsp):
        q = np.where(qsp == sp)[0]
        g = np.where(gsp == sp)[0]
        g = g[np.argsort(gid[g], kind="stable")]
        animals, starts = np.unique(gid[g], return_index=True)
        S = (1 - alpha) * cosine(qZ[q], gZ[g]) + alpha * cosine(qE[q], gE[g])
        best = np.maximum.reduceat(S, starts, axis=1)
        kk = min(k, len(animals))
        top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
        top_sc = np.take_along_axis(best, top, axis=1)
        order = np.argsort(-top_sc, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        names[q, :kk] = animals[top]
        scores[q, :kk] = np.take_along_axis(top_sc, order, axis=1)
    return names, scores


def prepare(query_pool, external, seed, use_triplet):
    local = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local, groups[query_pool], seed, new_share=NEW_SHARE)
    q = query_pool[split.query]
    g = np.concatenate((external, query_pool[split.gallery]))
    if use_triplet:
        pca, W = fit_embedder(Z[g], ids[g], seed=seed)
        if pca is None:
            names, scores = v1_knn.top_identities(Z[q], species[q], Z[g], ids[g], species[g])
        else:
            qE, gE = embed(Z[q], pca, W), embed(Z[g], pca, W)
            names, scores = fused_rank(Z[q], qE, species[q], Z[g], gE, ids[g], species[g])
    else:
        names, scores = v1_knn.top_identities(Z[q], species[q], Z[g], ids[g], species[g])
    counts = v1_4_new_rank.candidate_counts(names, ids[g])
    feats = v1_4_new_rank.build_features(scores, counts, species[q], viewpoints[q])
    return {"truth": split.truth, "species": species[q], "names": names, "features": feats}


folds = [("A→B", first_half, second_half), ("B→A", second_half, first_half)]
print("| model | fold | MAP@5 | known | new |")
print("|---|---|---:|---:|---:|")
for use, label in [(False, "v1+v1.4"), (True, "triplet+v1.4")]:
    for fold_name, tune_pool, report_pool in folds:
        t0 = time.time()
        tune = [prepare(tune_pool, report_pool, s, use) for s in TUNE_SEEDS]
        report = [prepare(report_pool, tune_pool, s, use) for s in REPORT_SEEDS]
        model = v1_4_new_rank.fit(
            np.vstack([r["features"] for r in tune]),
            np.concatenate([v1_4_new_rank.training_labels(r["names"], r["truth"]) for r in tune]),
        )
        ws, ks, ns = [], [], []
        for r in report:
            preds = v1_4_new_rank.make_predictions(
                r["names"], v1_4_new_rank.class_probabilities(model, r["features"]),
            )
            pts = map_at_5(preds, r["truth"])
            ws.append(weighted(pts, r["species"]))
            known, new = pts[r["truth"] != NEW], pts[r["truth"] == NEW]
            ks.append(known.mean() if len(known) else 0.0)
            ns.append(new.mean() if len(new) else 0.0)
        print(
            f"| {label} | {fold_name} | {np.mean(ws):.3f}±{np.std(ws, ddof=1):.3f} | "
            f"{np.mean(ks):.3f} | {np.mean(ns):.3f} |  ({time.time()-t0:.0f}s)"
        )
        sys.stdout.flush()
