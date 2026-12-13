"""Things we have not actually scored yet.

1. PCA-whitening before LDA (and uniform class priors / cap photos per animal)
2. Reciprocal query expansion (gallery only — previous QE used unfiltered neighbours)
3. Additive same-side score (never penalise missing viewpoint)
4. k-reciprocal Jaccard fused with cosine

D-021, 31% new, v1.4 placement. Gallery only.

Run:

    /usr/local/bin/python3 scripts/23_try_more_ideas.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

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

SIDE = {
    "left": "L", "frontleft": "L", "backleft": "L",
    "right": "R", "frontright": "R", "backright": "R",
}

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
sides = np.array([SIDE.get(v, "") for v in viewpoints])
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


class CappedWhitenLDA(v2_lda.SpeciesProjector):
    def __init__(self, pca_dim, lda_dim, cap=8, whiten=True, uniform_prior=True):
        super().__init__(pca_dim=pca_dim, lda_dim=lda_dim)
        self.cap = cap
        self.whiten = whiten
        self.uniform_prior = uniform_prior

    def fit(self, X, labels):
        counts = {lab: n for lab, n in zip(*np.unique(labels, return_counts=True))}
        keep = np.array([counts[lab] >= self.min_photos for lab in labels])
        X_fit, y_fit = X[keep], labels[keep]
        if self.cap is not None:
            rng = np.random.default_rng(0)
            picked = []
            for lab in np.unique(y_fit):
                rows = np.where(y_fit == lab)[0]
                if len(rows) > self.cap:
                    rows = rng.choice(rows, self.cap, replace=False)
                picked.append(rows)
            take = np.concatenate(picked)
            X_fit, y_fit = X_fit[take], y_fit[take]
        n_classes = len(np.unique(y_fit))
        if n_classes < 2 or len(X_fit) < n_classes + 2:
            self.ok_ = False
            return self
        self.mean_ = X_fit.mean(axis=0)
        Xc = X_fit - self.mean_
        pca_dim = min(self.pca_dim, Xc.shape[0] - 1, Xc.shape[1])
        self.pca_ = PCA(n_components=pca_dim, random_state=0, whiten=self.whiten)
        Xp = self.pca_.fit_transform(Xc)
        lda_dim = min(self.lda_dim, n_classes - 1, Xp.shape[1])
        if lda_dim < 1:
            self.ok_ = False
            return self
        if self.uniform_prior:
            priors = np.full(n_classes, 1.0 / n_classes)
            self.lda_ = LinearDiscriminantAnalysis(
                n_components=lda_dim, solver="eigen", priors=priors,
            )
        else:
            self.lda_ = LinearDiscriminantAnalysis(
                n_components=lda_dim, solver="svd",
            )
        with np.errstate(all="ignore"):
            self.lda_.fit(Xp, y_fit)
        self.ok_ = True
        return self


def fit_custom(gallery_Z, gallery_ids, gallery_species, **kw):
    out = {}
    for sp in np.unique(gallery_species):
        mask = gallery_species == sp
        proj = CappedWhitenLDA(PCA_DIM, LDA_DIM, **kw)
        proj.fit(gallery_Z[mask], gallery_ids[mask])
        out[sp] = proj
    return out


def rank_from_photo_scores(S, query_species, gallery_ids, gallery_species, k=5):
    """S is (n_query, n_gallery) already same-species blocked by caller... 
    Here S is full (n_query, n_gallery) with -inf off-species."""
    n = len(S)
    names = np.empty((n, k), dtype=object)
    scores = np.full((n, k), -np.inf, dtype=np.float32)
    for sp in np.unique(query_species):
        q = np.where(query_species == sp)[0]
        g = np.where(gallery_species == sp)[0]
        g = g[np.argsort(gallery_ids[g], kind="stable")]
        animals, starts = np.unique(gallery_ids[g], return_index=True)
        best = np.maximum.reduceat(S[np.ix_(q, g)], starts, axis=1)
        kk = min(k, len(animals))
        top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
        top_sc = np.take_along_axis(best, top, axis=1)
        order = np.argsort(-top_sc, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        names[q, :kk] = animals[top]
        scores[q, :kk] = np.take_along_axis(top_sc, order, axis=1)
    return names, scores


def photo_sims(qZ, qsp, gZ, gid, gsp, qP=None, gP=None, alpha=0.0):
    S = np.full((len(qZ), len(gZ)), -np.inf, dtype=np.float32)
    for sp in np.unique(qsp):
        q = np.where(qsp == sp)[0]
        g = np.where(gsp == sp)[0]
        s = cosine(qZ[q], gZ[g])
        if qP is not None:
            s = (1 - alpha) * s + alpha * cosine(qP[q], gP[g])
        S[np.ix_(q, g)] = s
    return S


def reciprocal_qe(qZ, qsp, gZ, gsp, k=5):
    """Average the query with reciprocal gallery neighbours, per species."""
    q2 = qZ.copy()
    for sp in np.unique(qsp):
        q = np.where(qsp == sp)[0]
        g = np.where(gsp == sp)[0]
        if len(g) < k + 1:
            continue
        Sg = cosine(gZ[g], gZ[g])
        np.fill_diagonal(Sg, -1)
        kth = np.partition(Sg, -k, axis=1)[:, -k]  # k-th largest
        S = cosine(qZ[q], gZ[g])
        for i, qi in enumerate(q):
            keep = S[i] >= kth
            if keep.sum() == 0:
                continue
            acc = qZ[qi] + gZ[g[keep]].sum(axis=0)
            q2[qi] = unit_length(acc.reshape(1, -1))[0]
    return q2


def same_side_scores(S, q_side, g_side, qsp, gsp, gid, beta=0.15):
    """score = max_any + beta * max_same_side (0 if no same-side photo)."""
    n = len(S)
    names = np.empty((n, 5), dtype=object)
    scores = np.full((n, 5), -np.inf, dtype=np.float32)
    for sp in np.unique(qsp):
        q = np.where(qsp == sp)[0]
        g = np.where(gsp == sp)[0]
        order_g = np.argsort(gid[g], kind="stable")
        g = g[order_g]
        animals, starts = np.unique(gid[g], return_index=True)
        ends = np.r_[starts[1:], len(g)]
        Sp = S[np.ix_(q, g)]
        best = np.maximum.reduceat(Sp, starts, axis=1)
        extra = np.zeros_like(best)
        for ai, (a0, a1) in enumerate(zip(starts, ends)):
            g_sides = g_side[g[a0:a1]]
            for li, qi in enumerate(q):
                qs = q_side[qi]
                if qs == "":
                    continue
                mask = g_sides == qs
                if mask.any():
                    extra[li, ai] = Sp[li, a0:a1][mask].max()
        comb = best + beta * extra
        kk = min(5, len(animals))
        top = np.argpartition(-comb, kk - 1, axis=1)[:, :kk]
        top_sc = np.take_along_axis(comb, top, axis=1)
        ord2 = np.argsort(-top_sc, axis=1)
        top = np.take_along_axis(top, ord2, axis=1)
        names[q, :kk] = animals[top]
        scores[q, :kk] = np.take_along_axis(top_sc, ord2, axis=1)
    return names, scores


def krecip_fuse(S, qsp, gsp, gid, k=20, alpha=0.3):
    """Fuse cosine with Jaccard of k-reciprocal gallery neighbours."""
    n = len(S)
    names = np.empty((n, 5), dtype=object)
    scores = np.full((n, 5), -np.inf, dtype=np.float32)
    for sp in np.unique(qsp):
        q = np.where(qsp == sp)[0]
        g = np.where(gsp == sp)[0]
        if len(g) < k + 2:
            continue
        Sg = cosine(Z[g] if False else None, None)  # placeholder, fixed below
    # implemented inside prepare using gallery_Z
    raise NotImplementedError


def rank_krecip(qZ, qsp, gZ, gid, gsp, k=15, mix=0.25):
    nq, ng = len(qZ), len(gZ)
    names = np.empty((nq, 5), dtype=object)
    scores = np.full((nq, 5), -np.inf, dtype=np.float32)
    for sp in np.unique(qsp):
        q = np.where(qsp == sp)[0]
        g = np.where(gsp == sp)[0]
        g = g[np.argsort(gid[g], kind="stable")]
        animals, starts = np.unique(gid[g], return_index=True)
        S = cosine(qZ[q], gZ[g])  # queries x g-photos
        Sg = cosine(gZ[g], gZ[g])
        np.fill_diagonal(Sg, -1)
        kk = min(k, len(g) - 1)
        q_nn = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        g_nn = np.argpartition(-Sg, kk - 1, axis=1)[:, :kk]
        # reciprocal set for each gallery photo: neighbours who list it back
        # Jaccard(query_nn, photo_nn)
        jacc = np.zeros_like(S)
        q_sets = [set(row.tolist()) for row in q_nn]
        g_sets = [set(row.tolist()) for row in g_nn]
        for i in range(len(q)):
            a = q_sets[i]
            for j in range(len(g)):
                b = g_sets[j]
                inter = len(a & b)
                if inter:
                    jacc[i, j] = inter / len(a | b)
        comb = (1 - mix) * S + mix * jacc
        best = np.maximum.reduceat(comb, starts, axis=1)
        topk = min(5, len(animals))
        top = np.argpartition(-best, topk - 1, axis=1)[:, :topk]
        top_sc = np.take_along_axis(best, top, axis=1)
        order = np.argsort(-top_sc, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        names[q, :topk] = animals[top]
        scores[q, :topk] = np.take_along_axis(top_sc, order, axis=1)
    return names, scores


VARIANTS = [
    "v2",
    "whiten_lda",
    "cap8_uniform_lda",
    "whiten_cap_uniform",
    "recip_qe",
    "same_side_0.15",
    "krecip",
]


def prepare(query_pool, external, seed, variant):
    local = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local, groups[query_pool], seed, new_share=NEW_SHARE)
    q = query_pool[split.query]
    g = np.concatenate((external, query_pool[split.gallery]))
    qZ, gZ = Z[q], Z[g]
    qsp, gsp, gid = species[q], species[g], ids[g]

    if variant == "v2":
        proj = v2_lda.fit_projectors(gZ, gid, gsp, PCA_DIM, LDA_DIM)
        qP = v2_lda.project(qZ, qsp, proj)
        gP = v2_lda.project(gZ, gsp, proj)
        names, scores = v2_lda.fused_top_identities(
            qZ, qP, qsp, gZ, gP, gid, gsp, alpha=ALPHA,
        )
    elif variant == "whiten_lda":
        proj = fit_custom(gZ, gid, gsp, cap=None, whiten=True, uniform_prior=False)
        qP = v2_lda.project(qZ, qsp, proj)
        gP = v2_lda.project(gZ, gsp, proj)
        names, scores = v2_lda.fused_top_identities(
            qZ, qP, qsp, gZ, gP, gid, gsp, alpha=ALPHA,
        )
    elif variant == "cap8_uniform_lda":
        proj = fit_custom(gZ, gid, gsp, cap=8, whiten=False, uniform_prior=True)
        qP = v2_lda.project(qZ, qsp, proj)
        gP = v2_lda.project(gZ, gsp, proj)
        names, scores = v2_lda.fused_top_identities(
            qZ, qP, qsp, gZ, gP, gid, gsp, alpha=ALPHA,
        )
    elif variant == "whiten_cap_uniform":
        proj = fit_custom(gZ, gid, gsp, cap=8, whiten=True, uniform_prior=True)
        qP = v2_lda.project(qZ, qsp, proj)
        gP = v2_lda.project(gZ, gsp, proj)
        names, scores = v2_lda.fused_top_identities(
            qZ, qP, qsp, gZ, gP, gid, gsp, alpha=ALPHA,
        )
    elif variant == "recip_qe":
        qE = reciprocal_qe(qZ, qsp, gZ, gsp, k=5)
        names, scores = v1_knn.top_identities(qE, qsp, gZ, gid, gsp)
    elif variant == "same_side_0.15":
        S = photo_sims(qZ, qsp, gZ, gid, gsp)
        names, scores = same_side_scores(S, sides[q], sides[g], qsp, gsp, gid, beta=0.15)
    elif variant == "krecip":
        names, scores = rank_krecip(qZ, qsp, gZ, gid, gsp)
    else:
        raise ValueError(variant)

    counts = v1_4_new_rank.candidate_counts(names, gid)
    feats = v1_4_new_rank.build_features(scores, counts, qsp, viewpoints[q])
    return {"truth": split.truth, "species": qsp, "names": names, "features": feats}


folds = [("A→B", first_half, second_half), ("B→A", second_half, first_half)]
print("| variant | fold | MAP@5 | known | new |")
print("|---|---|---:|---:|---:|")
for variant in VARIANTS:
    for fold_name, tune_pool, report_pool in folds:
        t0 = time.time()
        tune = [prepare(tune_pool, report_pool, s, variant) for s in TUNE_SEEDS]
        report = [prepare(report_pool, tune_pool, s, variant) for s in REPORT_SEEDS]
        model = v1_4_new_rank.fit(
            np.vstack([r["features"] for r in tune]),
            np.concatenate([
                v1_4_new_rank.training_labels(r["names"], r["truth"]) for r in tune
            ]),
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
            f"| {variant} | {fold_name} | {np.mean(ws):.3f}±{np.std(ws, ddof=1):.3f} | "
            f"{np.mean(ks):.3f} | {np.mean(ns):.3f} |  ({time.time()-t0:.0f}s)"
        )
        sys.stdout.flush()
