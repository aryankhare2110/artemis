"""Boosts on LDA 512/128 α=0.5: mean-prototype, RRF, shrinkage LDA.

Run:

    /usr/local/bin/python3 scripts/23_try_lda_boosts.py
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


class ShrinkProjector(v2_lda.SpeciesProjector):
    """PCA → shrinkage LDA (better with few photos per animal)."""

    def fit(self, X, labels):
        counts = {lab: n for lab, n in zip(*np.unique(labels, return_counts=True))}
        keep = np.array([counts[lab] >= self.min_photos for lab in labels])
        X_fit, y_fit = X[keep], labels[keep]
        n_classes = len(np.unique(y_fit))
        if n_classes < 2 or len(X_fit) < n_classes + 2:
            self.ok_ = False
            return self
        self.mean_ = X_fit.mean(axis=0)
        Xc = X_fit - self.mean_
        pca_dim = min(self.pca_dim, Xc.shape[0] - 1, Xc.shape[1])
        self.pca_ = PCA(n_components=pca_dim, random_state=0, whiten=True)
        Xp = self.pca_.fit_transform(Xc)
        lda_dim = min(self.lda_dim, n_classes - 1, Xp.shape[1])
        if lda_dim < 1:
            self.ok_ = False
            return self
        self.lda_ = LinearDiscriminantAnalysis(
            n_components=lda_dim, solver="eigen", shrinkage="auto",
        )
        with np.errstate(all="ignore"):
            self.lda_.fit(Xp, y_fit)
        self.ok_ = True
        return self


def fit_shrink(gallery_Z, gallery_ids, gallery_species):
    out = {}
    for sp in np.unique(gallery_species):
        mask = gallery_species == sp
        proj = ShrinkProjector(pca_dim=PCA_DIM, lda_dim=LDA_DIM)
        proj.fit(gallery_Z[mask], gallery_ids[mask])
        out[sp] = proj
    return out


def rank_with_mean(query_Z, query_P, query_species,
                   gallery_Z, gallery_P, gallery_ids, gallery_species,
                   alpha, beta, k=5):
    """Fused max-photo score + beta * cosine to animal mean (in projected space)."""
    n = len(query_Z)
    names = np.empty((n, k), dtype=object)
    scores = np.full((n, k), -np.inf, dtype=np.float32)
    for sp in np.unique(query_species):
        q = np.where(query_species == sp)[0]
        g = np.where(gallery_species == sp)[0]
        g = g[np.argsort(gallery_ids[g], kind="stable")]
        animals, starts = np.unique(gallery_ids[g], return_index=True)
        ends = np.r_[starts[1:], len(g)]
        S0 = cosine(query_Z[q], gallery_Z[g])
        S1 = cosine(query_P[q], gallery_P[g])
        best = (1 - alpha) * np.maximum.reduceat(S0, starts, axis=1)
        best += alpha * np.maximum.reduceat(S1, starts, axis=1)
        means = np.stack([
            unit_length(gallery_P[g[a0:a1]].mean(axis=0, keepdims=True))[0]
            for a0, a1 in zip(starts, ends)
        ])
        best = best + beta * cosine(query_P[q], means)
        kk = min(k, len(animals))
        top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
        top_scores = np.take_along_axis(best, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        names[q, :kk] = animals[top]
        scores[q, :kk] = np.take_along_axis(top_scores, order, axis=1)
    return names, scores


def rrf(names_a, scores_a, names_b, scores_b, k=5, kk=60):
    n = len(names_a)
    names = np.empty((n, k), dtype=object)
    scores = np.full((n, k), -np.inf, dtype=np.float32)
    for i in range(n):
        fused = {}
        for r, a in enumerate(names_a[i]):
            if a is not None:
                fused[a] = fused.get(a, 0.0) + 1.0 / (kk + r + 1)
        for r, a in enumerate(names_b[i]):
            if a is not None:
                fused[a] = fused.get(a, 0.0) + 1.0 / (kk + r + 1)
        ordered = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        for j, (a, s) in enumerate(ordered):
            names[i, j] = a
            scores[i, j] = s
    return names, scores


VARIANTS = [
    "svd_fused",
    "svd_fused_mean0.05",
    "svd_fused_mean0.15",
    "shrink_whitened_fused",
    "rrf_orig_proj",
]


def prepare(query_pool, external, seed, variant):
    local = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local, groups[query_pool], seed, new_share=NEW_SHARE)
    q = query_pool[split.query]
    g = np.concatenate((external, query_pool[split.gallery]))
    if variant == "shrink_whitened_fused":
        projectors = fit_shrink(Z[g], ids[g], species[g])
    else:
        projectors = v2_lda.fit_projectors(Z[g], ids[g], species[g], PCA_DIM, LDA_DIM)
    qP = v2_lda.project(Z[q], species[q], projectors)
    gP = v2_lda.project(Z[g], species[g], projectors)

    if variant in ("svd_fused", "shrink_whitened_fused"):
        names, scores = v2_lda.fused_top_identities(
            Z[q], qP, species[q], Z[g], gP, ids[g], species[g], alpha=ALPHA,
        )
    elif variant.startswith("svd_fused_mean"):
        beta = float(variant.split("mean")[1])
        names, scores = rank_with_mean(
            Z[q], qP, species[q], Z[g], gP, ids[g], species[g], ALPHA, beta,
        )
    elif variant == "rrf_orig_proj":
        no, so = v1_knn.top_identities(Z[q], species[q], Z[g], ids[g], species[g], k=20)
        np_, sp_ = v1_knn.top_identities(qP, species[q], gP, ids[g], species[g], k=20)
        names, scores = rrf(no, so, np_, sp_)
    else:
        raise ValueError(variant)

    counts = v1_4_new_rank.candidate_counts(names, ids[g])
    feats = v1_4_new_rank.build_features(scores, counts, species[q], viewpoints[q])
    return {"truth": split.truth, "species": species[q], "names": names,
            "scores": scores, "features": feats}


folds = [("A→B", first_half, second_half), ("B→A", second_half, first_half)]
print("| variant | fold | v1.4 MAP@5 | known | new |")
print("|---|---|---:|---:|---:|")

for fold_name, tune_pool, report_pool in folds:
    for variant in VARIANTS:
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
            probs = v1_4_new_rank.class_probabilities(model, r["features"])
            preds = v1_4_new_rank.make_predictions(r["names"], probs)
            pts = map_at_5(preds, r["truth"])
            ws.append(weighted(pts, r["species"]))
            known = pts[r["truth"] != NEW]
            new = pts[r["truth"] == NEW]
            ks.append(known.mean() if len(known) else 0.0)
            ns.append(new.mean() if len(new) else 0.0)
        print(
            f"| {variant} | {fold_name} | {np.mean(ws):.3f}±{np.std(ws, ddof=1):.3f} | "
            f"{np.mean(ks):.3f} | {np.mean(ns):.3f} |  ({time.time()-t0:.0f}s)"
        )
        sys.stdout.flush()
