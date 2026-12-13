"""v1.3: supervised linear projection (PCA → LDA) then v1-style ranking.

(Module filename kept as lda_projection.py; the model version is v1.3.)

Fits a projection per species on gallery photos so same-animal descriptors sit
closer together. Queries and gallery are projected, L2-normalised, and ranked
by cosine similarity of each animal's best photo — same as v1, optionally
fused with the original cosine.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from ..data import cosine, unit_length
from . import knn_baseline

# Tuned in archive/scripts/21–22 / 27: PCA 512 → LDA 128, fused at α=0.5.
PCA_DIM = 512
LDA_DIM = 128
MIN_PHOTOS = 2
FUSE_ALPHA = 0.5  # weight on the projected cosine; 0 = pure v1


class SpeciesProjector:
    """One PCA→LDA map for a single species."""

    def __init__(self, pca_dim: int = PCA_DIM, lda_dim: int = LDA_DIM,
                 min_photos: int = MIN_PHOTOS):
        self.pca_dim = pca_dim
        self.lda_dim = lda_dim
        self.min_photos = min_photos
        self.mean_: np.ndarray | None = None
        self.pca_: PCA | None = None
        self.lda_: LinearDiscriminantAnalysis | None = None
        self.ok_ = False

    def fit(self, X: np.ndarray, labels: np.ndarray) -> "SpeciesProjector":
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
        self.pca_ = PCA(n_components=pca_dim, random_state=0)
        Xp = self.pca_.fit_transform(Xc)
        lda_dim = min(self.lda_dim, n_classes - 1, Xp.shape[1])
        if lda_dim < 1:
            self.ok_ = False
            return self
        self.lda_ = LinearDiscriminantAnalysis(n_components=lda_dim, solver="svd")
        with np.errstate(all="ignore"):
            self.lda_.fit(Xp, y_fit)
        self.ok_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.ok_:
            return unit_length(X)
        Xc = X - self.mean_
        with np.errstate(all="ignore"):
            Xp = self.pca_.transform(Xc)
            Z = self.lda_.transform(Xp)
        return unit_length(Z.astype(np.float32))


def fit_projectors(gallery_Z, gallery_ids, gallery_species,
                   pca_dim: int = PCA_DIM, lda_dim: int = LDA_DIM,
                   min_photos: int = MIN_PHOTOS) -> dict[str, SpeciesProjector]:
    out = {}
    for sp in np.unique(gallery_species):
        mask = gallery_species == sp
        proj = SpeciesProjector(pca_dim=pca_dim, lda_dim=lda_dim, min_photos=min_photos)
        proj.fit(gallery_Z[mask], gallery_ids[mask])
        out[sp] = proj
    return out


def project(Z, species, projectors: dict[str, SpeciesProjector]) -> np.ndarray:
    """Project each row with its species map. Falls back to original if unfit."""
    # Output dim can differ by species; pad to the max so one array works.
    pieces = {}
    dims = {}
    for sp, proj in projectors.items():
        mask = species == sp
        if not mask.any():
            continue
        P = proj.transform(Z[mask])
        pieces[sp] = (mask, P)
        dims[sp] = P.shape[1]
    max_dim = max(dims.values()) if dims else Z.shape[1]
    out = np.zeros((len(Z), max_dim), dtype=np.float32)
    for sp, (mask, P) in pieces.items():
        out[np.where(mask)[0], : P.shape[1]] = P
        # re-unit after padding zeros
    return unit_length(out)


def fused_top_identities(query_Z, query_P, query_species,
                         gallery_Z, gallery_P, gallery_ids, gallery_species,
                         alpha: float = FUSE_ALPHA, k: int = 5):
    """Rank animals by (1-alpha)*orig_cosine + alpha*projected_cosine (max per animal)."""
    n = len(query_Z)
    names = np.empty((n, k), dtype=object)
    scores = np.full((n, k), -np.inf, dtype=np.float32)
    for sp in np.unique(query_species):
        q = np.where(query_species == sp)[0]
        g = np.where(gallery_species == sp)[0]
        g = g[np.argsort(gallery_ids[g], kind="stable")]
        animals, starts = np.unique(gallery_ids[g], return_index=True)
        S0 = cosine(query_Z[q], gallery_Z[g])
        S1 = cosine(query_P[q], gallery_P[g])
        S = (1.0 - alpha) * S0 + alpha * S1
        best = np.maximum.reduceat(S, starts, axis=1)
        kk = min(k, len(animals))
        top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
        top_scores = np.take_along_axis(best, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        names[q, :kk] = animals[top]
        scores[q, :kk] = np.take_along_axis(top_scores, order, axis=1)
    return names, scores


def predict(query_Z, query_species, gallery_Z, gallery_ids, gallery_species,
            projectors: dict[str, SpeciesProjector],
            alpha: float = FUSE_ALPHA, threshold: float = knn_baseline.THRESHOLD):
    query_P = project(query_Z, query_species, projectors)
    gallery_P = project(gallery_Z, gallery_species, projectors)
    names, scores = fused_top_identities(
        query_Z, query_P, query_species,
        gallery_Z, gallery_P, gallery_ids, gallery_species,
        alpha=alpha,
    )
    return knn_baseline.place_new(names, scores, threshold)
