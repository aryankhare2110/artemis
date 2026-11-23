"""Probabilistic LDA (two-covariance model) for "known animal or new?" scores.

Model: a photo's descriptor x = mu + y + e, where y ~ N(0, B) is the animal's identity
and e ~ N(0, W) is how one photo varies (pose, occasion). B and W are estimated from
catalogue photos, after PCA. A simultaneous diagonalisation makes W = I and B = diag(psi),
so all scores are cheap per-dimension sums.

For a query q and an enrolled identity with n photos (mean m), the score is the log
likelihood ratio "q belongs to this identity" against "q is a new identity":

    LLR = log N(q; g * m, psi / (1 + n psi) + 1) - log N(q; 0, psi + 1),
    with g = n psi / (1 + n psi), all in the diagonalised space.

This is discriminant analysis in the sense of the rules [PS p.11] (Bishop ch. 4 and 12).
Used in v1.8 only as inputs to the placement model, not to rank animals.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from sklearn.decomposition import PCA


class PLDA:
    def __init__(self, pca_dim: int = 150, shrink: float = 0.05):
        self.pca_dim = pca_dim
        self.shrink = shrink

    def fit(self, X: np.ndarray, labels: np.ndarray) -> "PLDA":
        self.pca = PCA(min(self.pca_dim, len(X) - 1), random_state=0).fit(X)
        P = self.pca.transform(X)
        self.mu = P.mean(axis=0)
        classes, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
        means = np.vstack([P[inv == c].mean(axis=0) for c in range(len(classes))])
        resid = P - means[inv]
        W = resid.T @ resid / max(len(P) - len(classes), 1)
        multi = counts >= 2
        B = np.cov((means[multi] - self.mu).T) - W * np.mean(1.0 / counts[multi])
        d = len(W)
        W = (1 - self.shrink) * W + self.shrink * np.trace(W) / d * np.eye(d)
        with np.errstate(all="ignore"):
            values, vectors = eigh(B, W)
        self.T = vectors
        self.psi = np.maximum(values, 1e-6)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return (self.pca.transform(X) - self.mu) @ self.T

    def llr(self, Q: np.ndarray, M: np.ndarray, n: np.ndarray) -> np.ndarray:
        """(queries × identities) log likelihood ratios. Q, M already transformed; n photos per identity."""
        psi = self.psi[None, :]
        gain = (n[:, None] * psi) / (1 + n[:, None] * psi)
        mean_c = gain * M
        var_c = psi / (1 + n[:, None] * psi) + 1
        var_0 = psi + 1
        const = -0.5 * (np.log(var_c).sum(axis=1) - np.log(var_0).sum())
        with np.errstate(all="ignore"):
            qq = (Q ** 2) @ (1 / var_c).T
            qm = Q @ (mean_c / var_c).T
        mm = ((mean_c ** 2) / var_c).sum(axis=1)
        q0 = ((Q ** 2) / var_0).sum(axis=1, keepdims=True)
        return const[None, :] - 0.5 * (qq - 2 * qm + mm[None, :]) + 0.5 * q0
