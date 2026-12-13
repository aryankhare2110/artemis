"""RootSIFT + mutual nearest-neighbour + OpenCV affine RANSAC.

Uses only the provided SIFT keypoints (allowed: classical matching, ratio
test, RANSAC). opencv-python is used for estimateAffinePartial2D only.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "opencv-python is required for affine RANSAC (allowed for keypoint matching)"
    ) from exc

from .data import SiftStore

RATIO = 0.75
RANSAC_PX = 8.0  # px; 5 is OpenCV-strict, 12 matched our homemade count on hard pairs
MIN_MATCHES = 4
MIN_KEYPOINTS = 50  # below this, fall back to the global score


def root_sift(desc: np.ndarray) -> np.ndarray:
    """L1-normalise, square-root, then L2-normalise (Arandjelović & Zisserman)."""
    x = np.asarray(desc, dtype=np.float32)
    if len(x) == 0:
        return x.reshape(0, 128)
    s = x.sum(axis=1, keepdims=True)
    x = x / np.where(s == 0, 1, s)
    x = np.sqrt(np.maximum(x, 0.0))
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1, n)


class RootSiftCache:
    """Load each photo's keypoints once, store as RootSIFT."""

    def __init__(self, store: SiftStore):
        self.store = store
        self._packed: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get(self, image_id: str) -> tuple[np.ndarray, np.ndarray]:
        packed = self._packed.get(image_id)
        if packed is None:
            xy, desc = self.store.get(image_id)
            packed = (xy.astype(np.float32), root_sift(desc))
            self._packed[image_id] = packed
        return packed

    def n_keypoints(self, image_id: str) -> int:
        return len(self.get(image_id)[1])


_CACHES: dict[int, RootSiftCache] = {}


def cache_for(store: SiftStore) -> RootSiftCache:
    cache = _CACHES.get(id(store))
    if cache is None:
        cache = RootSiftCache(store)
        _CACHES[id(store)] = cache
    return cache


def inliers(query_xy, query_desc, gallery_xy, gallery_desc,
            ratio: float = RATIO, ransac_px: float = RANSAC_PX) -> int:
    """Count geometrically consistent mutual-NN matches.

    Returns 0 if either side is too small to match (caller should then keep
    the global-descriptor ranking).
    """
    nq, ng = len(query_desc), len(gallery_desc)
    if nq < MIN_MATCHES or ng < MIN_MATCHES:
        return 0
    with np.errstate(all="ignore"):
        # RootSIFT rows are unit length, so squared L2 = 2 - 2·dot.
        sim = query_desc @ gallery_desc.T
        dist = np.maximum(2.0 - 2.0 * sim, 0.0)

    # Two nearest gallery keypoints for each query keypoint (ratio test).
    k = 2 if ng >= 2 else 1
    part = np.argpartition(dist, k - 1, axis=1)[:, :k]
    nearest = np.take_along_axis(dist, part, axis=1)
    order = np.argsort(nearest, axis=1)
    nn_q = part[np.arange(nq)[:, None], order][:, 0]
    d1 = nearest[np.arange(nq)[:, None], order][:, 0]
    if ng >= 2:
        d2 = nearest[np.arange(nq)[:, None], order][:, 1]
        ratio_ok = (d2 > 1e-6) & (d1 < (ratio ** 2) * d2)
    else:
        ratio_ok = np.ones(nq, dtype=bool)

    # Mutual nearest neighbour: gallery's nearest query is this one.
    nn_g = np.argmin(dist, axis=0)
    mutual = nn_g[nn_q] == np.arange(nq)
    keep = ratio_ok & mutual
    src = query_xy[keep]
    dst = gallery_xy[nn_q[keep]]
    if len(src) < MIN_MATCHES:
        return 0

    src_cv = np.ascontiguousarray(src.reshape(-1, 1, 2), dtype=np.float32)
    dst_cv = np.ascontiguousarray(dst.reshape(-1, 1, 2), dtype=np.float32)
    _, mask = cv2.estimateAffinePartial2D(
        src_cv, dst_cv, method=cv2.RANSAC,
        ransacReprojThreshold=float(ransac_px),
        maxIters=2000, confidence=0.99, refineIters=10,
    )
    if mask is None:
        return 0
    return int(mask.ravel().sum())
