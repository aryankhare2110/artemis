"""v1.5: v1.4 plus lined-up SIFT spot counts (archive/scripts/12_validate_v1_5.py).

v1 still ranks the animals. For each of the top 4, the query is matched to
that animal's 3 closest catalogue photos. The best count of spots that line
up (Lowe ratio 0.75, then a shift, rotation and scale) is given to v1.4's
logistic regression, which chooses where to put new_individual.
"""

from __future__ import annotations

import numpy as np

from ..data import SiftStore, cosine
from . import new_placement

N_PHOTOS = 3
RATIO = 0.75
TOL_PX = 12.0
RANSAC_ITERS = 40


def _match_inliers(query_xy, query_desc, gallery_xy, gallery_desc) -> int:
    if len(query_desc) < 2 or len(gallery_desc) < 2:
        return 0
    with np.errstate(all="ignore"):
        aa = (query_desc * query_desc).sum(1)[:, None]
        bb = (gallery_desc * gallery_desc).sum(1)[None, :]
        distances = np.maximum(aa + bb - 2 * (query_desc @ gallery_desc.T), 0)
    part = np.argpartition(distances, 1, axis=1)[:, :2]
    rows = np.arange(len(query_desc))[:, None]
    nearest = np.take_along_axis(distances, part, axis=1)
    order = np.argsort(nearest, axis=1)
    nn = part[rows, order][:, 0]
    first = nearest[rows, order][:, 0]
    second = nearest[rows, order][:, 1]
    keep = (second > 1e-6) & (first < (RATIO ** 2) * second)
    src = query_xy[keep]
    dst = gallery_xy[nn[keep]]
    n = len(src)
    if n < 4:
        return 0
    rng = np.random.default_rng(0)
    best = 0
    for _ in range(RANSAC_ITERS):
        i, j = rng.choice(n, 2, replace=False)
        vs = src[j] - src[i]
        vd = dst[j] - dst[i]
        src_norm = float(np.hypot(vs[0], vs[1]))
        dst_norm = float(np.hypot(vd[0], vd[1]))
        if src_norm < 1e-3 or dst_norm < 1e-3:
            continue
        scale = dst_norm / src_norm
        angle = np.arctan2(vd[1], vd[0]) - np.arctan2(vs[1], vs[0])
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]], dtype=np.float32)
        shift = dst[i] - scale * (rotation @ src[i])
        predicted = scale * (src @ rotation.T) + shift
        inliers = int(np.sum(np.hypot(
            predicted[:, 0] - dst[:, 0], predicted[:, 1] - dst[:, 1]
        ) < TOL_PX))
        if inliers > best:
            best = inliers
    return best


class _SpotCache:
    def __init__(self, store: SiftStore):
        self.store = store
        self._packed = {}

    def get(self, image_id: str):
        packed = self._packed.get(image_id)
        if packed is None:
            xy, desc = self.store.get(image_id)
            packed = (xy.astype(np.float32), desc.astype(np.float32))
            self._packed[image_id] = packed
        return packed


_CACHES: dict[int, _SpotCache] = {}


def _cache_for(store: SiftStore) -> _SpotCache:
    cache = _CACHES.get(id(store))
    if cache is None:
        cache = _SpotCache(store)
        _CACHES[id(store)] = cache
    return cache


def rank_and_counts(query_Z, query_species, query_ids, gallery_Z, gallery_ids,
                    gallery_species, gallery_image_ids, query_cache, gallery_cache):
    """v1's top 5, and the best lined-up spot count for each of the top 4."""
    n = len(query_Z)
    names = np.empty((n, 5), dtype=object)
    scores = np.full((n, 5), -np.inf, dtype=np.float32)
    inliers = np.zeros((n, 4), dtype=np.float32)
    for sp in np.unique(query_species):
        q = np.where(query_species == sp)[0]
        g = np.where(gallery_species == sp)[0]
        g = g[np.argsort(gallery_ids[g], kind="stable")]
        animals, starts = np.unique(gallery_ids[g], return_index=True)
        ends = np.r_[starts[1:], len(g)]
        S = cosine(query_Z[q], gallery_Z[g])
        best = np.maximum.reduceat(S, starts, axis=1)
        kk = min(5, best.shape[1])
        top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(best, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        names[q[:, None], np.arange(kk)] = animals[top]
        scores[np.ix_(q, np.arange(kk))] = np.take_along_axis(best, top, axis=1)
        for local, global_i in enumerate(q):
            q_xy, q_desc = query_cache.get(query_ids[global_i])
            for j in range(min(4, kk)):
                animal = int(top[local, j])
                a0, a1 = int(starts[animal]), int(ends[animal])
                segment = S[local, a0:a1]
                take = min(N_PHOTOS, a1 - a0)
                choice = np.argpartition(-segment, take - 1)[:take]
                best_count = 0
                for photo in g[a0 + choice]:
                    g_xy, g_desc = gallery_cache.get(gallery_image_ids[photo])
                    best_count = max(best_count, _match_inliers(q_xy, q_desc, g_xy, g_desc))
                inliers[global_i, j] = best_count
    return names, scores, inliers


def build_features(scores, candidate_counts, query_species, viewpoints, inliers) -> np.ndarray:
    """v1.4's inputs, plus log(1 + lined-up count) and the gap between the first two."""
    base = new_placement.build_features(scores, candidate_counts, query_species, viewpoints)
    logged = np.log1p(inliers)
    gap = (inliers[:, 0] - inliers[:, 1])[:, None]
    return np.column_stack((base, logged, gap)).astype(np.float32)


def features_for(query_Z, query_species, query_viewpoints, query_ids,
                 gallery_Z, gallery_ids, gallery_species, gallery_image_ids,
                 query_store: SiftStore, gallery_store: SiftStore):
    """Names and the logistic-regression inputs for one query set."""
    query_cache = _cache_for(query_store)
    gallery_cache = query_cache if query_store is gallery_store else _cache_for(gallery_store)
    names, scores, inliers = rank_and_counts(
        query_Z, query_species, query_ids, gallery_Z, gallery_ids, gallery_species,
        gallery_image_ids, query_cache, gallery_cache,
    )
    counts = new_placement.candidate_counts(names, gallery_ids)
    return names, build_features(scores, counts, query_species, query_viewpoints, inliers)
