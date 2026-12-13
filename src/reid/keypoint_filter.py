"""A learned filter that drops background-like SIFT keypoints before matching.

Why: plain spot matching finds about 10 lined-up spots with *some* wrong animal for a
typical new animal, mostly from grass, bark and other background texture. The filter
learns which keypoints are useful from catalogue photos only:
  - useful: RANSAC inliers between two photos of the same animal from different occasions
            (different near-duplicate groups);
  - not useful: inliers between photos of different animals, plus a sample of keypoints
            that never matched.
A gradient-boosted classifier on each keypoint's RootSIFT values and its position in the
cut-out scores every keypoint; matching then keeps the top half.

Effect (PROJECT.md §4, v1.5): for new animals, "10+ lined-up spots with a wrong animal"
drops from 63% to 9%. It also removes some true matches, so it is used only as an extra
input to the placement model, never to rank animals.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import cosine

RATIO, TOL_PX, RANSAC_ITERS = 0.75, 12.0, 40  # same matcher settings as spot_counts._match_inliers
KEEP_FRACTION = 0.5


def match_with_inliers(q_xy, q_desc, g_xy, g_desc):
    """Lowe ratio test + 2-point similarity RANSAC. Returns (count, query inlier idx, gallery inlier idx)."""
    empty = np.array([], dtype=int)
    if len(q_desc) < 2 or len(g_desc) < 2:
        return 0, empty, empty
    with np.errstate(all="ignore"):
        d2 = np.maximum((q_desc * q_desc).sum(1)[:, None] + (g_desc * g_desc).sum(1)[None, :]
                        - 2 * q_desc @ g_desc.T, 0)
    part = np.argpartition(d2, 1, axis=1)[:, :2]
    rows = np.arange(len(q_desc))[:, None]
    near = np.take_along_axis(d2, part, axis=1)
    order = np.argsort(near, axis=1)
    nn = part[rows, order][:, 0]
    first, second = near[rows, order][:, 0], near[rows, order][:, 1]
    keep = np.flatnonzero((second > 1e-6) & (first < RATIO ** 2 * second))
    src, dst = q_xy[keep], g_xy[nn[keep]]
    if len(src) < 4:
        return 0, empty, empty
    rng = np.random.default_rng(0)
    best, best_mask = 0, None
    for _ in range(RANSAC_ITERS):
        i, j = rng.choice(len(src), 2, replace=False)
        vs, vd = src[j] - src[i], dst[j] - dst[i]
        ns, nd = np.hypot(*vs), np.hypot(*vd)
        if ns < 1e-3 or nd < 1e-3:
            continue
        scale = nd / ns
        angle = np.arctan2(vd[1], vd[0]) - np.arctan2(vs[1], vs[0])
        R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
        predicted = scale * (src @ R.T) + (dst[i] - scale * (R @ src[i]))
        mask = np.hypot(*(predicted - dst).T) < TOL_PX
        if mask.sum() > best:
            best, best_mask = int(mask.sum()), mask
    if best_mask is None:
        return 0, empty, empty
    return best, keep[best_mask], nn[keep][best_mask]


def keypoint_features(xy, desc) -> np.ndarray:
    """RootSIFT (128) + position within the cut-out + how many keypoints the photo has."""
    root = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-7))
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    nxy = (xy - lo) / np.maximum(hi - lo, 1)
    edge = np.minimum(nxy, 1 - nxy).min(axis=1, keepdims=True)
    centre = np.hypot(*(nxy - 0.5).T)[:, None]
    count = np.full((len(xy), 1), np.log1p(len(xy)))
    return np.hstack([root, nxy, edge, centre, count]).astype(np.float32)


def train_filter(rows, X, ids, species, groups, image_ids, cache, n_photos: int = 1400, seed: int = 0):
    """Fit the usefulness classifier on catalogue photos `rows` (indices into the train table)."""
    rng = np.random.default_rng(seed)
    sample = rng.choice(rows, size=min(n_photos, len(rows)), replace=False)
    S = cosine(X[sample], X[rows])
    feats, labels = [], []
    for k, i in enumerate(sample):
        same = (ids[rows] == ids[i]) & (groups[rows] != groups[i])
        diff = (ids[rows] != ids[i]) & (species[rows] == species[i])
        positives = rows[same][np.argsort(-S[k, same])[:2]] if same.any() else []
        negatives = rows[diff][np.argsort(-S[k, diff])[:2]]
        xy, desc = cache.get(image_ids[i])
        if len(desc) < 10:
            continue
        F = keypoint_features(xy, desc)
        good, bad = set(), set()
        for j in positives:
            count, q_idx, _ = match_with_inliers(xy, desc, *cache.get(image_ids[j]))
            if count >= 6:
                good.update(q_idx.tolist())
        for j in negatives:
            count, q_idx, _ = match_with_inliers(xy, desc, *cache.get(image_ids[j]))
            if count >= 4:
                bad.update(q_idx.tolist())
        bad -= good
        never = np.setdiff1d(np.arange(len(desc)), list(good | bad))
        if len(never):
            never = rng.choice(never, size=min(len(never), max(5, len(good))), replace=False)
        for idx, label in [(list(good), 1), (list(bad), 0), (list(never), 0)]:
            if len(idx):
                feats.append(F[idx])
                labels.append(np.full(len(idx), label))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          random_state=0).fit(np.vstack(feats), np.concatenate(labels))


class FilteredCache:
    """Keypoints of each photo after dropping the least useful ones (cached)."""

    def __init__(self, model, cache):
        self.model, self.cache, self._kept = model, cache, {}

    def get(self, image_id):
        if image_id not in self._kept:
            xy, desc = self.cache.get(image_id)
            if len(desc) >= 10:
                p = self.model.predict_proba(keypoint_features(xy, desc))[:, 1]
                top = np.argsort(-p)[:max(10, int(len(desc) * KEEP_FRACTION))]
                xy, desc = xy[top], desc[top]
            self._kept[image_id] = (xy, desc)
        return self._kept[image_id]
