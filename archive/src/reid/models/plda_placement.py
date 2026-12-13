"""v1.8: v1.7 with two new clues for the new-animal decision, and 10 training splits.

The ranking (which animals, in which order) is exactly v1.7's (v1_7.Ranker).
The placement model (where new_individual goes) gets, on top of v1.7's inputs:
  1. PLDA scores (reid.plda): "does this photo belong to this animal, or to a new one?"
     as a likelihood ratio, with each animal enrolled once per side (left / right / other).
     For the top 5 animals, plus the best score over all animals and its margin.
  2. Filtered spot counts (reid.keypoint_filter): lined-up SIFT spots for the top 4
     animals after dropping background-like keypoints. New animals almost never reach
     10 such spots with a wrong animal.
It is trained on 10 validation splits instead of 5.

scripts/33_validate_v1_8.py validates this module; scripts/20_make_submission.py v1.8
uses it to write the submission. See D-031 and PROJECT.md §4, v1.8.
"""

from __future__ import annotations

import numpy as np

from ..data import cosine
from ..plda import PLDA
from . import v1_7, v2_lda

TRAIN_SEEDS = list(range(10))
PLDA_DIM = 150  # PCA dimensions before PLDA
SIDE = {"left": "L", "frontleft": "L", "backleft": "L", "right": "R", "frontright": "R", "backright": "R"}
CLIP = 300.0


def extra_features(ranker, names, query_X, query_species, query_image_ids, gallery_viewpoints,
                   gallery_image_ids, filtered_cache):
    """PLDA scores (9 columns) and filtered spot counts (4 columns) for each query."""
    n = len(query_X)
    plda_cols = np.zeros((n, 9), dtype=np.float32)
    spots = np.zeros((n, 4), dtype=np.float32)
    query_P = v2_lda.project(query_X, query_species, ranker.projectors)
    side = np.array([SIDE.get(v, "O") for v in gallery_viewpoints])
    for sp, d in ranker.per_species.items():
        qi = np.flatnonzero(query_species == sp)
        if not len(qi):
            continue
        g = d["g"]
        a_index = {a: k for k, a in enumerate(d["animals"])}
        photo = ((1 - v1_7.LDA_ALPHA) * cosine(query_X[qi], ranker.gallery_X[g])
                 + v1_7.LDA_ALPHA * cosine(query_P[qi], ranker.gallery_P[g]))

        # PLDA, one identity per (animal, side); an animal's score is its best side
        fitted = getattr(ranker, "fitted_plda", None)
        model = (fitted[sp] if fitted is not None
                 else PLDA(pca_dim=PLDA_DIM).fit(ranker.gallery_X[g], ranker.gallery_ids[g]))
        Tq, Tg = model.transform(query_X[qi]), model.transform(ranker.gallery_X[g])
        keys = np.array([f"{a}|{s}" for a, s in zip(ranker.gallery_ids[g], side[g])])
        sub, inv = np.unique(keys, return_inverse=True)
        means = np.vstack([Tg[inv == u].mean(axis=0) for u in range(len(sub))])
        per_sub = model.llr(Tq, means, np.bincount(inv).astype(float))
        per_animal = np.full((len(qi), len(d["animals"])), -1e9)
        for j, key in enumerate(sub):
            k = a_index[key.split("|")[0]]
            per_animal[:, k] = np.maximum(per_animal[:, k], per_sub[:, j])
        per_photo = np.maximum.reduceat(model.llr(Tq, Tg, np.ones(len(g))), d["starts"], axis=1)
        ranked = -np.sort(-per_animal, axis=1)

        for li, r in enumerate(qi):
            top = [a_index[a] for a in names[r] if isinstance(a, str)]
            v = per_animal[li, top[:5]]
            plda_cols[r, :len(v)] = np.clip(v, -CLIP, CLIP)
            plda_cols[r, 5] = np.clip(per_photo[li, top[0]], -CLIP, CLIP)
            plda_cols[r, 6] = np.clip(ranked[li, 0], -CLIP, CLIP)
            plda_cols[r, 7] = np.clip(ranked[li, 0] - ranked[li, 1], -CLIP, CLIP)
            plda_cols[r, 8] = float(np.argmax(per_animal[li]) == top[0])
            # filtered spots against each of the top 4 animals' 3 closest photos (as in v1.7)
            q_xy, q_desc = filtered_cache.get(query_image_ids[r])
            for j in range(min(4, len(top))):
                k = top[j]
                s0, s1 = d["starts"][k], d["ends"][k]
                take = min(3, s1 - s0)
                for c in np.argpartition(-photo[li, s0:s1], take - 1)[:take]:
                    g_xy, g_desc = filtered_cache.get(gallery_image_ids[g[s0 + c]])
                    spots[r, j] = max(spots[r, j], _count(q_xy, q_desc, g_xy, g_desc))
    return plda_cols, spots


def _count(q_xy, q_desc, g_xy, g_desc) -> int:
    from ..keypoint_filter import match_with_inliers
    return match_with_inliers(q_xy, q_desc, g_xy, g_desc)[0]


def placement_features(ranker, names, scores, inliers, query_X, query_species, query_viewpoints,
                       query_image_ids, gallery_ids, gallery_viewpoints, gallery_image_ids,
                       filtered_cache) -> np.ndarray:
    base = v1_7.placement_features(names, scores, inliers, gallery_ids, query_species,
                                   query_viewpoints, query_X)
    plda_cols, spots = extra_features(ranker, names, query_X, query_species, query_image_ids,
                                      gallery_viewpoints, gallery_image_ids, filtered_cache)
    return np.column_stack([base, plda_cols, np.log1p(spots),
                            (spots[:, 0] - spots[:, 1])[:, None], (spots[:, 0] >= 10)[:, None]])
