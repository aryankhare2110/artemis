"""v2.0 candidate: v1.8 + hubness inputs + filtered-spot re-rank, placement trained on mixed splits.

Built as a Kaggle check (D-035): on the test-like ruler it gained +0.020 on one validation
half and -0.001 on the other, and it lost slightly on the old ruler, so the local evidence
is split (scripts/36_try_last_ideas.py, "all three").

Changes over v1.8:
  1. Filtered-spot re-rank: the top 4 animals are re-sorted with
     score + RERANK_GAMMA * log(1 + filtered spot count).
  2. Hubness inputs for placement (CSLS, Lample et al. 2018): how similar the photo is to its
     10 / 50 nearest catalogue photos, how similar each top animal's best photo is to its 10
     nearest query photos, and the CSLS-corrected scores 2s - r_query - r_animal (top 3).
  3. The placement model learns from splits grouped at 0.85 AND at 0.72 (different-occasion
     known animals), 10 of each.
"""

from __future__ import annotations

import numpy as np

from ..data import cosine
from ..keypoint_filter import match_with_inliers
from . import v1_7, v1_8, v2_lda

RERANK_GAMMA = 0.04
TRAIN_GROUPINGS = (0.85, 0.72)


def hubness_and_spots(ranker, names, query_X, query_species, query_image_ids, gallery_image_ids, filtered):
    """Hubness inputs (8 columns) and filtered spot counts for the top 5 animals."""
    n = len(query_X)
    hub = np.zeros((n, 8), np.float32)
    spots = np.zeros((n, 5), np.float32)
    query_P = v2_lda.project(query_X, query_species, ranker.projectors)
    for sp, d in ranker.per_species.items():
        qi = np.flatnonzero(query_species == sp)
        if not len(qi):
            continue
        g = d["g"]
        photo = ((1 - v1_7.LDA_ALPHA) * cosine(query_X[qi], ranker.gallery_X[g])
                 + v1_7.LDA_ALPHA * cosine(query_P[qi], ranker.gallery_P[g]))
        ordered = -np.sort(-photo, axis=1)
        r_q10, r_q50 = ordered[:, :10].mean(axis=1), ordered[:, :50].mean(axis=1)
        r_photo = -np.sort(-photo, axis=0)[:10].mean(axis=0)
        a_index = {a: k for k, a in enumerate(d["animals"])}
        for li, r in enumerate(qi):
            top = [a_index[a] for a in names[r] if isinstance(a, str)]
            hub[r, 0], hub[r, 1] = r_q10[li], r_q50[li]
            q_xy, q_desc = filtered.get(query_image_ids[r])
            for j, k in enumerate(top[:5]):
                s0, s1 = d["starts"][k], d["ends"][k]
                best = s0 + int(np.argmax(photo[li, s0:s1]))
                if j < 3:
                    hub[r, 2 + j] = r_photo[best]
                    hub[r, 5 + j] = 2 * photo[li, best] - r_q10[li] - r_photo[best]
                take = min(3, s1 - s0)
                for c in np.argpartition(-photo[li, s0:s1], take - 1)[:take]:
                    g_xy, g_desc = filtered.get(gallery_image_ids[g[s0 + c]])
                    spots[r, j] = max(spots[r, j], match_with_inliers(q_xy, q_desc, g_xy, g_desc)[0])
    return hub, spots


def rank_and_features(ranker, query_X, query_species, query_viewpoints, query_image_ids,
                      query_cache, gallery_ids, gallery_viewpoints, gallery_image_ids, gallery_cache,
                      filtered):
    """v1.7 ranking, filtered-spot re-rank of the top 4, then v1.8 inputs + hubness inputs."""
    names, scores, inliers = ranker.rank(query_X, query_species, query_image_ids, query_cache,
                                         gallery_image_ids, gallery_cache)
    hub, spots = hubness_and_spots(ranker, names, query_X, query_species, query_image_ids,
                                   gallery_image_ids, filtered)
    boosted = scores[:, :4] + RERANK_GAMMA * np.log1p(spots[:, :4])
    order = np.argsort(-boosted, axis=1)
    names = names.copy()
    scores = scores.copy()
    names[:, :4] = np.take_along_axis(names[:, :4], order, axis=1)
    scores[:, :4] = np.take_along_axis(boosted, order, axis=1)
    inliers = np.take_along_axis(inliers, order, axis=1)
    F = v1_8.placement_features(ranker, names, scores, inliers, query_X, query_species, query_viewpoints,
                                query_image_ids, gallery_ids, gallery_viewpoints, gallery_image_ids, filtered)
    return names, np.column_stack([F, hub])
