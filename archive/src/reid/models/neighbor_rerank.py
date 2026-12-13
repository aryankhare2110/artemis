"""Experimental same-species query-neighbour vote for identity reranking.

The vote uses only descriptor similarities and the ranker's predictions for
other queries. It never reads query identities or labels.
"""

from __future__ import annotations

import numpy as np

from ..data import cosine

PEER_COUNT = 5
PEER_WEIGHT = 0.05


def rerank(query_X, query_species, names, scores, inliers,
           peer_count: int = PEER_COUNT, peer_weight: float = PEER_WEIGHT):
    """Reorder each query's top four IDs using weighted votes from nearby queries.

    Returns copies of the ranking arrays. The fifth candidate is left unchanged;
    SIFT counts follow their candidate when the top four are reordered.
    """
    names = names.copy()
    scores = scores.copy()
    inliers = inliers.copy()
    similarity = cosine(query_X, query_X)
    similarity[query_species[:, None] != query_species[None, :]] = -1
    np.fill_diagonal(similarity, -1)

    for i in range(len(query_X)):
        k = min(peer_count, max(0, len(query_X) - 1))
        if k == 0:
            continue
        peers = np.argpartition(-similarity[i], k - 1)[:k]
        votes: dict[str, float] = {}
        for j in peers:
            label = names[j, 0]
            if isinstance(label, str):
                votes[label] = votes.get(label, 0.0) + max(0.0, float(similarity[i, j]))
        scale = max(votes.values(), default=0.0)
        if scale <= 0:
            continue
        vote = np.array([votes.get(label, 0.0) / scale for label in names[i, :4]])
        adjusted = scores[i, :4] + peer_weight * vote
        order = np.argsort(-adjusted)
        names[i, :4] = names[i, :4][order]
        scores[i, :4] = adjusted[order]
        inliers[i, :4] = inliers[i, :4][order]
    return names, scores, inliers
