"""v1 baseline: nearest-neighbour ranking + one similarity threshold
(decision log D-007, D-019 in archive/notes/project_log.md).

How it works, in plain words:
  1. Every photo is a list of 2,152 numbers (the global descriptor). We scale
     each list to length 1 and measure how alike two photos are with cosine
     similarity (1 = identical direction, 0 = unrelated).
  2. For a query photo, every known animal of the same species gets a score:
     the similarity of that animal's single most similar gallery photo.
  3. Animals are ranked by that score.
  4. If even the best score is below THRESHOLD, the photo probably shows an
     animal we've never seen, so "new_individual" goes first. Otherwise it goes
     second. The remaining slots are filled with the next-best animals, so we
     always give 5 guesses.

The only thing "learned" is THRESHOLD, picked on the validation split.
"""

from __future__ import annotations

import numpy as np

from ..data import NEW, cosine

# Tuned on validation seeds 0-4 (archive/scripts/03_validate_v1.py); see D-019.
THRESHOLD = 0.525


def top_identities(query_Z, query_species, gallery_Z, gallery_ids, gallery_species, k=5):
    """For each query: the k best animals (same species) and their scores.

    Returns (names, scores): arrays of shape (n_query, k), best first.
    """
    n = len(query_Z)
    names = np.empty((n, k), dtype=object)
    scores = np.full((n, k), -np.inf, dtype=np.float32)
    for sp in np.unique(query_species):
        q = np.where(query_species == sp)[0]
        g = np.where(gallery_species == sp)[0]
        # Sort gallery photos by animal, so each animal's photos sit side by side.
        g = g[np.argsort(gallery_ids[g], kind="stable")]
        animals, starts = np.unique(gallery_ids[g], return_index=True)
        S = cosine(query_Z[q], gallery_Z[g])                  # (queries, photos)
        best_per_animal = np.maximum.reduceat(S, starts, axis=1)  # (queries, animals)
        kk = min(k, len(animals))
        top = np.argpartition(-best_per_animal, kk - 1, axis=1)[:, :kk]
        top_scores = np.take_along_axis(best_per_animal, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        names[q, :kk] = animals[top]
        scores[q, :kk] = np.take_along_axis(top_scores, order, axis=1)
    return names, scores


def place_new(names, scores, threshold: float = THRESHOLD) -> list[list[str]]:
    """Turn ranked animals into 5 guesses with new_individual at rank 1 or 2."""
    out = []
    for row_names, best in zip(names, scores[:, 0]):
        animals = [a for a in row_names if a is not None]
        guesses = [NEW] + animals[:4] if best < threshold else animals[:1] + [NEW] + animals[1:4]
        out.append(guesses)
    return out


def predict(query_Z, query_species, gallery_Z, gallery_ids, gallery_species,
            threshold: float = THRESHOLD) -> list[list[str]]:
    names, scores = top_identities(query_Z, query_species, gallery_Z, gallery_ids,
                                   gallery_species)
    return place_new(names, scores, threshold)
