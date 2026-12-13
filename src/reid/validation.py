"""Local validation split (decision log D-012 in archive/notes/project_log.md).

Plain-language version: we hide part of the training data and pretend it is
the test set.

1. Per species, hide ~20% of the animals completely. Their photos become
   queries whose correct answer is "new_individual".
2. For every other animal, link its photos that are near-identical (cosine
   similarity > 0.85) into groups, and hide ~30% of the groups as queries
   ("known" queries). An animal always keeps at least one group visible.
   Hiding whole groups stops a photo being matched to its own burst-twin,
   which the real test doesn't allow either (see PROJECT.md, Data findings).
3. Per species, keep a random subset of queries so that new animals make up
   the target share (40% hyena, 60% leopard for now). Queries left out are
   not used at all (not in the gallery either), so nothing leaks.

Known limitation: an animal with a single photo can never be a "known" query,
because hiding its only photo leaves nothing to match against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .data import NEW, cosine

TAU = 0.85
FRAC_NEW_IDENTITIES = 0.20
FRAC_GROUPS_HELD_OUT = 0.30
NEW_SHARE = {"hyena": 0.40, "leopard": 0.60}


@dataclass
class Split:
    query: np.ndarray      # row numbers (into train) of the pretend-test photos
    gallery: np.ndarray    # row numbers of the photos the model may learn from
    truth: np.ndarray      # correct answer per query: identity or "new_individual"
    n_in_gallery: np.ndarray  # photos of the query's animal in the gallery (0 = new)


def near_duplicate_groups(identities: np.ndarray, Z: np.ndarray, tau: float = TAU) -> np.ndarray:
    """Group label per train row: photos of one animal linked by similarity > tau."""
    groups = np.empty(len(identities), dtype=np.int64)
    next_label = 0
    for ident in np.unique(identities):
        rows = np.where(identities == ident)[0]
        S = cosine(Z[rows], Z[rows])
        n, labels = connected_components(csr_matrix(S > tau), directed=False)
        groups[rows] = labels + next_label
        next_label += n
    return groups


def make_split(train: pd.DataFrame, groups: np.ndarray, seed: int,
               new_share: dict[str, float] = NEW_SHARE,
               frac_new_ids: float = FRAC_NEW_IDENTITIES,
               frac_groups: float = FRAC_GROUPS_HELD_OUT) -> Split:
    rng = np.random.default_rng(seed)
    ids = train.identity.to_numpy()
    species = train.species.to_numpy()
    query_rows, drop_rows = [], []
    for sp, share in new_share.items():
        sp_ids = np.unique(ids[species == sp])
        new_ids = rng.choice(sp_ids, size=int(round(frac_new_ids * len(sp_ids))), replace=False)
        new_rows = np.where(np.isin(ids, new_ids))[0]
        known_rows = []
        for ident in np.setdiff1d(sp_ids, new_ids):
            rows = np.where(ids == ident)[0]
            g = np.unique(groups[rows])
            if len(g) < 2:          # need at least one group left in the gallery
                continue
            rng.shuffle(g)
            k = max(1, int(round(frac_groups * len(g))))
            known_rows.append(rows[np.isin(groups[rows], g[:k])])
        known_rows = np.concatenate(known_rows)
        # Balance to the target share of new-animal queries.
        n_k, n_n = len(known_rows), len(new_rows)
        if n_n / (n_k + n_n) > share:
            keep = rng.choice(n_n, size=int(round(n_k * share / (1 - share))), replace=False)
            drop_rows.append(np.delete(new_rows, keep))
            new_rows = new_rows[keep]
        else:
            keep = rng.choice(n_k, size=int(round(n_n * (1 - share) / share)), replace=False)
            drop_rows.append(np.delete(known_rows, keep))
            known_rows = known_rows[keep]
        # Images of hidden animals that are not queries must not be in the gallery.
        drop_rows.append(np.setdiff1d(np.where(np.isin(ids, new_ids))[0], new_rows))
        query_rows += [known_rows, new_rows]
    query = np.sort(np.concatenate(query_rows))
    excluded = np.zeros(len(train), bool)
    excluded[query] = True
    excluded[np.concatenate(drop_rows)] = True
    gallery = np.where(~excluded)[0]
    gallery_ids = set(ids[gallery])
    truth = np.array([ids[i] if ids[i] in gallery_ids else NEW for i in query], dtype=object)
    counts = pd.Series(ids[gallery]).value_counts()
    n_in_gallery = np.array([counts.get(t, 0) for t in truth])
    return Split(query=query, gallery=gallery, truth=truth, n_in_gallery=n_in_gallery)
