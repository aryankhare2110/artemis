"""v1.7: v1.6's ranking + an MLP blend + a SIFT bonus; placement also sees test twins.

Ranking (which animals, in which order):
  1. Per photo pair, v1.6's score: 0.5 * cosine + 0.5 * cosine after PCA→LDA (lda_projection).
     Each animal scores its best photo.
  2. Blend in an MLP classifier trained on the catalogue photos:
     score = (1 - MLP_WEIGHT) * v1.6 score + MLP_WEIGHT * sqrt(P_mlp(animal)).
  3. For the top SHORTLIST animals, count lined-up SIFT spots against each animal's
     N_PHOTOS closest photos (spot_counts._match_inliers) and add SIFT_GAMMA * log(1 + count).

Placement (where new_individual goes): v1.5's inputs (scores, photo counts, viewpoint,
spot counts) plus, if TWINS, how similar the photo is to the *other query photos*
(a new animal has all its photos in the test set). See D-028.

Everything that learns (LDA, MLP, placement model) is fitted on catalogue photos or on
validation splits of train only. archive/scripts/24_validate_v1_7.py and
archive/scripts/13_make_submission.py v1.7 both use this module.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data import cosine, unit_length
from . import new_placement, spot_counts, lda_projection

# Settings chosen on the D-021 folds (PROJECT.md §4, v1.7).
SIGNED_SQRT = False
LDA_PCA, LDA_DIM, LDA_ALPHA = 512, 128, 0.5
MLP_PCA, MLP_HIDDEN, MLP_L2, MLP_WEIGHT = 256, 1024, 1e-3, 0.10
SIFT_GAMMA, SHORTLIST, N_PHOTOS = 0.04, 8, 3
TWINS = True
PLACEMENT = "boosted"  # or "logistic" or "mlp"; boosted won on both D-021 folds


TRAIN_SEEDS = [0, 1, 2, 3, 4]  # validation splits the placement model learns from

_PAIR_COUNTS: dict[tuple[str, str], int] = {}


def spot_count(query_id, query_cache, gallery_id, gallery_cache) -> int:
    """Lined-up SIFT spots between two photos (cached; the count never changes)."""
    key = (query_id, gallery_id)
    if key not in _PAIR_COUNTS:
        q_xy, q_desc = query_cache.get(query_id)
        g_xy, g_desc = gallery_cache.get(gallery_id)
        _PAIR_COUNTS[key] = spot_counts._match_inliers(q_xy, q_desc, g_xy, g_desc)
    return _PAIR_COUNTS[key]


def prepare_descriptors(Z: np.ndarray) -> np.ndarray:
    """Unit-length descriptors, optionally signed-square-rooted first."""
    Z = unit_length(np.asarray(Z, dtype=np.float32))
    if SIGNED_SQRT:
        Z = unit_length((np.sign(Z) * np.sqrt(np.abs(Z))).astype(np.float32))
    return Z


class Ranker:
    """LDA projection + per-species MLP, fitted on one catalogue (gallery)."""

    def fit(self, gallery_X, gallery_ids, gallery_species, seed: int = 0) -> "Ranker":
        self.gallery_X, self.gallery_ids, self.gallery_species = gallery_X, gallery_ids, gallery_species
        self.projectors = lda_projection.fit_projectors(gallery_X, gallery_ids, gallery_species, LDA_PCA, LDA_DIM)
        self.gallery_P = lda_projection.project(gallery_X, gallery_species, self.projectors)
        self.per_species = {}
        for sp in np.unique(gallery_species):
            g = np.flatnonzero(gallery_species == sp)
            g = g[np.argsort(gallery_ids[g], kind="stable")]
            animals, starts = np.unique(gallery_ids[g], return_index=True)
            pca = mlp = None
            if MLP_WEIGHT > 0:
                pca = PCA(MLP_PCA, random_state=seed).fit(gallery_X[g])
                with np.errstate(all="ignore"):
                    mlp = MLPClassifier((MLP_HIDDEN,), alpha=MLP_L2, max_iter=300, random_state=seed).fit(
                        unit_length(pca.transform(gallery_X[g])), gallery_ids[g])
                assert np.array_equal(mlp.classes_, animals)
            self.per_species[sp] = dict(g=g, animals=animals, starts=starts,
                                        ends=np.r_[starts[1:], len(g)], pca=pca, mlp=mlp)
        return self

    def rank(self, query_X, query_species, query_image_ids, query_cache,
             gallery_image_ids, gallery_cache):
        """Top-5 animal names, their scores, and spot counts for the top 4."""
        n = len(query_X)
        names = np.empty((n, 5), dtype=object)
        scores = np.full((n, 5), -np.inf, dtype=np.float32)
        inliers = np.zeros((n, 4), dtype=np.float32)
        query_P = lda_projection.project(query_X, query_species, self.projectors)
        for sp, d in self.per_species.items():
            qi = np.flatnonzero(query_species == sp)
            if not len(qi):
                continue
            g = d["g"]
            photo = ((1 - LDA_ALPHA) * cosine(query_X[qi], self.gallery_X[g])
                     + LDA_ALPHA * cosine(query_P[qi], self.gallery_P[g]))
            best = np.maximum.reduceat(photo, d["starts"], axis=1)
            blend = best
            if d["mlp"] is not None and MLP_WEIGHT > 0:
                with np.errstate(all="ignore"):
                    prob = d["mlp"].predict_proba(unit_length(d["pca"].transform(query_X[qi])))
                blend = (1 - MLP_WEIGHT) * best + MLP_WEIGHT * np.sqrt(prob)
            short = np.argsort(-blend, axis=1)[:, :SHORTLIST]
            for li, r in enumerate(qi):
                cand = short[li]
                counts = np.zeros(len(cand))
                for k, a in enumerate(cand):
                    s0, s1 = d["starts"][a], d["ends"][a]
                    take = min(N_PHOTOS, s1 - s0)
                    choice = np.argpartition(-photo[li, s0:s1], take - 1)[:take]
                    for c in choice:
                        counts[k] = max(counts[k], spot_count(
                            query_image_ids[r], query_cache, gallery_image_ids[g[s0 + c]], gallery_cache))
                value = blend[li, cand] + SIFT_GAMMA * np.log1p(counts)
                order = np.argsort(-value)
                kk = min(5, len(cand))
                names[r, :kk] = d["animals"][cand[order[:kk]]]
                scores[r, :kk] = value[order[:kk]]
                inliers[r, :min(4, kk)] = counts[order[:min(4, kk)]]
        return names, scores, inliers


def twin_features(query_X, query_species, names, scores) -> np.ndarray:
    """How each query photo relates to the *other* query photos of its species."""
    S = cosine(query_X, query_X)
    np.fill_diagonal(S, -1)
    S[query_species[:, None] != query_species[None, :]] = -1
    top3 = -np.sort(-S, axis=1)[:, :3]
    twin = S.argmax(axis=1)
    return np.column_stack([
        top3,
        top3[:, 0] - scores[:, 0],                       # closer to a query twin than to the catalogue?
        np.log1p((S > 0.7).sum(axis=1)),
        np.log1p((S > 0.6).sum(axis=1)),
        (names[twin, 0] == names[:, 0]).astype(float),   # does the twin agree on the top animal?
        scores[twin, 0],
    ]).astype(np.float32)


def placement_features(names, scores, inliers, gallery_ids, query_species, query_viewpoints,
                       query_X) -> np.ndarray:
    counts = new_placement.candidate_counts(names, gallery_ids)
    X = spot_counts.build_features(scores, counts, query_species, query_viewpoints, inliers)
    if TWINS:
        X = np.column_stack([X, twin_features(query_X, query_species, names, scores)])
    return X


def fit_placement(features, labels):
    """Learn P(new, v1's 1st..4th animal, other) for each query (see new_placement)."""
    if PLACEMENT == "logistic":
        return new_placement.fit(features, labels)
    if PLACEMENT == "mlp":
        model = make_pipeline(StandardScaler(), MLPClassifier(
            (64,), alpha=1e-2, max_iter=500, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=20, random_state=0))
        with np.errstate(all="ignore"):
            return model.fit(features, labels)
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          random_state=0).fit(features, labels)


def placement_probabilities(model, features) -> np.ndarray:
    if PLACEMENT == "logistic":
        return new_placement.class_probabilities(model, features)
    out = np.zeros((len(features), new_placement.N_CLASSES))
    classes = (model[-1] if PLACEMENT == "mlp" else model).classes_
    with np.errstate(all="ignore"):
        out[:, classes.astype(int)] = model.predict_proba(features)
    return out
