"""Scratch V8 evidence used for v2.4's novelty placement.

Gallery models are fitted on labeled catalogue photos. The keypoint filter is
fitted on the supplied training scope. Query neighbors contribute unlabeled
visual similarities and geometric evidence only.
"""

from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from scipy.special import expit, softmax
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize

from ..data import SiftStore
from ..keypoint_filter import FilteredCache, train_filter
from ..plda import PLDA
from ..validation import near_duplicate_groups

FLANKS = {"left": -1, "frontleft": -1, "backleft": -1, "right": 1, "frontright": 1, "backright": 1}
MAX_POINTS = 240
PAIR_BATCH = 48
RATIO = 0.82
BASE_WIDTH = 16
RESCUE_WIDTH = 24
CORE = ("flank", "sift", "gallery", "mlp", "peer")


def top_columns(scores, limit):
    limit = min(limit, scores.shape[1])
    indices = np.argpartition(-scores, limit - 1, axis=1)[:, :limit]
    order = np.argsort(-np.take_along_axis(scores, indices, axis=1), axis=1, kind="stable")
    return np.take_along_axis(indices, order, axis=1)


def take(scores, indices):
    return np.take_along_axis(scores, indices, axis=1)


def columns(*arrays):
    return np.stack(arrays, axis=-1).astype(np.float32)


def fit_metric_projection(x_gallery, group, counts):
    """Learn a regularized discriminant projection from the labeled gallery."""
    dimension = min(320, x_gallery.shape[0] - 1, x_gallery.shape[1])
    pca = PCA(n_components=dimension, svd_solver="randomized", random_state=10, iterated_power=3)
    pca.fit(x_gallery)
    gallery = pca.transform(x_gallery)
    means = np.zeros((len(counts), dimension), dtype=gallery.dtype)
    np.add.at(means, group, gallery)
    means /= counts[:, None]

    residual = gallery - means[group]
    within = residual.T @ residual / max(1, len(gallery) - len(counts))
    ridge = 0.20 * np.trace(within) / dimension
    spread, basis = eigh(within)
    whitening = basis / np.sqrt(np.maximum(spread, 0) + max(ridge, 1e-8))

    weights = np.sqrt(counts / (counts + 5)).astype(gallery.dtype)
    centered = means - np.average(means, axis=0, weights=weights).astype(gallery.dtype)
    between = (centered * weights[:, None]) @ whitening
    separation, directions = eigh(between.T @ between / len(counts))
    selected = slice(-min(144, len(counts) - 1, dimension), None)
    strengths = np.maximum(separation[selected], 0)
    scaling = (strengths / (strengths + 0.5)) ** 0.25
    projection = (whitening @ directions[:, selected]) * scaling
    return pca, projection


def metric_features(x_gallery, x_query, group, counts, fitted=None):
    pca, projection = fitted if fitted is not None else fit_metric_projection(x_gallery, group, counts)
    return normalize(pca.transform(x_gallery) @ projection), normalize(pca.transform(x_query) @ projection)


def retrieval(images, features, gallery, query, *, evidence, shortlist, metric=None):
    labels = images["identity"].to_numpy()
    views = images["viewpoint"].to_numpy()
    gallery = gallery[np.argsort(labels[gallery], kind="stable")]
    identities, starts, counts = np.unique(labels[gallery], return_index=True, return_counts=True)
    group = np.repeat(np.arange(len(identities)), counts)
    x_gallery, x_query = features[gallery], features[query]
    gallery_view, query_view = views[gallery], views[query]

    raw = x_query @ x_gallery.T
    raw_identity = np.maximum.reduceat(raw, starts, axis=1)
    raw_top = top_columns(raw_identity, 5)
    met_gallery, met_query = metric_features(x_gallery, x_query, group, counts, metric)
    metric = met_query @ met_gallery.T
    metric_identity = np.maximum.reduceat(metric, starts, axis=1)
    fused = 0.58 * raw + 0.42 * metric
    fused_identity = np.maximum.reduceat(fused, starts, axis=1)
    candidates = shortlist(
        query, gallery, identities, starts, counts, fused_identity,
    )
    candidate_scores = take(fused_identity, candidates)
    raw_scores = take(raw_identity, candidates)
    metric_scores = take(metric_identity, candidates)

    # Compute query-neighbor support without using query labels.
    query_similarity = 0.58 * (x_query @ x_query.T) + 0.42 * (met_query @ met_query.T)
    np.fill_diagonal(query_similarity, -np.inf)
    if len(query) > 1:
        neighbors = top_columns(query_similarity, min(5, len(query) - 1))
        neighbor_similarity = take(query_similarity, neighbors)
    else:
        neighbors = np.zeros((len(query), 1), dtype=int)
        neighbor_similarity = np.zeros_like(neighbors, dtype=np.float32)
    neighbor_weights = softmax(18 * neighbor_similarity, axis=1)
    neighbor_scores = fused_identity[neighbors[:, :, None], candidates[:, None, :]]
    neighbor_agreement = candidates[neighbors, 0][:, :, None] == candidates[:, None, :]
    peer_score = np.sum(neighbor_scores * neighbor_weights[:, :, None], axis=1)
    peer_agreement = np.sum(neighbor_agreement * neighbor_weights[:, :, None], axis=1)

    top_images = top_columns(fused, 30)
    image_support = group[top_images][:, :, None] == candidates[:, None, :]
    top_gallery_scores = take(fused, top_images)
    top_image_weights = softmax(16 * top_gallery_scores, axis=1)
    support = np.sum(image_support, axis=1)
    weighted_support = np.sum(image_support * top_image_weights[:, :, None], axis=1)

    centroids = normalize(np.add.reduceat(x_gallery, starts, axis=0))
    centroid_score = take(x_query @ centroids.T, candidates)
    same_view = (query_view[:, None] == gallery_view[None, :]) & (query_view[:, None] != "missing")
    same_view_count = take(np.add.reduceat(same_view, starts, axis=1), candidates)
    same_view_score = take(np.maximum.reduceat(np.where(same_view, fused, -1), starts, axis=1), candidates)
    top_gallery_view = gallery_view[top_images[:, 0]]
    raw_ranks = np.argsort(np.argsort(-raw_identity, axis=1, kind="stable"), axis=1)
    metric_ranks = np.argsort(np.argsort(-metric_identity, axis=1, kind="stable"), axis=1)
    raw_sorted = take(raw_identity, raw_top)
    metric_sorted = take(metric_identity, top_columns(metric_identity, 5))
    match_both = raw_top[:, 0] == top_columns(metric_identity, 1)[:, 0]

    candidate_features = columns(
        candidate_scores, raw_scores, metric_scores, centroid_score,
        candidate_scores - candidate_scores[:, :1],
        raw_scores - raw_sorted[:, :1], metric_scores - metric_sorted[:, :1],
        np.log1p(take(raw_ranks, candidates)), np.log1p(take(metric_ranks, candidates)),
        np.log1p(counts[candidates]), np.log1p(same_view_count), same_view_score,
        np.log1p(support), weighted_support, peer_score, peer_score - candidate_scores,
        peer_agreement,
    )
    novelty_features = columns(
        candidate_scores[:, 0], candidate_scores[:, 1], candidate_scores[:, 4],
        candidate_scores[:, 0] - candidate_scores[:, 1],
        candidate_scores[:, 0] - candidate_scores[:, -1],
        raw_sorted[:, 0], raw_sorted[:, 0] - raw_sorted[:, 1],
        metric_sorted[:, 0], metric_sorted[:, 0] - metric_sorted[:, 1],
        match_both, centroid_score[:, 0], same_view_score[:, 0],
        query_view == "missing", query_view == top_gallery_view,
        np.log1p(counts[candidates[:, 0]]), np.log1p(support[:, 0]), weighted_support[:, 0],
        neighbor_similarity[:, 0], peer_agreement[:, 0], peer_score[:, 0],
        fused_identity.std(axis=1),
    )
    result = {
        "raw_labels": identities[raw_top], "raw_score": raw_sorted[:, 0],
        "labels": identities[candidates], "fused_score": candidate_scores[:, 0],
        "candidates": candidate_features, "novelty": novelty_features,
    }

    result.update(evidence(query, gallery, query_view, gallery_view, fused, candidates, starts, counts))
    return result


def flank_codes(views):
    return np.array([FLANKS.get(view, 0) for view in views], dtype=np.int8)


def flank_evidence(query_side, gallery_side, fused, candidates, starts):
    known_side = (query_side[:, None] != 0) & (gallery_side[None, :] != 0)
    same = known_side & (query_side[:, None] == gallery_side[None, :])
    opposite = known_side & ~same
    same_count = np.take_along_axis(np.add.reduceat(same, starts, axis=1), candidates, axis=1)
    same_score = np.take_along_axis(np.maximum.reduceat(np.where(same, fused, -1), starts, axis=1), candidates, axis=1)
    opposite_score = np.take_along_axis(
        np.maximum.reduceat(np.where(opposite, fused, -1), starts, axis=1), candidates, axis=1,
    )
    pair_features = np.stack([np.log1p(same_count), same_score, opposite_score], axis=-1).astype(np.float32)
    query_features = np.column_stack([
        query_side != 0, same_score[:, 0], opposite_score[:, 0], same_score.max(axis=1), opposite_score.max(axis=1),
    ]).astype(np.float32)
    return same, pair_features, query_features


def geometric_evidence(source, target, quality):
    """Use two-point similarity hypotheses and score geometrically consistent matches."""
    matches = len(source)
    if matches < 4:
        return (0, 0, matches)
    top = np.argsort(-quality, kind="stable")[:11]
    first, second = np.triu_indices(len(top), k=1)
    first, second = top[first], top[second]
    delta_source, delta_target = source[second] - source[first], target[second] - target[first]
    usable = (np.abs(delta_source) > 0.035) & (np.abs(delta_target) > 0.035)
    first = first[usable]
    scales = delta_target[usable] / delta_source[usable]
    plausible = (np.abs(scales) >= 0.4) & (np.abs(scales) <= 2.5)
    first, scales = first[plausible], scales[plausible]
    if len(first) == 0:
        return (0, 0, matches)
    residuals = np.abs((source[None, :] - source[first, None]) * scales[:, None]
                       + target[first, None] - target[None, :])
    relative_error = residuals / np.sqrt(np.abs(scales[:, None]))
    inliers = relative_error <= 0.025
    support = np.where(inliers, 1 - 0.01 * relative_error / 0.025, 0).sum(axis=1)
    selected = inliers[np.argmax(support)]
    count = int(selected.sum())
    if count < 4:
        return (0, 0, matches)
    extent = min(np.ptp(source[selected].real) + np.ptp(source[selected].imag),
                 np.ptp(target[selected].real) + np.ptp(target[selected].imag))
    return (count, float(extent), matches)


def prepare_sift(xy, desc, max_points):
    if len(desc) > max_points:
        indices = np.linspace(0, len(desc) - 1, max_points, dtype=int)
        xy, desc = xy[indices], desc[indices]
    desc = desc.astype(np.float32)
    desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1))
    packed = np.zeros((max_points, 128), dtype=np.float32)
    packed[:len(desc)] = desc
    if len(xy):
        xy = (xy - xy.min(axis=0)) / max(float(np.ptp(xy, axis=0).max()), 1.0)
    return packed, (xy[:, 0] + 1j * xy[:, 1]).astype(np.complex64)


class SiftEvidence:
    """Compute the scratch match statistics from the supplied keypoints."""

    def __init__(self, image_ids, store):
        self.image_ids, self.store = image_ids, store
        self.max_points = MAX_POINTS
        self.cache = {}
        self.read = lru_cache(maxsize=1000)(self._read)

    def _read(self, row):
        return prepare_sift(*self.store.get(self.image_ids[row]), self.max_points)

    def compute_batch(self, pairs):
        left, right = zip(*pairs)
        source, source_points = zip(*(self.read(int(row)) for row in left))
        target, target_points = zip(*(self.read(int(row)) for row in right))
        source, target = np.stack(source), np.stack(target)
        similarity = source @ target.transpose(0, 2, 1)
        for pair, matrix, p, q in zip(pairs, similarity, source_points, target_points):
            if min(len(p), len(q)) < 4:
                self.cache[pair] = (0, 0, 0)
                continue
            matrix = matrix[:len(p), :len(q)]
            columns, rows = matrix.argmax(axis=1), matrix.argmax(axis=0)
            indices = np.arange(len(p))
            mutual = rows[columns] == indices
            nearest = matrix[indices, columns].copy()
            matrix[indices, columns] = -1
            first = np.maximum(1 - nearest, 0)
            second = 1 - matrix.max(axis=1)
            keep = mutual & (first < RATIO ** 2 * second)
            self.cache[pair] = geometric_evidence(p[keep], q[columns[keep]], 1 - first[keep] / second[keep])

    def score_pairs(self, pairs):
        keys = [(min(a, b), max(a, b)) for a, b in pairs]
        missing = list(dict.fromkeys(key for key in keys if key not in self.cache))
        batch_size = max(8, int(PAIR_BATCH * (MAX_POINTS / self.max_points) ** 2))
        for index in range(0, len(missing), batch_size):
            self.compute_batch(missing[index:index + batch_size])
        return np.array([self.cache[key] for key in keys], dtype=np.float32)

    def __call__(self, query, gallery, query_view, gallery_view, fused, candidates, starts, counts):
        _, candidate_flank, novelty_flank = flank_evidence(
            flank_codes(query_view), flank_codes(gallery_view), fused, candidates, starts,
        )
        # Match one photo for each candidate, then at most four alternate photos.
        query_side, gallery_side = flank_codes(query_view), flank_codes(gallery_view)
        pairs, locations = [], []
        for entry, (query_image, identities) in enumerate(zip(query, candidates)):
            extras = []
            for rank, identity in enumerate(identities):
                begin, count = starts[identity], counts[identity]
                photos = slice(begin, begin + count)
                same = (query_side[entry] != 0) & (query_side[entry] == gallery_side[photos])
                priority = fused[entry, photos] + 0.04 * same
                best = np.argmax(priority)
                pairs.append((query_image, gallery[begin + best]))
                locations.append((entry, rank, 0))
                if count > 1:
                    priority[best] = -np.inf
                    second = np.argmax(priority)
                    extras.append((priority[second], rank, gallery[begin + second]))
            for _, rank, image in sorted(extras, reverse=True)[:4]:
                pairs.append((query_image, image))
                locations.append((entry, rank, 1))
        matches = np.zeros((*candidates.shape, 2, 3), dtype=np.float32)
        matches[tuple(np.asarray(locations).T)] = self.score_pairs(pairs)
        inliers = matches[:, :, :, 0]
        best = inliers.argmax(axis=2)
        strongest = np.take_along_axis(matches, best[:, :, None, None], axis=2)[:, :, 0, :]
        verified = (inliers >= 4).sum(axis=2)
        candidate_sift = np.concatenate([strongest, verified[:, :, None]], axis=2)
        best_per_candidate = inliers.max(axis=2)
        ordered = np.sort(best_per_candidate, axis=1)
        novelty_sift = np.column_stack([
            best_per_candidate[:, 0], ordered[:, -1], ordered[:, -1] - ordered[:, -2],
            (best_per_candidate >= 4).sum(axis=1), strongest[:, :, 1].max(axis=1),
            strongest[:, :, 2].max(axis=1),
        ])
        return {
            "flank_candidates": candidate_flank, "flank_novelty": novelty_flank,
            "sift_candidates": candidate_sift, "sift_novelty": novelty_sift,
        }


def fit_gallery_matrices(x_gallery, starts, counts):
    group = np.repeat(np.arange(len(counts)), counts)
    plda = PLDA(pca_dim=128, shrink=0.12).fit(x_gallery, group)
    z_gallery = plda.transform(x_gallery)
    mean = np.add.reduceat(z_gallery, starts, axis=0) / counts[:, None]
    p_gallery = plda.pca.transform(x_gallery)
    ridge_fit = p_gallery.T @ p_gallery + 0.65 * np.eye(p_gallery.shape[1], dtype=np.float32)
    class_sum = np.add.reduceat(p_gallery, starts, axis=0).T / np.sqrt(counts)
    coefficients = solve(ridge_fit, class_sum.astype(np.float32), assume_a="pos")
    return plda, mean, coefficients


def gallery_matrices(x_gallery, x_query, starts, counts, fitted=None):
    plda, mean, coefficients = fitted if fitted is not None else fit_gallery_matrices(x_gallery, starts, counts)
    likelihood = plda.llr(plda.transform(x_query), mean, counts).astype(np.float32)
    return likelihood, plda.pca.transform(x_query) @ coefficients


def gallery_candidate_features(likelihood, ridge, candidates):
    likelihood_order = take(likelihood, top_columns(likelihood, 3))
    ridge_order = take(ridge, top_columns(ridge, 3))
    candidate_llr = take(likelihood, candidates)
    candidate_ridge = take(ridge, candidates)
    return {
        "gallery_candidates": columns(candidate_llr, candidate_llr - likelihood_order[:, :1],
                                      candidate_ridge, candidate_ridge - ridge_order[:, :1]),
        "gallery_novelty": columns(likelihood_order[:, 0], likelihood_order[:, 0] - likelihood_order[:, 1],
                                   candidate_llr[:, 0], ridge_order[:, 0], ridge_order[:, 0] - ridge_order[:, 1],
                                   candidate_ridge[:, 0]),
    }


def fit_gallery_classifier(x_gallery, gallery_labels):
    classes, labels, counts = np.unique(gallery_labels, return_inverse=True, return_counts=True)
    pca = PCA(n_components=min(128, len(x_gallery) - 1), svd_solver="randomized", random_state=31)
    pca.fit(x_gallery)
    p_gallery = normalize(pca.transform(x_gallery)) * 6
    classifier = MLPClassifier(hidden_layer_sizes=(160,), alpha=0.005, batch_size=128,
                               learning_rate_init=0.003, max_iter=75, random_state=33)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        classifier.fit(p_gallery, labels, sample_weight=counts[labels] ** -0.35 * np.mean(counts) ** 0.35)
    return classes, pca, classifier


def classifier_scores(x_gallery, x_query, gallery_labels, fitted=None):
    classes, pca, classifier = fitted if fitted is not None else fit_gallery_classifier(x_gallery, gallery_labels)
    p_query = normalize(pca.transform(x_query)) * 6
    scores = np.log(np.maximum(classifier.predict_proba(p_query), 1e-9))
    return classes, scores


def classifier_candidate_features(classes, scores, names):
    top = take(scores, top_columns(scores, 3))
    selected = take(scores, np.searchsorted(classes, names))
    return {
        "mlp_candidates": columns(selected, selected - top[:, :1]),
        "mlp_novelty": columns(top[:, 0], top[:, 0] - top[:, 1], selected[:, 0]),
    }


def peer_evidence(features, query, names, gallery_labels, candidate_evidence, local_evidence, sift):
    descriptors = features[query]
    similarity = descriptors @ descriptors.T
    np.fill_diagonal(similarity, -1)
    peers = top_columns(similarity, min(4, len(query) - 1))
    nearest = take(similarity, peers)
    use_local = nearest >= 0.62
    peer_matches = np.zeros_like(nearest)
    if use_local.any():
        rows, ranks = np.nonzero(use_local)
        pairs = zip(query[rows], query[peers[rows, ranks]])
        peer_matches[use_local] = sift.score_pairs(pairs)[:, 0]
    strengths = expit((nearest - 0.73) / 0.055)
    strengths = np.maximum(strengths, np.minimum(peer_matches / 15, 0.98))

    identities = np.unique(gallery_labels)
    ids = np.searchsorted(identities, names)
    row = np.arange(len(query))[:, None]
    peer_local = np.zeros((len(query), len(identities)), dtype=np.float32)
    peer_local[row, ids] = np.log1p(local_evidence[:, :, 0])
    votes = peer_local[peers[:, :, None], ids[:, None, :]]
    geometry_votes = (strengths[:, :, None] * votes).max(axis=1)
    strongest_local = np.log1p(local_evidence[:, :, 0].max(axis=1))
    best_peer_local = (strengths * strongest_local[peers]).max(axis=1)
    peer_gallery_score = (strengths * candidate_evidence[peers, 0, 0]).max(axis=1)
    return {
        "peer_candidates": columns(geometry_votes, geometry_votes - np.log1p(local_evidence[:, :, 0])),
        "peer_novelty": columns(peer_matches.max(axis=1), best_peer_local, peer_gallery_score,
                                geometry_votes[:, 0], geometry_votes.max(axis=1)),
    }


def quartet_summary(pairs):
    inliers = pairs[:, :, 0]
    ordered = np.sort(inliers, axis=1)
    return columns(inliers[:, 0], inliers[:, 1], ordered[:, -1], ordered[:, -1] - ordered[:, -2],
                   (inliers >= 4).sum(axis=1), pairs[:, :, 1].max(axis=1))


class FilteredNoveltyEvidence:
    def __init__(self, core, filtered):
        self.core = core
        self.filtered = filtered

    def score_pairs(self, pairs):
        return self.core.score_pairs(pairs)

    def __call__(self, query, gallery, query_view, gallery_view, fused, candidates, starts, counts):
        evidence = self.core(query, gallery, query_view, gallery_view, fused, candidates, starts, counts)
        query_side, gallery_side = flank_codes(query_view), flank_codes(gallery_view)
        pairs = []
        for row, q in enumerate(query):
            for candidate in candidates[row, :4]:
                start, count = starts[candidate], counts[candidate]
                photos = slice(start, start + count)
                same = (query_side[row] != 0) & (query_side[row] == gallery_side[photos])
                photo = np.argmax(fused[row, photos] + 0.04 * same)
                pairs.append((q, gallery[start + photo]))
        raw = self.core.score_pairs(pairs).reshape(len(query), 4, 3)
        filtered = self.filtered.score_pairs(pairs).reshape(len(query), 4, 3)
        evidence["raw_control_novelty"] = quartet_summary(raw)
        evidence["filtered_novelty"] = quartet_summary(filtered)
        return evidence


def diversify(fused, likelihood, ridge, classifier, query_features):
    width = min(RESCUE_WIDTH, fused.shape[1])
    global_order = top_columns(fused, width)
    if width <= BASE_WIDTH:
        return global_order
    base_order = top_columns(fused, BASE_WIDTH)
    query_similarity = query_features @ query_features.T
    np.fill_diagonal(query_similarity, -1)
    best_peer = query_similarity.argmax(axis=1)
    close_peer = query_similarity[np.arange(len(best_peer)), best_peer] > 0.63
    sources = [top_columns(score, 9) for score in (likelihood, classifier, ridge, fused[best_peer])]
    output = np.empty_like(global_order)
    for row, baseline in enumerate(global_order):
        chosen = dict.fromkeys(base_order[row])
        for index, source in enumerate(sources):
            if index == 3 and not close_peer[row]:
                continue
            target = min(width, len(chosen) + 2)
            for candidate in source[row]:
                if len(chosen) == target:
                    break
                chosen[candidate] = None
        for candidate in baseline:
            if len(chosen) == width:
                break
            chosen[candidate] = None
        output[row] = list(chosen)
    return output


class RescueSelection:
    def __init__(self, images, features, fitted):
        self.fitted = fitted
        self.identity = images.identity.to_numpy()
        self.features = features

    def __call__(self, query, gallery, identities, starts, counts, fused):
        x_gallery, x_query = self.features[gallery], self.features[query]
        self.likelihood, self.ridge = gallery_matrices(x_gallery, x_query, starts, counts, self.fitted.get("plda"))
        self.classes, self.logits = classifier_scores(x_gallery, x_query, self.identity[gallery], self.fitted.get("classifier"))
        if not np.array_equal(self.classes, identities):
            raise ValueError("Gallery model identity columns do not match retrieval.")
        return diversify(fused, self.likelihood, self.ridge, self.logits, x_query)


def rescue_features(images, features, gallery, query, evidence, fitted=None):
    fitted = fitted or {}
    identity = images.identity.to_numpy()
    if fitted and not np.array_equal(fitted["rows"], gallery[np.argsort(identity[gallery], kind="stable")]):
        raise ValueError("The saved novelty catalogue does not match the inference gallery.")
    selection = RescueSelection(images, features, fitted)

    def include_scores(query, gallery, q_view, g_view, fused, candidates, starts, counts):
        base = evidence(query, gallery, q_view, g_view, fused, candidates, starts, counts)
        base.update(gallery_candidate_features(selection.likelihood, selection.ridge, candidates))
        return base

    feed = retrieval(images, features, gallery, query, evidence=include_scores, shortlist=selection, metric=fitted.get("metric"))
    feed.update(classifier_candidate_features(selection.classes, selection.logits, feed["labels"]))
    feed.update(peer_evidence(features, query, feed["labels"], identity[gallery], feed["candidates"],
                              feed["sift_candidates"], evidence))

    return np.column_stack([feed["novelty"], *(feed[f"{group}_novelty"] for group in CORE),
                            feed["filtered_novelty"]])


class FloatSiftStore:
    def __init__(self, directory, train_ids):
        self.directory = Path(directory)
        self.train_ids = set(train_ids)
        self.train = SiftStore("train", self.directory)
        self.test = None
        self.get = lru_cache(maxsize=600)(self._get)

    def _get(self, image_id):
        if image_id in self.train_ids:
            store = self.train
        else:
            if self.test is None:
                self.test = SiftStore("test", self.directory)
            store = self.test
        xy, desc = store.get(image_id)
        return xy.astype(np.float32), desc.astype(np.float32)


class NoveltyFeatures:
    """Build the same 52 placement inputs as the scratch transfer benchmark."""

    def __init__(self, train, test, raw, unit, sift_dir, filter_rows, *, keypoint_model=None):
        images = pd.concat([train, test], ignore_index=True)
        images["viewpoint"] = images["viewpoint"].fillna("missing")
        self.images = images
        self.species = images.species.to_numpy()
        self.features = normalize(raw)
        keypoints = FloatSiftStore(sift_dir, train.id)
        ids = train.identity.to_numpy()
        if keypoint_model is None:
            groups = near_duplicate_groups(ids, unit[:len(train)], 0.85)
            keypoint_model = train_filter(filter_rows, unit[:len(train)], ids, train.species.to_numpy(),
                                          groups, train.id.to_numpy(), keypoints)
        self.keypoint_model = keypoint_model
        self.catalogue = {}
        image_ids = images.id.to_numpy()
        self.evidence = FilteredNoveltyEvidence(SiftEvidence(image_ids, keypoints),
                                                SiftEvidence(image_ids, FilteredCache(keypoint_model, keypoints)))

    def fit_catalogue(self, gallery):
        identity = self.images.identity.to_numpy()
        fitted = {}
        for sp in np.unique(self.species[gallery]):
            g = gallery[self.species[gallery] == sp]
            g = g[np.argsort(identity[g], kind="stable")]
            _, starts, counts = np.unique(identity[g], return_index=True, return_counts=True)
            group = np.repeat(np.arange(len(counts)), counts)
            x = self.features[g]
            fitted[sp] = dict(rows=g, metric=fit_metric_projection(x, group, counts),
                              plda=fit_gallery_matrices(x, starts, counts),
                              classifier=fit_gallery_classifier(x, identity[g]))
        return fitted

    def __call__(self, q, g):
        result = np.empty((len(q), 52), dtype=np.float32)
        for sp in np.unique(self.species[q]):
            rows = np.flatnonzero(self.species[q] == sp)
            gallery = g[self.species[g] == sp]
            fitted = self.catalogue[sp] if self.catalogue else None
            result[rows] = rescue_features(self.images, self.features, gallery, q[rows], self.evidence, fitted)
        return result
