"""Pairwise second-pass scoring shared by v2.3 and v2.4."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

SHARED = (0, 1, 2, 3, 4, 5, 9, 13)


def context(features):
    maximum = features[:, :, [0, 1, 2, 4, 11]].max(axis=1)
    score_gap = features[:, 0, 0] - features[:, 1, 0]
    return np.column_stack([maximum, score_gap])


def pair_fields(left, right, evidence):
    shared = 0.5 * (left[..., SHARED] + right[..., SHARED])
    return np.concatenate([left - right, shared, evidence], axis=-1)


def fit_preference(ranker, features, answers):
    usable = answers.any(axis=1)
    features, answers = features[usable], answers[usable]
    winner = answers.argmax(axis=1)
    model_score = ranker.predict(features.reshape(-1, features.shape[-1])).reshape(features.shape[:2])
    model_score[np.arange(len(winner)), winner] = -np.inf
    rivals = np.argsort(-model_score, axis=1, kind="stable")[:, :8]
    row = np.arange(len(features))[:, None]
    right = features[row, rivals]
    left = np.broadcast_to(features[row, winner[:, None]], right.shape)
    extra = context(features)
    evidence = np.broadcast_to(extra[:, None, :], (*right.shape[:-1], extra.shape[-1]))
    win = pair_fields(left, right, evidence)
    lose = pair_fields(right, left, evidence)
    X = np.concatenate([win.reshape(-1, win.shape[-1]), lose.reshape(-1, lose.shape[-1])])
    target = np.repeat([True, False], win.shape[0] * win.shape[1])
    preference = HistGradientBoostingClassifier(max_iter=95, max_leaf_nodes=15, learning_rate=0.07,
                                               min_samples_leaf=40, l2_regularization=4,
                                               early_stopping=False, random_state=21)
    return preference.fit(X, target)


def revised_scores(ranker, preference, features):
    base = ranker.predict(features.reshape(-1, features.shape[-1])).reshape(features.shape[:2])
    source = context(features)
    anchors = np.argsort(-base, axis=1, kind="stable")[:, :6]
    blocks = []
    for start in range(0, len(base), 112):
        stop = min(start + 112, len(base))
        X = features[start:stop]
        Y = X[np.arange(len(X))[:, None], anchors[start:stop]]
        shape = (len(X), X.shape[1], Y.shape[1], X.shape[2])
        left = np.broadcast_to(X[:, :, None, :], shape)
        right = np.broadcast_to(Y[:, None, :, :], shape)
        signals = np.broadcast_to(source[start:stop, None, None, :], (*shape[:-1], source.shape[-1]))
        packed = pair_fields(left, right, signals)
        forward = preference.decision_function(packed.reshape(-1, packed.shape[-1])).reshape(shape[:-1])
        packed[..., :X.shape[-1]] *= -1
        reverse = preference.decision_function(packed.reshape(-1, packed.shape[-1])).reshape(shape[:-1])
        blocks.append(0.5 * (forward - reverse).mean(axis=2))
    preferences = np.concatenate(blocks)
    ratio = base.std(axis=1, keepdims=True) / np.maximum(preferences.std(axis=1, keepdims=True), 0.12)
    normalized = (preferences - preferences.mean(axis=1, keepdims=True)) * np.clip(ratio, 0.4, 2.5)
    return 0.62 * base + 0.38 * (normalized + base.mean(axis=1, keepdims=True))


def placement_inputs(ranker, preference, names, features):
    """Return the five preferred candidates and the scores used for v2.5 placement."""
    scores = revised_scores(ranker, preference, features)
    scores[names == None] = -1e9  # noqa: E711
    order = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    top = np.take_along_axis(scores, order, axis=1)
    return np.take_along_axis(names, order, axis=1), np.column_stack((top, top[:, :-1] - top[:, 1:]))


def ranked_animals(ranker, preference, names, features):
    scores = revised_scores(ranker, preference, features)
    scores[names == None] = -np.inf  # noqa: E711
    order = np.argsort(-scores, axis=1, kind="stable")[:, :4]
    return np.take_along_axis(names, order, axis=1)
