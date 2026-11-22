"""Learn where to insert new_individual among the four v1 identity candidates."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data import NEW

NEW_CLASS = 0
RANK_CLASSES = (1, 2, 3, 4)
OTHER_CLASS = 5
N_CLASSES = 6
VIEWPOINTS = (
    "left", "right", "front", "back", "frontleft", "frontright",
    "backleft", "backright", "up", "down", "(missing)",
)


def candidate_counts(names, gallery_ids) -> np.ndarray:
    counts = dict(zip(*np.unique(gallery_ids, return_counts=True)))
    return np.array([
        [counts.get(identity, 0) for identity in row[:4]]
        for row in names
    ], dtype=np.float32)


def build_features(scores, candidate_counts, query_species, viewpoints) -> np.ndarray:
    """Summarize v1 similarities, candidate support, species and viewpoint."""
    similarities = np.asarray(scores[:, :5], dtype=np.float32)
    gaps = similarities[:, :-1] - similarities[:, 1:]
    counts = np.log1p(np.asarray(candidate_counts[:, :4], dtype=np.float32))
    hyena = (np.asarray(query_species) == "hyena").astype(np.float32)[:, None]
    viewpoint_features = np.column_stack([
        np.asarray(viewpoints) == viewpoint for viewpoint in VIEWPOINTS
    ]).astype(np.float32)
    return np.column_stack((similarities, gaps, counts, hyena, viewpoint_features))


def training_labels(names, truth) -> np.ndarray:
    """Classify each query as new, a top-four candidate rank, or other."""
    labels = np.full(len(truth), OTHER_CLASS, dtype=np.int64)
    for row, target in enumerate(truth):
        if target == NEW:
            labels[row] = NEW_CLASS
            continue
        matching = np.flatnonzero(names[row, :4] == target)
        if len(matching):
            labels[row] = int(matching[0]) + 1
    return labels


def fit(features, labels):
    """Standardise the features, then fit a multinomial logistic regression."""
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000),
    )
    # Apple's Accelerate matmul raises false "invalid value" warnings (see
    # reid.data.cosine); the outputs are checked to be finite below.
    with np.errstate(all="ignore"):
        return model.fit(features, labels)


def class_probabilities(model, features) -> np.ndarray:
    """Probability of each outcome: 0 = new, 1-4 = v1's candidate rank, 5 = other."""
    probabilities = np.zeros((len(features), N_CLASSES), dtype=np.float64)
    classifier = model[-1]
    with np.errstate(all="ignore"):
        probabilities[:, classifier.classes_.astype(int)] = model.predict_proba(features)
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("v1.4 produced non-finite probabilities")
    return probabilities


def choose_new_positions(probabilities) -> np.ndarray:
    """Choose insertion ranks by expected MAP@5 under the outcome probabilities."""
    expected = np.zeros((len(probabilities), 5), dtype=np.float64)
    for position in range(1, 6):
        expected[:, position - 1] = probabilities[:, NEW_CLASS] / position
        for candidate_rank in RANK_CLASSES:
            final_rank = candidate_rank + (candidate_rank >= position)
            expected[:, position - 1] += probabilities[:, candidate_rank] / final_rank
    return np.argmax(expected, axis=1) + 1


def make_predictions(names, probabilities) -> list[list[str]]:
    positions = choose_new_positions(probabilities)
    predictions = []
    for row_names, position in zip(names, positions):
        guesses = list(row_names[:4])
        guesses.insert(int(position) - 1, NEW)
        predictions.append(guesses)
    return predictions
