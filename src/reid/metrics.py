"""MAP@5 scorer and submission checker (decision log D-005 in archive/notes/project_log.md).

MAP@5 in plain words: for each photo we give up to 5 guesses, best first. If the
right answer is guess number k we get 1/k points (1, 1/2, 1/3, 1/4, 1/5), and 0
if it's not there. The score is the average over all photos
(problem-statements.pdf p. 10).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import NEW


def ap_at_5(guesses: list[str], truth: str) -> float:
    """Points for one photo: 1/k if the truth is guess k (k <= 5), else 0."""
    for k, g in enumerate(guesses[:5], start=1):
        if g == truth:
            return 1.0 / k
    return 0.0


def map_at_5(all_guesses: list[list[str]], truths) -> np.ndarray:
    """Per-photo points; take .mean() for the MAP@5 score."""
    return np.array([ap_at_5(g, t) for g, t in zip(all_guesses, truths)])


def to_submission(ids, all_guesses: list[list[str]]) -> pd.DataFrame:
    return pd.DataFrame({"id": list(ids), "predictions": [" ".join(g) for g in all_guesses]})


def read_submission(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def check_submission(sub: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame):
    """Check a submission before uploading. Returns (errors, warnings).

    Errors = Kaggle would reject it, or a rule from the PDF is broken
             (wrong ids, >5 labels, repeated labels, unknown labels,
              identity of the wrong species).
    Warnings = allowed but costs points (fewer than 5 labels, no new_individual).
    """
    errors: list[str] = []
    warnings: list[str] = []
    if list(sub.columns) != ["id", "predictions"]:
        errors.append(f"columns must be ['id', 'predictions'], got {list(sub.columns)}")
        return errors, warnings
    if len(sub) != len(test):
        errors.append(f"expected {len(test):,} rows, got {len(sub):,}")
    dup = sub.id[sub.id.duplicated()]
    if len(dup):
        errors.append(f"{len(dup)} duplicate ids, e.g. {dup.iloc[:3].tolist()}")
    missing = set(test.id) - set(sub.id)
    unknown = set(sub.id) - set(test.id)
    if missing:
        errors.append(f"{len(missing)} test ids missing, e.g. {sorted(missing)[:3]}")
    if unknown:
        errors.append(f"{len(unknown)} ids not in test.csv, e.g. {sorted(unknown)[:3]}")

    id_species = dict(zip(train.identity, train.species))
    test_species = dict(zip(test.id, test.species))
    counts = {"empty": [], "too_many": [], "repeated": [], "unknown_label": [],
              "wrong_species": [], "fewer_than_5": [], "no_new": []}
    for img, pred in zip(sub.id, sub.predictions):
        labels = pred.split()
        if not labels:
            counts["empty"].append(img)
            continue
        if len(labels) > 5:
            counts["too_many"].append(img)
        if len(set(labels)) != len(labels):
            counts["repeated"].append(img)
        for lab in labels:
            if lab != NEW and lab not in id_species:
                counts["unknown_label"].append(img)
                break
            if lab != NEW and img in test_species and id_species[lab] != test_species[img]:
                counts["wrong_species"].append(img)
                break
        if len(labels) < 5:
            counts["fewer_than_5"].append(img)
        if NEW not in labels:
            counts["no_new"].append(img)
    text = {"empty": "rows with no labels", "too_many": "rows with more than 5 labels",
            "repeated": "rows with a repeated label",
            "unknown_label": "rows with a label that is not a train identity or new_individual",
            "wrong_species": "rows guessing an identity of the other species",
            "fewer_than_5": "rows with fewer than 5 labels (allowed, but wastes chances)",
            "no_new": "rows without new_individual (allowed, but risky)"}
    for key, rows in counts.items():
        if rows:
            msg = f"{len(rows):,} {text[key]}, e.g. {rows[:3]}"
            (warnings if key in ("fewer_than_5", "no_new") else errors).append(msg)
    return errors, warnings
