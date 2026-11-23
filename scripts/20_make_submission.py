"""Write and check Kaggle submission files. Nothing is uploaded.

Run from the repository root:

    python3 scripts/20_make_submission.py probe      # submission #1: new_individual everywhere
    python3 scripts/20_make_submission.py v1         # submission #2: v1 baseline
    python3 scripts/20_make_submission.py v1.4       # submission #3: learned new_individual rank
    python3 scripts/20_make_submission.py v1.5       # submission #4: v1.4 plus lined-up spot counts
    python3 scripts/20_make_submission.py check submissions/<file>.csv

File names follow the git-tag convention (D-010): sub-NN-vX-YYYY-MM-DD.csv.
The date is the planned upload date; if you upload on another day, rename the
file and use that date in the tag (see PROJECT.md, "Submissions").
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import DATA_DIR, SiftStore, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import check_submission, read_submission, to_submission  # noqa: E402
from reid.models import v1_4_new_rank, v1_5, v1_knn  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

SUBMISSIONS = ROOT / "submissions"
PROBE_FILE = SUBMISSIONS / "sub-01-v0-2026-11-22.csv"
V1_FILE = SUBMISSIONS / "sub-02-v1-2026-11-22.csv"
V1_4_FILE = SUBMISSIONS / "sub-03-v1.4-2026-11-22.csv"
V1_5_FILE = SUBMISSIONS / "sub-04-v1.5-2026-11-23.csv"
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
TRAIN_SEEDS = [0, 1, 2, 3, 4]


def check(path: Path) -> bool:
    train, test = load_tables()
    errors, warnings = check_submission(read_submission(path), train, test)
    print(f"Checking {path.relative_to(ROOT)}")
    for e in errors:
        print("  ERROR:  ", e)
    for w in warnings:
        print("  warning:", w)
    print("  RESULT:", "OK to upload" if not errors else "DO NOT UPLOAD")
    return not errors


def make_probe() -> Path:
    SUBMISSIONS.mkdir(exist_ok=True)
    shutil.copyfile(DATA_DIR / "sample_submission.csv", PROBE_FILE)
    return PROBE_FILE


def make_v1() -> Path:
    SUBMISSIONS.mkdir(exist_ok=True)
    train, test = load_tables()
    Ztr = unit_length(load_global_features(train.id))
    Zte = unit_length(load_global_features(test.id))
    guesses = v1_knn.predict(Zte, test.species.to_numpy(), Ztr, train.identity.to_numpy(),
                             train.species.to_numpy())
    to_submission(test.id, guesses).to_csv(V1_FILE, index=False)
    new_first = sum(g[0] == "new_individual" for g in guesses) / len(guesses)
    print(f"v1 (threshold {v1_knn.THRESHOLD}): new_individual ranked first for "
          f"{new_first:.1%} of test photos")
    return V1_FILE


def make_v1_4() -> Path:
    SUBMISSIONS.mkdir(exist_ok=True)
    train, test = load_tables()
    Ztr = unit_length(load_global_features(train.id))
    ids = train.identity.to_numpy()
    species = train.species.to_numpy()
    viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
    groups = near_duplicate_groups(ids, Ztr)

    training_features = []
    training_labels = []
    for seed in TRAIN_SEEDS:
        split = make_split(train, groups, seed, new_share=NEW_SHARE)
        names, scores = v1_knn.top_identities(
            Ztr[split.query], species[split.query], Ztr[split.gallery],
            ids[split.gallery], species[split.gallery],
        )
        counts = v1_4_new_rank.candidate_counts(names, ids[split.gallery])
        training_features.append(v1_4_new_rank.build_features(
            scores, counts, species[split.query], viewpoints[split.query]
        ))
        training_labels.append(v1_4_new_rank.training_labels(names, split.truth))

    model = v1_4_new_rank.fit(
        np.vstack(training_features), np.concatenate(training_labels)
    )

    Zte = unit_length(load_global_features(test.id))
    test_species = test.species.to_numpy()
    names, scores = v1_knn.top_identities(
        Zte, test_species, Ztr, ids, species
    )
    counts = v1_4_new_rank.candidate_counts(names, ids)
    test_viewpoints = test.viewpoint.fillna("(missing)").to_numpy()
    features = v1_4_new_rank.build_features(
        scores, counts, test_species, test_viewpoints
    )
    probabilities = v1_4_new_rank.class_probabilities(model, features)
    guesses = v1_4_new_rank.make_predictions(names, probabilities)
    to_submission(test.id, guesses).to_csv(V1_4_FILE, index=False)
    rank_share = np.bincount(
        v1_4_new_rank.choose_new_positions(probabilities) - 1, minlength=5
    ) / len(test)
    print("v1.4: new_individual rank shares: "
          + ", ".join(f"{i + 1}={share:.1%}" for i, share in enumerate(rank_share)))
    return V1_4_FILE


def make_v1_5() -> Path:
    """Same training splits as v1.4. Spot counts are an extra input. See D-024."""
    SUBMISSIONS.mkdir(exist_ok=True)
    train, test = load_tables()
    Ztr = unit_length(load_global_features(train.id))
    ids = train.identity.to_numpy()
    image_ids = train.id.to_numpy()
    species = train.species.to_numpy()
    viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
    groups = near_duplicate_groups(ids, Ztr)
    train_spots = SiftStore("train")

    training_features = []
    training_labels = []
    for seed in TRAIN_SEEDS:
        split = make_split(train, groups, seed, new_share=NEW_SHARE)
        names, features = v1_5.features_for(
            Ztr[split.query], species[split.query], viewpoints[split.query],
            image_ids[split.query],
            Ztr[split.gallery], ids[split.gallery], species[split.gallery],
            image_ids[split.gallery],
            train_spots, train_spots,
        )
        training_features.append(features)
        training_labels.append(v1_4_new_rank.training_labels(names, split.truth))
        print(f"v1.5: trained on seed {seed} ({len(split.query)} queries)", flush=True)

    model = v1_4_new_rank.fit(
        np.vstack(training_features), np.concatenate(training_labels)
    )

    Zte = unit_length(load_global_features(test.id))
    names, features = v1_5.features_for(
        Zte, test.species.to_numpy(), test.viewpoint.fillna("(missing)").to_numpy(),
        test.id.to_numpy(),
        Ztr, ids, species, image_ids,
        SiftStore("test"), train_spots,
    )
    probabilities = v1_4_new_rank.class_probabilities(model, features)
    guesses = v1_4_new_rank.make_predictions(names, probabilities)
    to_submission(test.id, guesses).to_csv(V1_5_FILE, index=False)
    rank_share = np.bincount(
        v1_4_new_rank.choose_new_positions(probabilities) - 1, minlength=5
    ) / len(test)
    print("v1.5: new_individual rank shares: "
          + ", ".join(f"{i + 1}={share:.1%}" for i, share in enumerate(rank_share)))
    return V1_5_FILE


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["probe", "v1", "v1.4", "v1.5", "check"])
    ap.add_argument("path", nargs="?")
    a = ap.parse_args()
    if a.what == "check":
        ok = check(Path(a.path).resolve())
    else:
        path = (
            make_probe() if a.what == "probe" else
            make_v1() if a.what == "v1" else
            make_v1_4() if a.what == "v1.4" else
            make_v1_5()
        )
        ok = check(path)
    sys.exit(0 if ok else 1)
