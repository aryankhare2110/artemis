"""Write and check Kaggle submission files. Nothing is uploaded.

Run from the repository root:

    python3 scripts/20_make_submission.py probe   # submission #1: new_individual everywhere
    python3 scripts/20_make_submission.py v1      # submission #2: v1 baseline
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import DATA_DIR, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import check_submission, read_submission, to_submission  # noqa: E402
from reid.models import v1_knn  # noqa: E402

SUBMISSIONS = ROOT / "submissions"
PROBE_FILE = SUBMISSIONS / "sub-01-v0-2026-11-22.csv"
V1_FILE = SUBMISSIONS / "sub-02-v1-2026-11-22.csv"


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["probe", "v1", "check"])
    ap.add_argument("path", nargs="?")
    a = ap.parse_args()
    if a.what == "check":
        ok = check(Path(a.path).resolve())
    else:
        ok = check(make_probe() if a.what == "probe" else make_v1())
    sys.exit(0 if ok else 1)
