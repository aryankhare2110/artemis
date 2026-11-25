"""Score a submission CSV against the local train-derived holdout.

Run from the repository root:

    python3 scripts/42_score_local_holdout.py <submission.csv>

The submission must have one row per id in holdout_queries.csv, with 1-5
space-separated predictions (a train identity of that photo's species, or
"new_individual"). We compute MAP@5 overall and split by known vs new-animal
photos.

The empty sample (all "new_individual") scores ~0.31: it wins points only on
the new-animal photos.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW  # noqa: E402
from reid.metrics import ap_at_5  # noqa: E402

OUT = ROOT / "local_holdout"


def main():
    if len(sys.argv) != 2:
        print(f"usage: python3 {Path(__file__).name} <submission.csv>")
        sys.exit(1)
    sub = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
    answers = pd.read_csv(OUT / "holdout_answers.csv", dtype=str, keep_default_na=False)

    sub = sub.drop_duplicates(subset="id").set_index("id")
    missing = set(answers.id) - set(sub.index)
    if missing:
        print(f"warning: {len(missing)} answer ids missing from submission (scored as 0)")
    common = answers[answers.id.isin(sub.index)]

    def guesses(row_id):
        raw = sub.loc[row_id, "predictions"]
        if isinstance(raw, float) or raw == "":
            return []
        return [g for g in raw.split() if g][:5]

    points = np.array([ap_at_5(guesses(i), t) for i, t in zip(common.id, common.identity)])
    is_new = common.identity.to_numpy() == NEW

    print(f"photos scored: {len(common)}")
    print(f"MAP@5 overall: {points.mean():.4f}")
    print(f"  known animals: {points[~is_new].mean():.4f}  ({int((~is_new).sum())} photos)")
    print(f"  new animals:   {points[is_new].mean():.4f}  ({int(is_new.sum())} photos)")


if __name__ == "__main__":
    main()
