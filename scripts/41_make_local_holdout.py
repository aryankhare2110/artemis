"""Build a labeled validation holdout from train.csv.

Every photo is a training photo (tr_*). We hide part of the animals (so every
query has a known answer) and keep the rest as the catalogue. The split uses
the same new-animal share (~31%) and species mix as the unlabeled test.csv the
course provided. MAP@5 is computed with scripts/42_score_local_holdout.py.

Run from the repository root:

    python3 scripts/41_make_local_holdout.py

Outputs (local_holdout/): holdout_queries.csv, holdout_answers.csv,
holdout_gallery.csv, sample_holdout_submission.csv, holdout_manifest.json
"""

from __future__ import annotations

import json
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, load_global_features, load_tables, unit_length  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

OUT = ROOT / "local_holdout"
SEED = 100            # holdout seed (kept out of the tune range 0-4)
TAU = 0.72            # burst threshold that hides whole occasions (D-030)
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}


def subsample_to_mix(q_species, q_is_new, target_mix, rng):
    """Keep a subset of query rows whose species mix matches `target_mix`.

    The under-represented species is kept whole; the over-represented one is
    downsampled within (new, known) strata so the new-animal share is preserved.
    Returns the boolean keep mask.
    """
    counts = {sp: int((q_species == sp).sum()) for sp in target_mix}
    keep_full = min(target_mix, key=lambda sp: counts[sp] / target_mix[sp])
    keep = np.zeros(len(q_species), bool)
    n_keep_full = int((q_species == keep_full).sum())
    keep[q_species == keep_full] = True
    for sp in target_mix:
        if sp == keep_full:
            continue
        target = int(round(n_keep_full * target_mix[sp] / target_mix[keep_full]))
        idx = np.flatnonzero(q_species == sp)
        if target >= len(idx):
            keep[idx] = True
            continue
        for new_flag in (True, False):
            stratum = idx[q_is_new[idx] == new_flag]
            n_k = int(round(len(stratum) * target / len(idx)))
            if n_k > 0:
                keep[rng.choice(stratum, size=n_k, replace=False)] = True
    return keep


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, test = load_tables()
    test_mix = test.species.value_counts(normalize=True).to_dict()

    Z = unit_length(load_global_features(train.id))
    ids = train.identity.to_numpy()
    species = train.species.to_numpy()
    groups = near_duplicate_groups(ids, Z, tau=TAU)

    split = make_split(train, groups, SEED, new_share=NEW_SHARE)
    q, gallery, truth = split.query, split.gallery, split.truth

    rng = np.random.default_rng(SEED + 1)
    keep = subsample_to_mix(species[q], truth == NEW, test_mix, rng)
    q, truth = q[keep], truth[keep]

    test_df = train.iloc[q][["id", "species", "viewpoint"]].reset_index(drop=True)
    answers_df = pd.DataFrame({"id": train.iloc[q]["id"].to_numpy(), "identity": truth})
    gallery_df = train.iloc[gallery][["id", "species", "identity"]].reset_index(drop=True)
    sample_df = pd.DataFrame({"id": test_df["id"], "predictions": NEW})

    test_df.to_csv(OUT / "holdout_queries.csv", index=False)
    answers_df.to_csv(OUT / "holdout_answers.csv", index=False)
    gallery_df.to_csv(OUT / "holdout_gallery.csv", index=False)
    sample_df.to_csv(OUT / "sample_holdout_submission.csv", index=False)

    q_species = species[q]
    q_new = truth == NEW
    mix = pd.Series(q_species).value_counts(normalize=True).to_dict()
    manifest = {
        "seed": SEED,
        "tau": TAU,
        "new_share_target": NEW_SHARE,
        "n_test": int(len(q)),
        "n_gallery": int(len(gallery)),
        "n_new": int(q_new.sum()),
        "new_share": float(q_new.mean()),
        "species_mix": {sp: float(mix.get(sp, 0.0)) for sp in ("leopard", "hyena")},
        "n_test_leopard": int((q_species == "leopard").sum()),
        "n_test_hyena": int((q_species == "hyena").sum()),
        "real_test_mix": {sp: float(v) for sp, v in test_mix.items()},
        "scoring": "MAP@5 via scripts/42_score_local_holdout.py",
        "note": "Held-out training photos (tr_). Answers come from train.csv identities.",
    }
    with open(OUT / "holdout_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Local holdout: {len(q)} query photos ({int(q_new.sum())} new, {q_new.mean():.1%}), "
          f"mix leopard {mix.get('leopard', 0):.1%} / hyena {mix.get('hyena', 0):.1%}, "
          f"gallery {len(gallery)}")
    print(f"Wrote {OUT}/")


if __name__ == "__main__":
    main()
