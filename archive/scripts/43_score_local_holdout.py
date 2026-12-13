"""Score v2.1/v2.2/v2.3 on the frozen train holdout, fitting on the gallery only.

Query labels are used only after prediction for scoring.

    python3 scripts/43_score_local_holdout.py --version v2.2

Results go to local_holdout/results/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from reid.data import NEW, load_global_features, load_tables, unit_length
from reid.metrics import check_submission, map_at_5, to_submission
from reid.validation import make_split, near_duplicate_groups
from reid.models import v2

HOLD = ROOT / "local_holdout"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", choices=["v2.1", "v2.2", "v2.3"], nargs="+",
                    default=["v2.1", "v2.2", "v2.3"])
    ap.add_argument("--inliers", type=Path, default=ROOT / "cache/sift_inliers_r0.8_t8.npy")
    ap.add_argument("--output-dir", type=Path, default=HOLD / "results")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    train, _ = load_tables()
    Z = unit_length(load_global_features(train.id.to_numpy()))
    queries = pd.read_csv(HOLD / "holdout_queries.csv", dtype=str, keep_default_na=False)
    gallery = pd.read_csv(HOLD / "holdout_gallery.csv", dtype=str, keep_default_na=False)
    answers = pd.read_csv(HOLD / "holdout_answers.csv", dtype=str, keep_default_na=False)
    for table in (train, queries, gallery, answers):
        if not table.id.is_unique:
            raise ValueError("Duplicate photo ids")
    if set(answers.id) != set(queries.id):
        raise ValueError("Answers must exactly match the local queries")
    row_of = pd.Series(np.arange(len(train)), index=train.id.to_numpy())
    q = row_of.loc[queries.id].to_numpy()
    g = row_of.loc[gallery.id].to_numpy()
    if np.intersect1d(q, g).size:
        raise ValueError("Local queries and gallery overlap")
    if not np.array_equal(gallery.identity.to_numpy(), train.iloc[g].identity.to_numpy()):
        raise ValueError("Gallery labels differ from train.csv")

    # Inner training splits see gallery labels only, in global inlier indices.
    gallery_train = train.iloc[g].reset_index(drop=True)
    ids = np.full(len(train), None, dtype=object)
    ids[g] = gallery_train.identity.to_numpy()
    C = np.load(a.inliers, mmap_mode="r")
    if C.shape[0] < len(train) or C.shape[1] != C.shape[0]:
        raise ValueError(f"Unexpected inlier matrix shape: {C.shape}")
    P = v2.Photos(Z, ids, train.species.to_numpy(),
                  train.viewpoint.fillna("(missing)").to_numpy(), C)
    groups = near_duplicate_groups(ids[g], Z[g], v2.TRAIN_TAU)
    splits = []
    for seed in v2.TRAIN_SEEDS:
        s = make_split(gallery_train, groups, seed, new_share=v2.NEW_SHARE)
        iq, ig = g[s.query], g[s.gallery]
        if np.intersect1d(iq, q).size or np.intersect1d(ig, q).size:
            raise ValueError("Holdout query entered a fitting split")
        splits.append((iq, ig, s.truth))

    a.output_dir.mkdir(parents=True, exist_ok=True)
    hashes = {name: hashlib.sha256((HOLD / name).read_bytes()).hexdigest()
              for name in ("holdout_queries.csv", "holdout_gallery.csv", "holdout_answers.csv")}
    for version in a.version:
        started = datetime.now(timezone.utc).isoformat()
        t0 = time.monotonic()
        v2.set_version(version)
        print(f"{version}: START gallery-only fitting; {len(g)} gallery, {len(q)} queries, "
              f"{len(splits)} inner splits; query labels excluded", flush=True)
        if version in ("v2.2", "v2.3"):
            ranker, model = v2.fit_v22(P, splits)
            print(f"{version}: fitted ranker + placement; predicting holdout", flush=True)
            guesses, _ = v2.predict_v22(P, q, g, ranker, model)
        else:
            feats, labels = [], []
            for seed, (iq, ig, truth) in zip(v2.TRAIN_SEEDS, splits):
                _, _, f, y = v2.run_split(P, iq, ig, truth)
                feats.append(f)
                labels.append(y)
                print(f"{version}: fitted features for seed {seed} [{time.monotonic()-t0:.0f}s]", flush=True)
            model = v2.fit_placement(np.vstack(feats), np.concatenate(labels))
            names, _, f, _ = v2.run_split(P, q, g)
            guesses, _ = v2.predict(model, names, f)

        sub = to_submission(queries.id, guesses)
        errors, _ = check_submission(sub, gallery_train, queries)
        if errors:
            raise ValueError(errors)
        # Consult the answer key only after prediction.
        truth = answers.set_index("id").loc[queries.id, "identity"].to_numpy()
        known = truth != NEW
        pts = map_at_5(guesses, truth)
        result = dict(version=version, protocol="gallery-only-holdout-v1", host=socket.gethostname(),
                      started_at=started, finished_at=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic()-t0,
                      n_gallery=len(g), n_test=len(q), n_known=int(known.sum()), n_new=int((~known).sum()),
                      tune_seeds=v2.TRAIN_SEEDS, tau=v2.TRAIN_TAU,
                      query_labels_used_for_training=False, input_sha256=hashes,
                      inliers=str(a.inliers), overall=float(pts.mean()),
                      known=float(pts[known].mean()), new=float(pts[~known].mean()),
                      species={sp: float(pts[queries.species.to_numpy() == sp].mean())
                               for sp in sorted(queries.species.unique())})
        sub.to_csv(a.output_dir / f"{version}_predictions.csv", index=False)
        pd.DataFrame(dict(id=queries.id, truth=truth, points=pts)).to_csv(
            a.output_dir / f"{version}_points.csv", index=False)
        out = a.output_dir / f"{version}.json"
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(out)
        print(f"{version}: DONE overall={result['overall']:.6f} known={result['known']:.6f} "
              f"new={result['new']:.6f} [{result['elapsed_seconds']:.0f}s]; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
