"""Score a model version locally on the thinned ruler (see docs/method.md, "How we validate").

Run from the repository root, after scripts/01_match_sift.py has written the inlier matrix
(or pass --inliers):

    python3 scripts/03_validate.py                    # final model v3, at most 3 queries per near-duplicate group
    python3 scripts/03_validate.py --version v2

Protocol: animals are split into fixed halves A and B. The models learn from splits of one half and
are scored on splits of the other (seeds 100-104), then the halves swap. Each split hides 31% of
animals per species to act as new animals; near-duplicate groups use cosine --tau.
Weighted MAP@5 uses the species mix of the test set.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import DATA_DIR, NEW, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import pipeline  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

REPORT_SEEDS = [100, 101, 102, 103, 104]


def load_photos(inliers: Path):
    train, test = load_tables()
    raw = np.vstack([load_global_features(train.id), load_global_features(test.id)])
    Z = unit_length(raw)
    ids = np.r_[train.identity.to_numpy(), np.full(len(test), None, dtype=object)]
    species = np.r_[train.species.to_numpy(), test.species.to_numpy()]
    views = np.r_[train.viewpoint.fillna("(missing)").to_numpy(), test.viewpoint.fillna("(missing)").to_numpy()]
    C = np.load(inliers, mmap_mode="r")
    assert C.shape == (len(Z), len(Z)), C.shape
    return train, test, raw, pipeline.Photos(Z, ids, species, views, C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inliers", default=str(ROOT / "cache" / "sift_inliers_r0.8_t8.npy"))
    ap.add_argument("--sift-dir", type=Path, default=DATA_DIR, help="Raw training SIFT directory for v2.4")
    ap.add_argument("--tau", type=float, default=0.72)
    ap.add_argument("--tune-seeds", type=int, default=10)
    ap.add_argument("--version", default="v3", choices=["v1.6", "v2", "v2.1", "v2.1a", "v2.1b", *pipeline.TWO_PASS_VERSIONS])
    ap.add_argument("--thin-report", type=int, default=3,
                    help="keep at most N query photos per near-duplicate group in report splits (3 matches the test)")
    ap.add_argument("--thin-tune", type=int, default=0, help="same for the splits the models learn from")
    ap.add_argument("--new-prior", type=float, default=None,
                    help="rescale P(new) so its mean per report split equals this; 'true' = the split's real share")
    ap.add_argument("--new-prior-true", action="store_true", help="use each report split's actual new share (upper bound)")
    ap.add_argument("--ranker-seeds", type=int, default=1, help="bag this many re-rankers (v2.1/v2.1a)")
    ap.add_argument("--dump", default="", help="write one row per report query (for failure analysis) to this .pkl")
    a = ap.parse_args()
    pipeline.set_version(a.version)
    pipeline.RANKER_SEEDS = list(range(a.ranker_seeds))
    print(f"validating {a.version}, inliers {a.inliers}, tau {a.tau}, {a.tune_seeds} tune seeds, "
          f"thin report {a.thin_report} / tune {a.thin_tune}", flush=True)
    t0 = time.time()
    train, test, raw, P = load_photos(Path(a.inliers))
    n_train = len(train)
    mix = test.species.value_counts(normalize=True).to_dict()
    ids, species = P.ids[:n_train], P.species[:n_train]
    groups = near_duplicate_groups(ids, P.Z[:n_train], a.tau)
    rng = np.random.default_rng(2026)
    first, second = [], []
    for sp in mix:
        animals = np.unique(ids[species == sp])
        rng.shuffle(animals)
        mid = len(animals) // 2
        first.extend(animals[:mid])
        second.extend(animals[mid:])
    halves = {"A": np.flatnonzero(np.isin(ids, first)), "B": np.flatnonzero(np.isin(ids, second))}

    def fold(half, seed):
        pool, other = halves[half], halves["B" if half == "A" else "A"]
        s = make_split(train.iloc[pool].reset_index(drop=True), groups[pool], seed, new_share=pipeline.NEW_SHARE)
        q, g, truth = pool[s.query], np.concatenate((other, pool[s.gallery])), s.truth
        m = a.thin_report if seed >= 100 else a.thin_tune
        if m:   # test-like query self-similarity: at most m query photos per near-duplicate group
            r = np.random.default_rng(seed + 7919)
            gq = groups[q]
            keep = np.zeros(len(q), bool)
            for gid in np.unique(gq):
                idx = np.flatnonzero(gq == gid)
                keep[r.choice(idx, min(m, len(idx)), replace=False)] = True
            q, truth = q[keep], truth[keep]
        return q, g, truth

    results, dump = {}, []
    for tune, report in (("A", "B"), ("B", "A")):
        novelty = None
        if pipeline.SCRATCH_NOVELTY:
            from reid.models.novelty_features import NoveltyFeatures

            novelty = NoveltyFeatures(train, test, raw, P.Z, a.sift_dir, halves[tune])
        if a.version in pipeline.TWO_PASS_VERSIONS:
            models25 = pipeline.fit_two_pass(P, [fold(tune, seed) for seed in range(a.tune_seeds)], novelty=novelty)
        elif a.version in ("v2.1", "v2.1a", "v2.1b"):
            ranker, model = pipeline.fit_one_pass(P, [fold(tune, seed) for seed in range(a.tune_seeds)])
        else:
            X, y = [], []
            for seed in range(a.tune_seeds):
                q, g, truth = fold(tune, seed)
                _, _, feats, labels = pipeline.run_split(P, q, g, truth)
                X.append(feats)
                y.append(labels)
            model = pipeline.fit_placement(np.vstack(X), np.concatenate(y))
        scores, known, new = [], [], []
        for seed in REPORT_SEEDS:
            q, g, truth = fold(report, seed)
            pipeline.NEW_PRIOR = float(np.mean(truth == NEW)) if a.new_prior_true else a.new_prior
            if a.version in pipeline.TWO_PASS_VERSIONS:
                guesses, probs = pipeline.predict_two_pass(P, q, g, models25, novelty=novelty)
            elif a.version in ("v2.1", "v2.1a", "v2.1b"):
                guesses, probs = pipeline.predict_one_pass(P, q, g, ranker, model)
            else:
                names, _, feats, _ = pipeline.run_split(P, q, g)
                guesses, probs = pipeline.predict(model, names, feats)
            pts = map_at_5(guesses, truth)
            if a.dump:
                side = lambda v: pipeline.SIDE.get(v, v)  # noqa: E731
                for k, row in enumerate(q):
                    t = truth[k]
                    gt = g[ids[g] == t] if t != NEW else np.array([], int)
                    named = [x for x in guesses[k] if x != NEW]
                    dump.append(dict(fold=f"{report}{seed}", row=int(row), sp=species[row], view=P.views[row], truth=t,
                                     guesses=guesses[k], pts=float(pts[k]), p_new=float(probs[k, 0]),
                                     new_pos=guesses[k].index(NEW) + 1, truth_in_top4=t in named,
                                     n_gal=len(gt), same_side=bool(any(side(P.views[x]) == side(P.views[row]) for x in gt)),
                                     true_cos=float((P.Z[gt] @ P.Z[row]).max()) if len(gt) else np.nan,
                                     true_spots=int(P.C[row, gt].max()) if len(gt) else -1,
                                     top1_spots=int(P.C[row, g[ids[g] == named[0]]].max()) if named else -1,
                                     qq_spots=int(np.max(P.C[row, q[q != row]])) if len(q) > 1 else 0))
            scores.append(sum(mix[sp] * pts[species[q] == sp].mean() for sp in mix))
            known.append(pts[truth != NEW].mean())
            new.append(pts[truth == NEW].mean())
        results[f"{tune}->{report}"] = np.array(scores)
        print(f"{tune}->{report}: weighted MAP@5 {np.mean(scores):.4f} ± {np.std(scores, ddof=1):.4f} | "
              f"known {np.mean(known):.3f} new {np.mean(new):.3f} [{time.time() - t0:.0f}s]", flush=True)
    print(f"mean of both folds: {np.mean([r.mean() for r in results.values()]):.4f}")
    if a.dump:
        import pandas as pd
        pd.DataFrame(dump).to_pickle(a.dump)
        print(f"wrote {len(dump)} rows to {a.dump}")


if __name__ == "__main__":
    main()
