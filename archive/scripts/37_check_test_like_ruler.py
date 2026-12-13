"""Is our validation as hard as the real test? Re-score v1.6 and v1.7 on test-like splits.

Run from the repository root:

    python3 scripts/37_check_test_like_ruler.py

Background (PROJECT.md §3): the validation split hides bursts of near-identical photos,
linked at cosine > 0.85. That 0.85 was chosen to make validation look like the test when
we assumed ~51% new animals. The probe later showed ~31%, and with fewer new animals
the known animals must be *harder* to give the test's profile. Looser bursts (0.72-0.75)
hide whole occasions, so known queries no longer have near-copies in the catalogue.

Part 1 compares best-match profiles (no labels needed). Part 2 scores v1.6 and v1.7
(src/reid/models/v1_7.py, unchanged) on the D-021 folds at 31/31, with grouping
0.72 or 0.75 for the report half, and the placement model trained on 0.85 splits
(as submitted) or on splits with the same grouping as the report.

Slow pieces run in parallel and each split's result is saved in cache/ruler_runs/.
"""

from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import multiprocessing as mp
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, SiftStore, cosine, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_5, v1_7  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

CACHE = ROOT / "cache" / "ruler_runs"
TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
REPORT_TAUS = [0.72, 0.75]
PUBLIC = {"v1.6": 0.80290, "v1.7": 0.82790}
SETTINGS = {
    "v1.6": dict(SIGNED_SQRT=False, MLP_WEIGHT=0.0, SIFT_GAMMA=0.0, SHORTLIST=8, N_PHOTOS=3,
                 TWINS=False, PLACEMENT="logistic"),
    "v1.7": dict(SIGNED_SQRT=v1_7.SIGNED_SQRT, MLP_WEIGHT=v1_7.MLP_WEIGHT, SIFT_GAMMA=v1_7.SIFT_GAMMA,
                 SHORTLIST=v1_7.SHORTLIST, N_PHOTOS=v1_7.N_PHOTOS, TWINS=v1_7.TWINS,
                 PLACEMENT=v1_7.PLACEMENT),
}

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z_raw = load_global_features(train.id)
Z = unit_length(Z_raw)
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
image_ids = train.id.to_numpy()
GROUPS = {tau: near_duplicate_groups(ids, Z, tau) for tau in (0.72, 0.75, 0.85)}

rng = np.random.default_rng(2026)
first_ids, second_ids = [], []
for sp in TEST_MIX:
    animal_ids = np.unique(ids[species == sp])
    rng.shuffle(animal_ids)
    mid = len(animal_ids) // 2
    first_ids.extend(animal_ids[:mid])
    second_ids.extend(animal_ids[mid:])
HALVES = {"A": np.flatnonzero(np.isin(ids, first_ids)), "B": np.flatnonzero(np.isin(ids, second_ids))}


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


def make(query_half, seed, tau):
    pool = HALVES[query_half]
    external = HALVES["B" if query_half == "A" else "A"]
    local = train.iloc[pool].reset_index(drop=True)
    split = make_split(local, GROUPS[tau][pool], seed, new_share=NEW_SHARE)
    return split.truth, pool[split.query], np.concatenate((external, pool[split.gallery]))


# ---------- Part 1: profiles ----------
def profile(Zq, sq, Zg, sg):
    S = cosine(Zq, Zg)
    S[sq[:, None] != sg[None, :]] = -1
    best = S.max(1)
    T = cosine(Zq, Zq)
    np.fill_diagonal(T, -1)
    T[sq[:, None] != sq[None, :]] = -1
    twin = T.max(1)
    return [np.median(best), np.quantile(best, 0.9), (best > 0.8).mean(), (best < 0.525).mean(),
            (twin > 0.85).mean(), (twin > best).mean()]


def part1():
    te_Z = unit_length(load_global_features(test.id))
    print("Part 1. Best catalogue match and query twins (31/31, D-021 report halves, seeds 100-104).\n")
    print("| Set | Median best | 90th pct | Share > 0.8 | Share < 0.525 | Has query twin > 0.85 | Nearest is a query |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    row = profile(te_Z, test.species.to_numpy(), Z, species)
    print("| **Real test** | " + " | ".join(f"{x:.3f}" for x in row) + " |")
    for tau in (0.85, 0.75, 0.72):
        rows = []
        for half in "AB":
            for seed in REPORT_SEEDS:
                _, q, g = make(half, seed, tau)
                rows.append(profile(Z[q], species[q], Z[g], species[g]))
        print(f"| Validation, bursts at {tau} | " + " | ".join(f"{x:.3f}" for x in np.mean(rows, 0)) + " |")
    print(flush=True)


# ---------- Part 2: ranking jobs ----------
class LightCache:
    """SIFT spots kept as uint8 (4x less memory than v1_5's cache), float32 on request."""

    def __init__(self, store):
        self.store, self._d = store, {}

    def get(self, image_id):
        if image_id not in self._d:
            xy, desc = self.store.get(image_id)
            self._d[image_id] = (xy.astype(np.float32), desc)
        xy, desc = self._d[image_id]
        return xy, desc.astype(np.float32)


_SIFT = None


def job(args):
    name, tau, half, seed = args
    path = CACHE / f"{name}_{tau}_{half}_{seed}.pkl"
    if path.exists():
        return args, pickle.loads(path.read_bytes())
    global _SIFT
    if _SIFT is None:
        _SIFT = LightCache(SiftStore("train"))
    for key, value in SETTINGS[name].items():
        setattr(v1_7, key, value)
    truth, q, g = make(half, seed, tau)
    X = v1_7.prepare_descriptors(Z_raw)
    ranker = v1_7.Ranker().fit(X[g], ids[g], species[g])
    names, scores, inliers = ranker.rank(X[q], species[q], image_ids[q], _SIFT, image_ids[g], _SIFT)
    features = v1_7.placement_features(names, scores, inliers, ids[g], species[q], viewpoints[q], X[q])
    out = dict(truth=truth, species=species[q], names=names, features=features)
    path.write_bytes(pickle.dumps(out))
    return args, out


def main():
    part1()
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in SETTINGS:
        for half in "AB":
            for tau in (0.85, *REPORT_TAUS):
                jobs += [(name, tau, half, s) for s in TUNE_SEEDS]
            for tau in REPORT_TAUS:
                jobs += [(name, tau, half, s) for s in REPORT_SEEDS]
    t0, runs = time.time(), {}
    with mp.get_context("fork").Pool(8) as pool:
        for i, (args, out) in enumerate(pool.imap_unordered(job, jobs), 1):
            runs[args] = out
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} splits ranked [{time.time() - t0:.0f}s]", flush=True)

    print("\nPart 2. D-021 folds, 31/31, report seeds 100-104. Weighted MAP@5.\n")
    print("| Model | Report bursts at | Placement trained on bursts at | A→B | B→A | Mean | Known | New | Public |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in SETTINGS:
        for key, value in SETTINGS[name].items():
            setattr(v1_7, key, value)
        for rtau in REPORT_TAUS:
            for ttau in (0.85, rtau):
                cells, known, new = [], [], []
                for tune_half, report_half in (("A", "B"), ("B", "A")):
                    tune = [runs[(name, ttau, tune_half, s)] for s in TUNE_SEEDS]
                    model = v1_7.fit_placement(
                        np.vstack([t["features"] for t in tune]),
                        np.concatenate([v1_4_new_rank.training_labels(t["names"], t["truth"]) for t in tune]))
                    scores = []
                    for s in REPORT_SEEDS:
                        r = runs[(name, rtau, report_half, s)]
                        guesses = v1_4_new_rank.make_predictions(
                            r["names"], v1_7.placement_probabilities(model, r["features"]))
                        points = map_at_5(guesses, r["truth"])
                        scores.append(weighted(points, r["species"]))
                        known.append(points[r["truth"] != NEW].mean())
                        new.append(points[r["truth"] == NEW].mean())
                    cells.append(np.array(scores))
                print(f"| {name} | {rtau} | {ttau} | {cells[0].mean():.3f} ± {cells[0].std(ddof=1):.3f} | "
                      f"{cells[1].mean():.3f} ± {cells[1].std(ddof=1):.3f} | "
                      f"{(cells[0].mean() + cells[1].mean()) / 2:.3f} | {np.mean(known):.3f} | "
                      f"{np.mean(new):.3f} | {PUBLIC[name]:.3f} |", flush=True)


if __name__ == "__main__":
    main()
