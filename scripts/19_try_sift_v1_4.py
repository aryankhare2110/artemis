"""Give v1.4 the lined-up spot count from a few catalogue photos.

Run from the repository root:

    python3 scripts/19_try_sift_v1_4.py

v1 still ranks the animals. For each of its top 4 animals we match the
query's spots against that animal's 3 closest catalogue photos and keep
the best count of spots that line up. v1.4's logistic regression gets
those counts, on top of the summary scores it already uses, and chooses
where to put new_individual.

Trained on one half of the animals and scored on the other half, then
swapped, same as scripts/13_validate_v1_4.py. The uploadable file is
written by scripts/20_make_submission.py v1.5.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import (  # noqa: E402
    SiftStore, cosine, load_global_features, load_tables, unit_length,
)
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_knn  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
N_PHOTOS = 3
RATIO = 0.75
TOL_PX = 12.0
RANSAC_ITERS = 40

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
image_ids = train.id.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
groups = near_duplicate_groups(ids, Z)
store = SiftStore("train")
CACHE = {}

rng = np.random.default_rng(PARTITION_SEED)
first_half_ids, second_half_ids = [], []
for sp in TEST_MIX:
    species_ids = np.unique(ids[species == sp])
    rng.shuffle(species_ids)
    midpoint = len(species_ids) // 2
    first_half_ids.extend(species_ids[:midpoint])
    second_half_ids.extend(species_ids[midpoint:])
first_half = np.flatnonzero(np.isin(ids, first_half_ids))
second_half = np.flatnonzero(np.isin(ids, second_half_ids))


def spots(image_id):
    packed = CACHE.get(image_id)
    if packed is None:
        xy, desc = store.get(image_id)
        packed = (xy.astype(np.float32), desc.astype(np.float32))
        CACHE[image_id] = packed
    return packed


def match_inliers(query_id, gallery_id):
    q_xy, q_desc = spots(query_id)
    g_xy, g_desc = spots(gallery_id)
    if len(q_desc) < 2 or len(g_desc) < 2:
        return 0
    with np.errstate(all="ignore"):
        aa = (q_desc * q_desc).sum(1)[:, None]
        bb = (g_desc * g_desc).sum(1)[None, :]
        d2 = np.maximum(aa + bb - 2 * (q_desc @ g_desc.T), 0)
    part = np.argpartition(d2, 1, axis=1)[:, :2]
    rows = np.arange(len(q_desc))[:, None]
    nearest = np.take_along_axis(d2, part, axis=1)
    order = np.argsort(nearest, axis=1)
    nn = part[rows, order][:, 0]
    d1 = nearest[rows, order][:, 0]
    d2nd = nearest[rows, order][:, 1]
    keep = (d2nd > 1e-6) & (d1 < (RATIO ** 2) * d2nd)
    src = q_xy[keep]
    dst = g_xy[nn[keep]]
    n = len(src)
    if n < 4:
        return 0
    rng = np.random.default_rng(0)
    best_in = 0
    for _ in range(RANSAC_ITERS):
        i, j = rng.choice(n, 2, replace=False)
        vs = src[j] - src[i]
        vd = dst[j] - dst[i]
        ns = float(np.hypot(vs[0], vs[1]))
        nd = float(np.hypot(vd[0], vd[1]))
        if ns < 1e-3 or nd < 1e-3:
            continue
        scale = nd / ns
        ang = np.arctan2(vd[1], vd[0]) - np.arctan2(vs[1], vs[0])
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        t = dst[i] - scale * (R @ src[i])
        pred = scale * (src @ R.T) + t
        inl = int(np.sum(np.hypot(pred[:, 0] - dst[:, 0], pred[:, 1] - dst[:, 1]) < TOL_PX))
        if inl > best_in:
            best_in = inl
    return best_in


def rank_and_photos(query_rows, gallery_rows):
    """v1's top 5, plus the 3 closest catalogue photos of each of the top 4."""
    n = len(query_rows)
    names = np.empty((n, 5), dtype=object)
    scores = np.full((n, 5), -np.inf, dtype=np.float32)
    photos = np.full((n, 4, N_PHOTOS), -1, dtype=np.int64)
    q_species = species[query_rows]
    g_species = species[gallery_rows]
    g_ids = ids[gallery_rows]
    for sp in np.unique(q_species):
        q = np.where(q_species == sp)[0]
        g = np.where(g_species == sp)[0]
        g = g[np.argsort(g_ids[g], kind="stable")]
        animals, starts = np.unique(g_ids[g], return_index=True)
        ends = np.r_[starts[1:], len(g)]
        S = cosine(Z[query_rows[q]], Z[gallery_rows[g]])
        best = np.maximum.reduceat(S, starts, axis=1)
        kk = min(5, best.shape[1])
        top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(best, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        names[q[:, None], np.arange(kk)] = animals[top]
        scores[np.ix_(q, np.arange(kk))] = np.take_along_axis(best, top, axis=1)
        train_rows = gallery_rows[g]
        for local, global_i in enumerate(q):
            for j in range(min(4, kk)):
                animal = int(top[local, j])
                a0, a1 = int(starts[animal]), int(ends[animal])
                seg = S[local, a0:a1]
                take = min(N_PHOTOS, a1 - a0)
                choice = np.argpartition(-seg, take - 1)[:take]
                photos[global_i, j, :take] = train_rows[a0 + choice]
    return names, scores, photos


def inlier_counts(query_rows, photos):
    counts = np.zeros((len(query_rows), 4), dtype=np.float32)
    q_ids = image_ids[query_rows]
    for i in range(len(query_rows)):
        for j in range(4):
            best = 0
            for photo in photos[i, j]:
                if photo < 0:
                    continue
                best = max(best, match_inliers(q_ids[i], image_ids[photo]))
            counts[i, j] = best
    return counts


def spot_features(base, inliers):
    logged = np.log1p(inliers)
    gap = (inliers[:, 0] - inliers[:, 1])[:, None]
    return np.column_stack((base, logged, gap)).astype(np.float32)


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


def make_run(query_pool, external_gallery, seed):
    t0 = time.time()
    local_train = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local_train, groups[query_pool], seed, new_share=NEW_SHARE)
    query_rows = query_pool[split.query]
    gallery_rows = np.concatenate((external_gallery, query_pool[split.gallery]))
    names, scores, photos = rank_and_photos(query_rows, gallery_rows)
    inliers = inlier_counts(query_rows, photos)
    counts = v1_4_new_rank.candidate_counts(names, ids[gallery_rows])
    base = v1_4_new_rank.build_features(
        scores, counts, species[query_rows], viewpoints[query_rows]
    )
    print(f"  seed {seed}: {len(query_rows)} queries in {time.time() - t0:.0f}s", flush=True)
    return {
        "truth": split.truth,
        "names": names,
        "scores": scores,
        "species": species[query_rows],
        "base": base,
        "spots": spot_features(base, inliers),
        "inliers": inliers,
    }


def fit_and_score(train_runs, test_runs, key):
    model = v1_4_new_rank.fit(
        np.vstack([run[key] for run in train_runs]),
        np.concatenate([
            v1_4_new_rank.training_labels(run["names"], run["truth"])
            for run in train_runs
        ]),
    )
    learned, known, new = [], [], []
    for run in test_runs:
        probabilities = v1_4_new_rank.class_probabilities(model, run[key])
        guesses = v1_4_new_rank.make_predictions(run["names"], probabilities)
        pts = map_at_5(guesses, run["truth"])
        learned.append(weighted(pts, run["species"]))
        is_new = run["truth"] == "new_individual"
        known.append(pts[~is_new].mean())
        new.append(pts[is_new].mean())
    return learned, known, new


def main():
    folds = [
        ("A tune / B report", first_half, second_half),
        ("B tune / A report", second_half, first_half),
    ]
    print("v1 ranks the animals. Spots are an extra clue for where new_individual goes.")
    print(f"{'fold':<22} {'v1':>14} {'v1.4':>14} {'v1.4+spots':>14} {'spots vs v1.4':>16}")
    for name, tune_pool, report_pool in folds:
        print(name, flush=True)
        tune_runs = [make_run(tune_pool, report_pool, seed) for seed in TUNE_SEEDS]
        report_runs = [make_run(report_pool, tune_pool, seed) for seed in REPORT_SEEDS]
        v1_scores, v1_4_scores, both_scores = [], [], []
        for run in report_runs:
            pts = map_at_5(v1_knn.place_new(run["names"], run["scores"]), run["truth"])
            v1_scores.append(weighted(pts, run["species"]))
        v1_4, _, _ = fit_and_score(tune_runs, report_runs, "base")
        both, known, new = fit_and_score(tune_runs, report_runs, "spots")
        v1_scores = np.asarray(v1_scores)
        v1_4 = np.asarray(v1_4)
        both = np.asarray(both)
        delta = both - v1_4
        print(
            f"{name:<22} {mean_std(v1_scores):>14} {mean_std(v1_4):>14} "
            f"{mean_std(both):>14} {delta.mean():+.3f} ± {delta.std(ddof=1):.3f}"
        )
        print(f"{'':<22} known {mean_std(known)}  new {mean_std(new)}")
    print("No submission file was written.")


if __name__ == "__main__":
    main()
