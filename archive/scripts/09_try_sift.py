"""Re-rank v1's shortlist by matching the given SIFT spots.

Run from the repository root:

    python3 scripts/09_try_sift.py

For each pretend-test photo, v1 names the closest catalogue animals. This
script checks the one catalogue photo behind each of those names: it pairs
up the spots (Lowe's ratio test) and keeps a pair only when the spots also
line up under a shift, rotation and scale (a small RANSAC). Animals are
then re-ordered by how many spots survived.

The spot files must already sit in reid_student_data_main/. Not a submission.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import (  # noqa: E402
    NEW, SiftStore, cosine, load_global_features, load_tables, unit_length,
)
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_knn  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
SHORTLIST = 8
RATIO = 0.75
TOL_PX = 12.0
RANSAC_ITERS = 40
THRESHOLDS = np.round(np.arange(0.30, 0.901, 0.01), 3)
ALPHAS = [0.0, 0.05, 0.10, 0.20, 0.40]

train, _ = load_tables()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
groups = near_duplicate_groups(ids, Z)
store = SiftStore("train")
CACHE = {}


def spots(image_id):
    packed = CACHE.get(image_id)
    if packed is None:
        xy, desc = store.get(image_id)
        packed = (xy.astype(np.float32), desc.astype(np.float32))
        CACHE[image_id] = packed
    return packed


def match_counts(query_id, gallery_id):
    """Ratio-test matches, and how many of those also line up geometrically."""
    q_xy, q_desc = spots(query_id)
    g_xy, g_desc = spots(gallery_id)
    if len(q_desc) < 2 or len(g_desc) < 2:
        return 0, 0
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
        return int(n), 0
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
    return int(n), best_in


def shortlist(query_rows, gallery_rows):
    """Top SHORTLIST animals, the cosine of each, and the train row of its best photo."""
    n = len(query_rows)
    names = np.empty((n, SHORTLIST), dtype=object)
    cos = np.full((n, SHORTLIST), -np.inf, dtype=np.float32)
    photo = np.full((n, SHORTLIST), -1, dtype=np.int64)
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
        local = np.empty(best.shape, dtype=np.int32)
        for i, (a, b) in enumerate(zip(starts, ends)):
            local[:, i] = a + np.argmax(S[:, a:b], axis=1)
        kk = min(SHORTLIST, best.shape[1])
        top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(best, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        chosen_local = np.take_along_axis(local, top, axis=1)
        names[q[:, None], np.arange(kk)] = animals[top]
        cos[np.ix_(q, np.arange(kk))] = np.take_along_axis(best, top, axis=1)
        photo[np.ix_(q, np.arange(kk))] = gallery_rows[g[chosen_local]]
    return names, cos, photo


def five(animals, new_first):
    animals = [a for a in animals if isinstance(a, str)]
    if new_first:
        return [NEW] + animals[:4]
    return animals[:1] + [NEW] + animals[1:4]


def weighted(points, query_species):
    # Test mix is fixed: 56.4% leopard, 43.6% hyena (PROJECT.md).
    mix = {"leopard": 0.564, "hyena": 0.436}
    return sum(mix[sp] * points[query_species == sp].mean() for sp in mix)


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


def build():
    runs = []
    image_ids = train.id.to_numpy()
    for seed in TUNE_SEEDS + REPORT_SEEDS:
        t0 = time.time()
        split = make_split(train, groups, seed, new_share=NEW_SHARE)
        names, cos, photo = shortlist(split.query, split.gallery)
        n, k = names.shape
        ratio_n = np.zeros((n, k), dtype=np.int16)
        inliers = np.zeros((n, k), dtype=np.int16)
        q_ids = image_ids[split.query]
        for i in range(n):
            for j in range(k):
                if photo[i, j] < 0:
                    continue
                r, inl = match_counts(q_ids[i], image_ids[photo[i, j]])
                ratio_n[i, j] = r
                inliers[i, j] = inl
        runs.append({
            "seed": seed,
            "truth": split.truth,
            "raw_id": ids[split.query],
            "species": species[split.query],
            "names": names,
            "cos": cos,
            "inliers": inliers,
            "ratio_n": ratio_n,
        })
        print(f"seed {seed}: {n} queries in {time.time() - t0:.0f}s", flush=True)
    return runs


def v1_guesses(run, threshold):
    return v1_knn.place_new(run["names"], run["cos"], threshold)


def order_by(run, key):
    """key is (n, k), higher first. Cosine breaks ties."""
    rank = np.lexsort((-run["cos"], -key))
    rows = np.arange(len(rank))[:, None]
    return run["names"][rows, rank], run["cos"][rows, rank], run["inliers"][rows, rank]


def guesses_from(names, cos, new_first):
    return [five(names[i], new_first[i]) for i in range(len(names))]


def maps_of(runs, seeds, guess_fn):
    out, known, new = [], [], []
    for run in runs:
        if run["seed"] not in seeds:
            continue
        pts = map_at_5(guess_fn(run), run["truth"])
        out.append(weighted(pts, run["species"]))
        is_new = run["truth"] == NEW
        known.append(pts[~is_new].mean())
        new.append(pts[is_new].mean())
    return out, known, new


def main():
    print("Matching spots for each shortlisted animal...")
    runs = build()
    report = [r for r in runs if r["seed"] in REPORT_SEEDS]

    print("\n== Do the spots agree more for the right animal? ==")
    true_in, wrong_in, true_hit = [], [], []
    for run in report:
        inl = run["inliers"]
        for i, truth in enumerate(run["raw_id"]):
            if run["truth"][i] == NEW:
                continue
            slot = np.where(run["names"][i] == truth)[0]
            if len(slot) == 0:
                true_hit.append(0)
                continue
            others = inl[i].copy()
            others[slot[0]] = -1
            true_in.append(inl[i, slot[0]])
            wrong_in.append(others.max())
            true_hit.append(1)
    true_in = np.asarray(true_in)
    wrong_in = np.asarray(wrong_in)
    print(f"Right animal is inside the top {SHORTLIST} for {np.mean(true_hit):.1%} of known queries.")
    print(f"When it is: median lined-up spots, right animal {np.median(true_in):.0f}, "
          f"best wrong animal {np.median(wrong_in):.0f}.")
    print(f"Right animal has strictly more lined-up spots: {(true_in > wrong_in).mean():.1%}.")

    print("\n== Scores on seeds 100-104 ==")
    base, known_b, new_b = maps_of(report, REPORT_SEEDS, lambda r: v1_guesses(r, 0.525))
    print(f"v1 at 0.525: {mean_std(base)}  (known {mean_std(known_b)}, new {mean_std(new_b)})")

    # Re-order animals by lined-up spots. The new-vs-known decision stays v1's,
    # using the original best cosine, so this measures re-ranking only.
    def reorder_only(run, threshold):
        names, cos, _ = order_by(run, run["inliers"])
        new_first = run["cos"][:, 0] < threshold
        return guesses_from(names, cos, new_first)

    re, known_r, new_r = maps_of(report, REPORT_SEEDS, lambda r: reorder_only(r, 0.525))
    delta = np.array(re) - np.array(base)
    print(f"spots reorder, same 0.525 decision: {mean_std(re)}  "
          f"vs v1 {delta.mean():+.3f} ± {delta.std(ddof=1):.3f}")
    print(f"  known {mean_std(known_r)}, new {mean_std(new_r)}")

    # Fused score: cosine plus a bonus for lined-up spots. Tune alpha and the
    # cutoff on seeds 0-4, then score seeds 100-104.
    def fused(run, alpha, threshold):
        bonus = np.minimum(run["inliers"], 30) / 30
        score = run["cos"] + alpha * bonus
        names, cos, _ = order_by(run, score)
        return guesses_from(names, cos, score.max(axis=1) < threshold)

    best = None
    for alpha in ALPHAS:
        for t in THRESHOLDS:
            vals, _, _ = maps_of(runs, TUNE_SEEDS, lambda r, a=alpha, t=t: fused(r, a, t))
            score = float(np.mean(vals))
            if best is None or score > best[0]:
                best = (score, alpha, float(t))
    _, alpha, t_star = best
    fused_vals, known_f, new_f = maps_of(
        report, REPORT_SEEDS, lambda r: fused(r, alpha, t_star))
    # v1 retuned on the same seeds, for a fair comparison.
    curve = []
    for t in THRESHOLDS:
        vals, _, _ = maps_of(runs, TUNE_SEEDS, lambda r, t=t: v1_guesses(r, t))
        curve.append(np.mean(vals))
    v1_t = float(THRESHOLDS[int(np.argmax(curve))])
    v1_ret, _, _ = maps_of(report, REPORT_SEEDS, lambda r: v1_guesses(r, v1_t))
    delta = np.array(fused_vals) - np.array(v1_ret)
    print(f"fused spots+cosine, alpha {alpha:.2f}, cutoff {t_star:.2f}: {mean_std(fused_vals)}")
    print(f"  vs retuned v1 ({v1_t:.2f}, {mean_std(v1_ret)}): {delta.mean():+.3f} ± {delta.std(ddof=1):.3f}")
    print(f"  known {mean_std(known_f)}, new {mean_std(new_f)}")
    print("No submission file was written.")


if __name__ == "__main__":
    main()
