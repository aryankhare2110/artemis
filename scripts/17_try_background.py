"""Penalise animals that match everyone, not just this photo.

Run from the repository root:

    python3 scripts/17_try_background.py

v1 scores an animal by its single closest catalogue photo. An animal with
hundreds of photos gets many chances at an accidental close match. Here each
animal also gets a background score: how close it usually is to photos of
other animals in the catalogue. The ranking score is the query's closeness
minus that background.

Background is computed from catalogue photos only. Scored on the 31% local
split. Not a submission.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, cosine, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_knn  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
# Corrected scores are closeness minus a background around 0.3-0.6, so the
# cutoff lives lower than v1's 0.525.
THRESHOLDS = np.round(np.arange(-0.25, 0.501, 0.005), 3)
Z_THRESHOLDS = np.round(np.arange(-1.0, 3.01, 0.02), 3)
V1_THRESHOLDS = np.round(np.arange(0.30, 0.901, 0.01), 3)

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
groups = near_duplicate_groups(ids, Z)


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


def per_animal(query_Z, query_species, gallery_Z, gallery_ids, gallery_species):
    """Best closeness of every query to every catalogue animal, per species."""
    blocks = {}
    for sp in np.unique(query_species):
        q = np.where(query_species == sp)[0]
        g = np.where(gallery_species == sp)[0]
        g = g[np.argsort(gallery_ids[g], kind="stable")]
        animals, starts = np.unique(gallery_ids[g], return_index=True)
        S = cosine(query_Z[q], gallery_Z[g])
        best = np.maximum.reduceat(S, starts, axis=1).astype(np.float32)
        blocks[sp] = {"q": q, "g": g, "animals": animals, "starts": starts, "best": best}
    return blocks


def backgrounds(block, gallery_Z, gallery_ids):
    """How close each animal usually is to catalogue photos of other animals.

    Returns mean, median, 75th, 90th percentile, and std of that closeness.
    """
    g = block["g"]
    starts = block["starts"]
    animals = block["animals"]
    S = cosine(gallery_Z[g], gallery_Z[g])
    np.fill_diagonal(S, -np.inf)
    closest = np.maximum.reduceat(S, starts, axis=1)
    own = gallery_ids[g]
    mean = np.empty(len(animals), np.float32)
    median = np.empty(len(animals), np.float32)
    p75 = np.empty(len(animals), np.float32)
    p90 = np.empty(len(animals), np.float32)
    std = np.empty(len(animals), np.float32)
    for a, animal in enumerate(animals):
        stranger = closest[own != animal, a]
        mean[a] = stranger.mean()
        median[a] = np.median(stranger)
        p75[a] = np.percentile(stranger, 75)
        p90[a] = np.percentile(stranger, 90)
        std[a] = stranger.std()
    return {"mean": mean, "median": median, "p75": p75, "p90": p90, "std": std}


def pack_scores(blocks, backgrounds_by_sp, kind):
    """Stack a corrected score matrix's top-5 into name/score arrays."""
    n = sum(len(blocks[sp]["q"]) for sp in blocks)
    names = np.empty((n, 5), dtype=object)
    scores = np.full((n, 5), -np.inf, dtype=np.float32)
    top_name = np.empty(n, dtype=object)
    for sp, block in blocks.items():
        raw = block["best"]
        bg = backgrounds_by_sp[sp]
        if kind == "z":
            corrected = (raw - bg["mean"]) / np.maximum(bg["std"], 1e-4)
        else:
            corrected = raw - bg[kind]
        kk = min(5, corrected.shape[1])
        top = np.argpartition(-corrected, kk - 1, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(corrected, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        q = block["q"]
        names[q[:, None], np.arange(kk)] = block["animals"][top]
        scores[np.ix_(q, np.arange(kk))] = np.take_along_axis(corrected, top, axis=1)
        top_name[q] = block["animals"][top[:, 0]]
    return names, scores, top_name


def build():
    runs = []
    for seed in TUNE_SEEDS + REPORT_SEEDS:
        split = make_split(train, groups, seed, new_share=NEW_SHARE)
        g_ids = ids[split.gallery]
        blocks = per_animal(
            Z[split.query], species[split.query],
            Z[split.gallery], g_ids, species[split.gallery],
        )
        bg = {sp: backgrounds(block, Z[split.gallery], g_ids) for sp, block in blocks.items()}
        raw_names, raw_scores, raw_top = pack_scores(blocks, bg, "mean")
        # pack_scores with a zero background is just v1. Rebuild raw top from best.
        # raw_names above is mean-corrected. Keep the blocks and backgrounds.
        counts = {a: c for a, c in zip(*np.unique(g_ids, return_counts=True))}
        runs.append({
            "seed": seed,
            "truth": split.truth,
            "species": species[split.query],
            "n_in_gallery": split.n_in_gallery,
            "blocks": blocks,
            "bg": bg,
            "counts": counts,
            "raw_top_placeholder": raw_top,
            "raw_names_placeholder": raw_names,
            "raw_scores_placeholder": raw_scores,
        })
        print(f"seed {seed}: {len(split.query)} queries", flush=True)
    return runs


def guesses(run, kind, threshold):
    names, scores, top_name = pack_scores(run["blocks"], run["bg"], kind)
    return v1_knn.place_new(names, scores, threshold), top_name


def v1_pack(run):
    """v1 names and scores, reused across cutoffs."""
    n = len(run["truth"])
    names = np.empty((n, 5), dtype=object)
    scores = np.full((n, 5), -np.inf, dtype=np.float32)
    top_name = np.empty(n, dtype=object)
    for sp, block in run["blocks"].items():
        raw = block["best"]
        kk = min(5, raw.shape[1])
        top = np.argpartition(-raw, kk - 1, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(raw, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        q = block["q"]
        names[q[:, None], np.arange(kk)] = block["animals"][top]
        scores[np.ix_(q, np.arange(kk))] = np.take_along_axis(raw, top, axis=1)
        top_name[q] = block["animals"][top[:, 0]]
    return names, scores, top_name


def maps_from(runs, seeds, names_of, scores_of, threshold):
    out, known, new = [], [], []
    sized = {(1, 2): [], (3, 10): [], (11, 10**9): []}
    for run in runs:
        if run["seed"] not in seeds:
            continue
        pts = map_at_5(v1_knn.place_new(names_of(run), scores_of(run), threshold), run["truth"])
        out.append(weighted(pts, run["species"]))
        is_new = run["truth"] == NEW
        known.append(pts[~is_new].mean())
        new.append(pts[is_new].mean())
        for lo, hi in sized:
            m = ~is_new & (run["n_in_gallery"] >= lo) & (run["n_in_gallery"] <= hi)
            sized[(lo, hi)].append(pts[m].mean() if m.any() else np.nan)
    return out, known, new, sized


def mega_share(runs, seeds, top_of):
    """Of wrong top names, the share that are animals with 51+ catalogue photos."""
    hits = total = 0
    for run in runs:
        if run["seed"] not in seeds:
            continue
        top = top_of(run)
        wrong = top != run["truth"]
        for name in top[wrong]:
            total += 1
            if run["counts"].get(name, 0) >= 51:
                hits += 1
    return hits / max(total, 1)


def main():
    print("Scoring catalogue animals against other catalogue animals...")
    runs = build()
    for run in runs:
        names, scores, top = v1_pack(run)
        run["v1_names"] = names
        run["v1_scores"] = scores
        run["v1_top"] = top

    print("\n== v1 on these splits ==")
    curve = []
    for t in V1_THRESHOLDS:
        vals, _, _, _ = maps_from(runs, TUNE_SEEDS, lambda r: r["v1_names"], lambda r: r["v1_scores"], t)
        curve.append(np.mean(vals))
    v1_t = float(V1_THRESHOLDS[int(np.argmax(curve))])
    at_525, k525, n525, s525 = maps_from(
        runs, REPORT_SEEDS, lambda r: r["v1_names"], lambda r: r["v1_scores"], 0.525)
    retuned, _, _, _ = maps_from(
        runs, REPORT_SEEDS, lambda r: r["v1_names"], lambda r: r["v1_scores"], v1_t)
    print(f"v1 at 0.525: {mean_std(at_525)}  (known {mean_std(k525)}, new {mean_std(n525)})")
    print(f"v1 retuned to {v1_t:.3f}: {mean_std(retuned)}")
    print(f"wrong top name is a 51+ photo animal: {mega_share(runs, REPORT_SEEDS, lambda r: r['v1_top']):.1%}")

    print("\n== Closeness minus background ==")
    print(f"{'background':<12} {'thr':>7} {'tune':>7} {'report':>14} {'vs retuned v1':>16} "
          f"{'known':>14} {'new':>14} {'mega wrong':>10}")
    kinds = ["mean", "median", "p75", "p90", "z"]
    cached = {}
    for kind in kinds:
        for run in runs:
            names, scores, top = pack_scores(run["blocks"], run["bg"], kind)
            cached[(id(run), kind)] = (names, scores, top)
        grid = Z_THRESHOLDS if kind == "z" else THRESHOLDS
        curve = []
        for t in grid:
            vals = []
            for run in runs:
                if run["seed"] not in TUNE_SEEDS:
                    continue
                names, scores, _ = cached[(id(run), kind)]
                pts = map_at_5(v1_knn.place_new(names, scores, t), run["truth"])
                vals.append(weighted(pts, run["species"]))
            curve.append(np.mean(vals))
        t_star = float(grid[int(np.argmax(curve))])
        report, known, new, sized = [], [], [], {(1, 2): [], (3, 10): [], (11, 10**9): []}
        for run in runs:
            if run["seed"] not in REPORT_SEEDS:
                continue
            names, scores, _ = cached[(id(run), kind)]
            pts = map_at_5(v1_knn.place_new(names, scores, t_star), run["truth"])
            report.append(weighted(pts, run["species"]))
            is_new = run["truth"] == NEW
            known.append(pts[~is_new].mean())
            new.append(pts[is_new].mean())
            for lo, hi in sized:
                m = ~is_new & (run["n_in_gallery"] >= lo) & (run["n_in_gallery"] <= hi)
                sized[(lo, hi)].append(pts[m].mean() if m.any() else np.nan)
        delta = np.array(report) - np.array(retuned)
        mega = mega_share(runs, REPORT_SEEDS, lambda r, k=kind: cached[(id(r), k)][2])
        print(f"{kind:<12} {t_star:7.3f} {max(curve):7.3f} {mean_std(report):>14} "
              f"{delta.mean():+.3f} ± {delta.std(ddof=1):.3f} {mean_std(known):>14} "
              f"{mean_std(new):>14} {mega:10.1%}")
        if kind == "mean":
            print(f"{'':<12} known by catalogue size: "
                  f"1-2 photos {mean_std(sized[(1, 2)])}, "
                  f"3-10 {mean_std(sized[(3, 10)])}, "
                  f"11+ {mean_std(sized[(11, 10**9)])}")
            print(f"{'':<12} v1 at 0.525, same buckets: "
                  f"1-2 {mean_std(s525[(1, 2)])}, "
                  f"3-10 {mean_std(s525[(3, 10)])}, "
                  f"11+ {mean_std(s525[(11, 10**9)])}")
    print("No submission file was written.")


if __name__ == "__main__":
    main()
