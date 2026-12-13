"""Let a same-side catalogue photo beat a slightly closer other-side photo.

Run from the repository root:

    python3 scripts/11_try_viewpoint.py

v1 scores an animal by its closest catalogue photo, whichever side that
photo shows. Here each animal also gets its closest photo of the same
viewpoint as the query. Two ways of using that:

  penalty: other-side matches are discounted by a fixed amount, unless the
           same-side photo is close enough to win on its own.
  bonus:   the usual score is unchanged, except a same-side winning photo
           gets a small boost.

Both the amount and the new_individual cutoff are chosen on seeds 0-4 and
scored on seeds 100-104. Not a submission.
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
AMOUNTS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15]
THRESHOLDS = np.round(np.arange(0.20, 0.901, 0.01), 3)

train, _ = load_tables()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoint = train.viewpoint.fillna("(missing)").to_numpy()
groups = near_duplicate_groups(ids, Z)


def weighted(points, query_species):
    mix = {"leopard": 0.564, "hyena": 0.436}
    return sum(mix[sp] * points[query_species == sp].mean() for sp in mix)


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


def animal_views(query_rows, gallery_rows):
    """Per species: best any-side closeness, best same-side closeness."""
    q_species = species[query_rows]
    q_view = viewpoint[query_rows]
    g_species = species[gallery_rows]
    g_ids = ids[gallery_rows]
    blocks = {}
    for sp in np.unique(q_species):
        q = np.where(q_species == sp)[0]
        g = np.where(g_species == sp)[0]
        g = g[np.argsort(g_ids[g], kind="stable")]
        animals, starts = np.unique(g_ids[g], return_index=True)
        S = cosine(Z[query_rows[q]], Z[gallery_rows[g]])
        best_any = np.maximum.reduceat(S, starts, axis=1).astype(np.float32)
        same = viewpoint[gallery_rows[g]][None, :] == q_view[q][:, None]
        best_same = np.maximum.reduceat(np.where(same, S, -np.inf), starts, axis=1)
        best_same = best_same.astype(np.float32)
        blocks[sp] = {
            "q": q,
            "animals": animals,
            "best_any": best_any,
            "best_same": best_same,
            "has_same": np.isfinite(best_same) & (best_same > -1e8),
        }
    return blocks


def scores_from(blocks, mode, amount):
    """mode 'penalty' discounts other-side matches. mode 'bonus' boosts same-side wins."""
    n = sum(len(blocks[sp]["q"]) for sp in blocks)
    names = np.empty((n, 5), dtype=object)
    scores = np.full((n, 5), -np.inf, dtype=np.float32)
    for sp, block in blocks.items():
        any_s = block["best_any"]
        same_s = block["best_same"]
        if mode == "penalty":
            corrected = np.maximum(same_s, any_s - amount)
        else:
            same_won = same_s >= any_s - 1e-5
            corrected = any_s + amount * same_won
        kk = min(5, corrected.shape[1])
        top = np.argpartition(-corrected, kk - 1, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(corrected, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        q = block["q"]
        names[q[:, None], np.arange(kk)] = block["animals"][top]
        scores[np.ix_(q, np.arange(kk))] = np.take_along_axis(corrected, top, axis=1)
    return names, scores


def same_side_available(blocks, truth, raw_id):
    """True when the true animal has a catalogue photo of the query's viewpoint."""
    available = np.zeros(len(truth), dtype=bool)
    for block in blocks.values():
        q = block["q"]
        lookup = {animal: i for i, animal in enumerate(block["animals"])}
        for row, animal in zip(q, raw_id[q]):
            slot = lookup.get(animal)
            if slot is not None:
                available[row] = bool(block["has_same"][np.where(block["q"] == row)[0][0], slot])
    return available


def build():
    runs = []
    for seed in TUNE_SEEDS + REPORT_SEEDS:
        split = make_split(train, groups, seed, new_share=NEW_SHARE)
        blocks = animal_views(split.query, split.gallery)
        names, scores = scores_from(blocks, "bonus", 0.0)
        runs.append({
            "seed": seed,
            "truth": split.truth,
            "raw_id": ids[split.query],
            "species": species[split.query],
            "blocks": blocks,
            "v1_names": names,
            "v1_scores": scores,
            "has_same": same_side_available(blocks, split.truth, ids[split.query]),
        })
        print(f"seed {seed}: {len(split.query)} queries", flush=True)
    return runs


def maps_of(runs, seeds, names, scores, threshold):
    out, known, new = [], [], []
    with_side, no_side = [], []
    for run, nm, sc in zip(runs, names, scores):
        if run["seed"] not in seeds:
            continue
        pts = map_at_5(v1_knn.place_new(nm, sc, threshold), run["truth"])
        out.append(weighted(pts, run["species"]))
        is_new = run["truth"] == NEW
        known.append(pts[~is_new].mean())
        new.append(pts[is_new].mean())
        both = ~is_new & run["has_same"]
        missing = ~is_new & ~run["has_same"]
        with_side.append(pts[both].mean() if both.any() else np.nan)
        no_side.append(pts[missing].mean() if missing.any() else np.nan)
    return out, known, new, with_side, no_side


def tune(runs, mode, amount):
    packed = [scores_from(run["blocks"], mode, amount) for run in runs]
    names = [p[0] for p in packed]
    scores = [p[1] for p in packed]
    curve = []
    for t in THRESHOLDS:
        vals, _, _, _, _ = maps_of(runs, TUNE_SEEDS, names, scores, t)
        curve.append(np.mean(vals))
    t_star = float(THRESHOLDS[int(np.argmax(curve))])
    return t_star, float(np.max(curve)), names, scores


def main():
    print("Splitting same-side and any-side matches...")
    runs = build()
    v1_names = [r["v1_names"] for r in runs]
    v1_scores = [r["v1_scores"] for r in runs]

    curve = []
    for t in THRESHOLDS:
        vals, _, _, _, _ = maps_of(runs, TUNE_SEEDS, v1_names, v1_scores, t)
        curve.append(np.mean(vals))
    v1_t = float(THRESHOLDS[int(np.argmax(curve))])
    at, known, new, with_side, no_side = maps_of(runs, REPORT_SEEDS, v1_names, v1_scores, 0.525)
    ret, _, _, _, _ = maps_of(runs, REPORT_SEEDS, v1_names, v1_scores, v1_t)
    share = np.mean([r["has_same"][r["truth"] != NEW].mean() for r in runs if r["seed"] in REPORT_SEEDS])
    print("\n== v1 ==")
    print(f"v1 at 0.525: {mean_std(at)}  (known {mean_std(known)}, new {mean_std(new)})")
    print(f"v1 retuned to {v1_t:.2f}: {mean_std(ret)}")
    print(f"Known queries whose animal has this viewpoint in the catalogue: {share:.1%}")
    print(f"v1 known, same side available {mean_std(with_side)}, not available {mean_std(no_side)}")

    print("\n== Same-side versus other-side ==")
    print(f"{'rule':<22} {'amount':>6} {'thr':>6} {'tune':>7} {'report':>14} "
          f"{'vs retuned v1':>16} {'same side':>14} {'other side':>14}")
    best = None
    for mode in ("penalty", "bonus"):
        for amount in AMOUNTS:
            t_star, tune_score, names, scores = tune(runs, mode, amount)
            report, known_r, new_r, side_r, other_r = maps_of(
                runs, REPORT_SEEDS, names, scores, t_star)
            delta = np.array(report) - np.array(ret)
            label = f"{mode}"
            print(f"{label:<22} {amount:6.2f} {t_star:6.2f} {tune_score:7.3f} "
                  f"{mean_std(report):>14} {delta.mean():+.3f} ± {delta.std(ddof=1):.3f} "
                  f"{mean_std(side_r):>14} {mean_std(other_r):>14}")
            if best is None or tune_score > best[0]:
                best = (tune_score, mode, amount, t_star, report, known_r, new_r, delta)
    _, mode, amount, t_star, report, known_r, new_r, delta = best
    print(f"\nBest on the tuning seeds: {mode} {amount:.2f}, cutoff {t_star:.2f}.")
    print(f"Report {mean_std(report)}  (known {mean_std(known_r)}, new {mean_std(new_r)})")
    print(f"Versus retuned v1: {delta.mean():+.3f} ± {delta.std(ddof=1):.3f}")
    print("No submission file was written.")


if __name__ == "__main__":
    main()
