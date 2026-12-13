"""Give each unmatched photo its own temporary name, then match later photos to it.

Run from the repository root:

    python3 scripts/08_try_pseudo_ids.py

A photo that clears the cutoff is a catalogue animal. A photo that does not
becomes unlab001, unlab002, ... Later photos are compared with the catalogue
and with those temporary animals. Temporary names are written as
new_individual in the five guesses, because that is the only legal label
for an animal outside the catalogue.

Scored on the 31% local split. Not a submission.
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
THRESHOLDS = np.round(np.arange(0.30, 0.901, 0.005), 3)

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
groups = near_duplicate_groups(ids, Z)


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


def animal_table(query_Z, query_species, gallery_Z, gallery_ids, gallery_species):
    """Per species: query rows, animal names, best catalogue similarity."""
    out = {}
    for sp in np.unique(query_species):
        q = np.where(query_species == sp)[0]
        g = np.where(gallery_species == sp)[0]
        g = g[np.argsort(gallery_ids[g], kind="stable")]
        animals, starts = np.unique(gallery_ids[g], return_index=True)
        S = cosine(query_Z[q], gallery_Z[g])
        best = np.maximum.reduceat(S, starts, axis=1).astype(np.float32)
        out[sp] = {"q": q, "animals": animals, "best": best}
    return out


def five(top_names, chosen, is_new):
    animals = [a for a in top_names if a is not None]
    if is_new:
        return [NEW] + animals[:4]
    rest = [a for a in animals if a != chosen]
    return [chosen, NEW] + rest[:3]


def assign(block, S, threshold, rule, grow):
    """Walk one species. Return a name and a new/known flag per local row.

    rule 'catalogue': a catalogue animal above the cutoff always wins.
    rule 'closest': the single highest score wins, catalogue or temporary.
    grow: a photo assigned to a catalogue animal is stored with that animal,
    so a later photo can match this new view of it.
    """
    q = block["q"]
    animals = block["animals"]
    base = block["best"]
    n_local = len(q)
    n_animals = len(animals)
    # S is indexed by full query index. Walk confident catalogue matches first.
    order = np.argsort(-base.max(axis=1))
    grown_idx = []
    grown_animal = []
    pseudo_idx = []
    pseudo_owner = []
    n_pseudo = 0
    chosen = np.empty(n_local, dtype=object)
    is_new = np.zeros(n_local, dtype=bool)
    cluster = np.full(n_local, -1, dtype=np.int64)

    for local in order:
        scores = base[local].astype(np.float32, copy=True)
        full_i = int(q[local])
        if grow and grown_idx:
            extra = np.full(n_animals, -np.inf, dtype=np.float32)
            np.maximum.at(extra, np.asarray(grown_animal), S[full_i, grown_idx])
            np.maximum(scores, extra, out=scores)
        best_animal = float(scores.max())
        animal_slot = int(scores.argmax())
        if pseudo_idx:
            sims = S[full_i, pseudo_idx]
            k = int(sims.argmax())
            best_pseudo = float(sims[k])
            pseudo_id = int(pseudo_owner[k])
        else:
            best_pseudo, pseudo_id = -np.inf, -1

        if rule == "catalogue":
            take_animal = best_animal >= threshold
        else:
            take_animal = best_animal >= threshold and best_animal >= best_pseudo

        if take_animal:
            chosen[local] = animals[animal_slot]
            is_new[local] = False
            if grow:
                grown_idx.append(full_i)
                grown_animal.append(animal_slot)
        elif best_pseudo >= threshold:
            chosen[local] = NEW
            is_new[local] = True
            cluster[local] = pseudo_id
            pseudo_idx.append(full_i)
            pseudo_owner.append(pseudo_id)
        else:
            chosen[local] = NEW
            is_new[local] = True
            cluster[local] = n_pseudo
            pseudo_idx.append(full_i)
            pseudo_owner.append(n_pseudo)
            n_pseudo += 1
    return chosen, is_new, cluster


def build_runs():
    runs = []
    for seed in TUNE_SEEDS + REPORT_SEEDS:
        split = make_split(train, groups, seed, new_share=NEW_SHARE)
        qZ = Z[split.query]
        table = animal_table(qZ, species[split.query], Z[split.gallery],
                             ids[split.gallery], species[split.gallery])
        S = np.full((len(split.query), len(split.query)), -np.inf, dtype=np.float32)
        for sp in table:
            q = table[sp]["q"]
            block = cosine(qZ[q], qZ[q])
            np.fill_diagonal(block, -np.inf)
            S[np.ix_(q, q)] = block
        # v1 top-5 from the untouched catalogue scores.
        names = np.empty((len(split.query), 5), dtype=object)
        scores = np.full((len(split.query), 5), -np.inf, dtype=np.float32)
        for sp, block in table.items():
            kk = min(5, len(block["animals"]))
            top = np.argpartition(-block["best"], kk - 1, axis=1)[:, :kk]
            order = np.argsort(-np.take_along_axis(block["best"], top, axis=1), axis=1)
            top = np.take_along_axis(top, order, axis=1)
            names[block["q"], :kk] = block["animals"][top]
            scores[block["q"], :kk] = np.take_along_axis(block["best"], top, axis=1)
        runs.append({
            "seed": seed,
            "truth": split.truth,
            "raw_id": ids[split.query],
            "species": species[split.query],
            "table": table,
            "S": S,
            "names": names,
            "scores": scores,
        })
    return runs


def guesses(run, threshold, rule, grow):
    n = len(run["truth"])
    chosen = np.empty(n, dtype=object)
    is_new = np.zeros(n, dtype=bool)
    cluster = np.full(n, -1, dtype=np.int64)
    offset = 0
    for block in run["table"].values():
        ch, nw, cl = assign(block, run["S"], threshold, rule, grow)
        q = block["q"]
        chosen[q] = ch
        is_new[q] = nw
        # Keep cluster ids from colliding across species.
        clustered = cl >= 0
        cluster[q[clustered]] = cl[clustered] + offset
        offset += int(cl.max()) + 1 if len(cl) else 0
    out = []
    for i in range(n):
        out.append(five(run["names"][i], chosen[i], is_new[i]))
    return out, cluster, is_new


def purity(run, cluster):
    """Share of temporary groups whose photos are all the same animal."""
    good = total = 0
    for c in np.unique(cluster):
        if c < 0:
            continue
        members = np.where(cluster == c)[0]
        if len(members) < 2:
            continue
        total += 1
        good += len(set(run["raw_id"][members])) == 1
    if total == 0:
        return np.nan, 0
    return good / total, total


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


def score_seeds(runs, seeds, threshold, rule, grow):
    maps, known, new, changed = [], [], [], []
    purities, n_groups = [], []
    for run in runs:
        if run["seed"] not in seeds:
            continue
        pred, cluster, is_new = guesses(run, threshold, rule, grow)
        base = v1_knn.place_new(run["names"], run["scores"], threshold)
        pts = map_at_5(pred, run["truth"])
        maps.append(weighted(pts, run["species"]))
        known_m = run["truth"] != NEW
        known.append(pts[known_m].mean())
        new.append(pts[~known_m].mean())
        changed.append(np.mean([a != b for a, b in zip(pred, base)]))
        p, n_g = purity(run, cluster)
        purities.append(p)
        n_groups.append(n_g)
    return maps, known, new, changed, purities, n_groups


def main():
    print("Building splits...")
    runs = build_runs()
    print("\n== v1, same splits, for reference ==")
    for label, t in (("v1 cutoff 0.525", 0.525),):
        vals = []
        for run in runs:
            if run["seed"] not in REPORT_SEEDS:
                continue
            pts = map_at_5(v1_knn.place_new(run["names"], run["scores"], t), run["truth"])
            vals.append(weighted(pts, run["species"]))
        print(f"{label}: {mean_std(vals)}")

    # Retune v1's own cutoff so a gain is not just a new cutoff.
    curve = []
    for t in THRESHOLDS:
        vals = []
        for run in runs:
            if run["seed"] not in TUNE_SEEDS:
                continue
            pts = map_at_5(v1_knn.place_new(run["names"], run["scores"], t), run["truth"])
            vals.append(weighted(pts, run["species"]))
        curve.append(np.mean(vals))
    v1_t = float(THRESHOLDS[int(np.argmax(curve))])
    vals = []
    for run in runs:
        if run["seed"] not in REPORT_SEEDS:
            continue
        pts = map_at_5(v1_knn.place_new(run["names"], run["scores"], v1_t), run["truth"])
        vals.append(weighted(pts, run["species"]))
    v1_report = np.array(vals)
    print(f"v1 retuned to {v1_t:.3f}: {mean_std(v1_report)}")

    print("\n== Temporary names for unmatched photos ==")
    print("Photos are walked most-confident first. 'catalogue' means a real")
    print("animal above the cutoff always wins. 'closest' means whichever score")
    print("is higher, the real animal or a temporary one. 'grow' stores a photo")
    print("with the animal it was given, so the next photo can match that view.")
    print(f"{'rule':<28} {'thr':>6} {'tune':>7} {'report':>14} {'vs v1':>14} "
          f"{'rows changed':>12} {'group purity':>13}")
    settings = [
        ("catalogue", False),
        ("catalogue", True),
        ("closest", False),
        ("closest", True),
    ]
    for rule, grow in settings:
        tune_curve = []
        for t in THRESHOLDS:
            maps, *_ = score_seeds(runs, TUNE_SEEDS, t, rule, grow)
            tune_curve.append(np.mean(maps))
        t_star = float(THRESHOLDS[int(np.argmax(tune_curve))])
        maps, known, new, changed, purities, n_groups = score_seeds(
            runs, REPORT_SEEDS, t_star, rule, grow)
        # Compare against v1 at the SAME cutoff, seed by seed.
        base = []
        for run in runs:
            if run["seed"] not in REPORT_SEEDS:
                continue
            pts = map_at_5(v1_knn.place_new(run["names"], run["scores"], t_star), run["truth"])
            base.append(weighted(pts, run["species"]))
        delta = np.array(maps) - np.array(base)
        name = f"{rule}, grow={grow}"
        print(f"{name:<28} {t_star:6.3f} {max(tune_curve):7.3f} {mean_std(maps):>14} "
              f"{delta.mean():+.3f} ± {delta.std(ddof=1):.3f} {np.mean(changed):12.1%} "
              f"{np.nanmean(purities):13.1%}")
        print(f"{'':<28} {'':6} {'':7} known {mean_std(known)}  new {mean_std(new)}  "
              f"groups/seed {np.mean(n_groups):.0f}")


if __name__ == "__main__":
    main()
