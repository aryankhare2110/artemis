"""Local experiment: two ways of using unlabelled "test" photos.

Run from the repository root:

    python3 scripts/14_try_unlabelled_test.py

Idea A. Group photos that look like each other and let them share one answer.
Idea B. Subtract a typical photo (and, separately, whiten) before matching.
        The typical photo is fit either on the catalogue alone, which the
        rules allow, or on the catalogue plus the unlabelled queries.

The pretend-test photos are the validation queries (31% new animals).
Their names are used only to score the result, never to build the groups
or the typical photo.

This is not a Kaggle submission. It only uses validation queries as a
pretend test; models still predict each real test photo on its own (D-008).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, cosine, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_knn  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

TUNE_SEEDS = [0, 1, 2, 3, 4]
REPORT_SEEDS = [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
TAUS = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
THRESHOLDS = np.round(np.arange(0.30, 0.901, 0.005), 3)
# Groups larger than this are left unmatched. A low bar would glue a whole
# species into one answer, which the tuning seeds then correctly reject.
MAX_COMPONENT = 12
WHITEN_K = 256

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
Z_test = unit_length(load_global_features(test.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
test_species = test.species.to_numpy()
groups = near_duplicate_groups(ids, Z)


def weighted(points, query_species):
    return sum(TEST_MIX[sp] * points[query_species == sp].mean() for sp in TEST_MIX)


def rankings(query_Z, query_species, gallery_Z, gallery_ids, gallery_species):
    """Best similarity of each query to each catalogue animal, per species."""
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


def top_names_scores(animals, best, k=5):
    n, m = best.shape
    kk = min(k, m)
    top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
    order = np.argsort(-np.take_along_axis(best, top, axis=1), axis=1)
    top = np.take_along_axis(top, order, axis=1)
    names = np.empty((n, kk), dtype=object)
    names[:] = animals[top]
    scores = np.take_along_axis(best, top, axis=1).astype(np.float32)
    return names, scores


def pack(rank):
    """Stack per-species rankings into arrays aligned with the query list."""
    n = sum(len(rank[sp]["q"]) for sp in rank)
    names = np.empty((n, 5), dtype=object)
    scores = np.full((n, 5), -np.inf, dtype=np.float32)
    best = {}
    for sp, block in rank.items():
        q = block["q"]
        nm, sc = top_names_scores(block["animals"], block["best"])
        names[q] = nm
        scores[q] = sc
        best[sp] = block
    return names, scores, best


def nn_and_mutual(feat, feat_species):
    """Nearest other photo, and that neighbour only when the pair is mutual."""
    n = len(feat)
    nn_sim = np.full(n, -np.inf, dtype=np.float32)
    mutual_sim = np.full(n, -np.inf, dtype=np.float32)
    partner = np.full(n, -1, dtype=np.int64)
    for sp in np.unique(feat_species):
        q = np.where(feat_species == sp)[0]
        if len(q) < 2:
            continue
        S = cosine(feat[q], feat[q])
        np.fill_diagonal(S, -np.inf)
        nn = np.argmax(S, axis=1)
        sim = S[np.arange(len(q)), nn].astype(np.float32)
        nn_sim[q] = sim
        mutual = nn[nn] == np.arange(len(q))
        mutual_sim[q[mutual]] = sim[mutual]
        partner[q[mutual]] = q[nn[mutual]]
    return nn_sim, mutual_sim, partner


def component_labels(feat, feat_species, tau, max_size):
    """Group label per photo. Photos in a group bigger than max_size stay alone."""
    labels = np.arange(len(feat), dtype=np.int64)
    next_id = 0
    assigned = np.full(len(feat), -1, dtype=np.int64)
    for sp in np.unique(feat_species):
        q = np.where(feat_species == sp)[0]
        if len(q) < 2:
            continue
        S = cosine(feat[q], feat[q])
        np.fill_diagonal(S, -np.inf)
        _, lab = connected_components(csr_matrix(S >= tau), directed=False)
        for c in np.unique(lab):
            members = np.where(lab == c)[0]
            if len(members) < 2 or len(members) > max_size:
                continue
            assigned[q[members]] = next_id
            next_id += 1
    alone = np.where(assigned < 0)[0]
    assigned[alone] = next_id + np.arange(len(alone))
    labels[:] = assigned
    return labels


def pool_scores(rank, members_of):
    """Max similarity across a group, written back onto every member.

    members_of: array of query indices, grouped by equal labels. Pass only
    the rows that should share (a pair, or a whole component).
    Returns a copy of the per-species score matrices with pooled rows.
    """
    pooled = {sp: block["best"].copy() for sp, block in rank.items()}
    index_in = {}
    for sp, block in rank.items():
        index_in[sp] = {int(q): i for i, q in enumerate(block["q"])}
    # members_of is a list of index-arrays
    for members in members_of:
        if len(members) < 2:
            continue
        sp = None
        local = []
        for q in members:
            for candidate, lookup in index_in.items():
                if int(q) in lookup:
                    sp = candidate
                    local.append(lookup[int(q)])
                    break
        block = pooled[sp]
        block[local] = block[local].max(axis=0)
    return pooled


def groups_from_mutual(mutual_sim, partner, tau):
    seen = set()
    groups = []
    linked = mutual_sim >= tau
    for i in np.where(linked)[0]:
        j = int(partner[i])
        key = (min(int(i), j), max(int(i), j))
        if key in seen or j < 0:
            continue
        seen.add(key)
        groups.append(np.array(key))
    return groups


def groups_from_components(labels):
    groups = []
    for c in np.unique(labels):
        members = np.where(labels == c)[0]
        if len(members) >= 2:
            groups.append(members)
    return groups


def guesses_for(names, scores, threshold):
    return v1_knn.place_new(names, scores, threshold)


def sweep_threshold(names, scores, truth, query_species, thresholds):
    """Best threshold on these queries, and the MAP@5 at every threshold."""
    curve = []
    for t in thresholds:
        pts = map_at_5(guesses_for(names, scores, t), truth)
        curve.append(weighted(pts, query_species))
    curve = np.array(curve)
    return float(thresholds[int(curve.argmax())]), curve


def apply_pool_rescue(own_names, own_scores, pool_names, pool_scores, threshold):
    """Weak queries borrow the group's ranking. Confident queries keep their own."""
    names = own_names.copy()
    scores = own_scores.copy()
    weak = own_scores[:, 0] < threshold
    names[weak] = pool_names[weak]
    scores[weak] = pool_scores[weak]
    return guesses_for(names, scores, threshold)


def mean_std(values):
    values = np.array(values, dtype=float)
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


def transform(gallery_Z, query_Z, gallery_species, query_species, fit, kind):
    """Return re-scaled gallery and query features.

    fit: 'gallery' or 'both'. kind: 'mean' or 'whiten'.
    The average (and the whitening, if any) is fit separately per species.
    """
    width = WHITEN_K if kind == "whiten" else gallery_Z.shape[1]
    g_out = np.empty((len(gallery_Z), width), dtype=np.float32)
    q_out = np.empty((len(query_Z), width), dtype=np.float32)
    for sp in np.unique(query_species):
        g = np.where(gallery_species == sp)[0]
        q = np.where(query_species == sp)[0]
        base = np.vstack([gallery_Z[g], query_Z[q]]) if fit == "both" else gallery_Z[g]
        mu = base.mean(axis=0)
        centered = base - mu
        if kind == "whiten":
            _, singular, vt = np.linalg.svd(centered, full_matrices=False)
            kk = min(WHITEN_K, len(singular))
            eig = (singular ** 2) / max(len(base) - 1, 1)
            scale = np.sqrt(eig[:kk] + 1e-5)
            W = vt[:kk].T / scale
            g_out[g] = (gallery_Z[g] - mu) @ W
            q_out[q] = (query_Z[q] - mu) @ W
        else:
            g_out[g] = gallery_Z[g] - mu
            q_out[q] = query_Z[q] - mu
    return unit_length(g_out), unit_length(q_out)


def build_runs():
    runs = []
    for seed in TUNE_SEEDS + REPORT_SEEDS:
        split = make_split(train, groups, seed, new_share=NEW_SHARE)
        rank = rankings(Z[split.query], species[split.query], Z[split.gallery],
                        ids[split.gallery], species[split.gallery])
        names, scores, _ = pack(rank)
        nn_sim, mutual_sim, partner = nn_and_mutual(Z[split.query], species[split.query])
        runs.append({
            "seed": seed,
            "query": split.query,
            "gallery": split.gallery,
            "truth": split.truth,
            "raw_id": ids[split.query],
            "species": species[split.query],
            "rank": rank,
            "names": names,
            "scores": scores,
            "nn_sim": nn_sim,
            "mutual_sim": mutual_sim,
            "partner": partner,
        })
    return runs


def subset(runs, seeds):
    return [r for r in runs if r["seed"] in seeds]


def main():
    print("Loading validation splits...")
    runs = build_runs()
    tune = subset(runs, TUNE_SEEDS)
    report = subset(runs, REPORT_SEEDS)

    print("\n== How close is a photo to the nearest other photo? ==")
    test_nn, test_mutual, test_partner = nn_and_mutual(Z_test, test_species)
    val_nn = np.concatenate([r["nn_sim"] for r in report])
    val_mutual = np.concatenate([r["mutual_sim"] for r in report])

    def describe(name, sim):
        finite = sim[np.isfinite(sim)]
        qs = np.quantile(finite, [0.5, 0.9, 0.95])
        rates = " ".join(f">={tau:.2f} {(sim >= tau).mean():.1%}" for tau in TAUS)
        print(f"{name}: median {qs[0]:.3f}, 90th {qs[1]:.3f}, 95th {qs[2]:.3f}")
        print(f"  share of photos: {rates}")

    describe("Real test, nearest other test photo", test_nn)
    describe("Validation queries, nearest other query", val_nn)
    print("Share of photos in a mutual pair "
          "(each is the other's nearest photo):")
    print("  real test:      "
          + " ".join(f">={tau:.2f} {(test_mutual >= tau).mean():.1%}" for tau in TAUS))
    print("  validation:     "
          + " ".join(f">={tau:.2f} {(val_mutual >= tau).mean():.1%}" for tau in TAUS))

    # ------------------------------------------------------------------
    # Baseline v1, same splits, threshold retuned on seeds 0-4.
    # ------------------------------------------------------------------
    def maps_at(runs_, names_of, scores_of, threshold):
        out = []
        known, new = [], []
        for r in runs_:
            pts = map_at_5(guesses_for(names_of(r), scores_of(r), threshold), r["truth"])
            out.append(weighted(pts, r["species"]))
            is_new = r["truth"] == NEW
            known.append(pts[~is_new].mean())
            new.append(pts[is_new].mean())
        return out, known, new

    tune_curve = []
    for t in THRESHOLDS:
        vals, _, _ = maps_at(tune, lambda r: r["names"], lambda r: r["scores"], t)
        tune_curve.append(np.mean(vals))
    v1_threshold = float(THRESHOLDS[int(np.argmax(tune_curve))])
    frozen, known_v1, new_v1 = maps_at(report, lambda r: r["names"], lambda r: r["scores"], 0.525)
    print("\n== v1 on these splits (31% new, seeds 100-104) ==")
    retuned, known_rt, new_rt = maps_at(
        report, lambda r: r["names"], lambda r: r["scores"], v1_threshold)
    print(f"v1 at 0.525:          {mean_std(frozen)}  "
          f"(known {mean_std(known_v1)}, new {mean_std(new_v1)})")
    print(f"v1 retuned to {v1_threshold:.3f}: {mean_std(retuned)}  "
          f"(known {mean_std(known_rt)}, new {mean_std(new_rt)}; "
          f"threshold chosen on seeds 0-4)")

    print("\n== Do lookalike queries already agree? ==")
    print("Among mutual pairs in the report seeds: how often the two photos")
    print("name a different animal, and how often one is above 0.525 and the other is not.")
    print(f"{'tau':>5} {'pairs':>7} {'different top animal':>22} {'one confident':>14} "
          f"{'mean |score gap|':>16}")
    for tau in TAUS:
        n_pairs = diff = split = 0
        gaps = []
        for r in report:
            i = np.where(r["mutual_sim"] >= tau)[0]
            j = r["partner"][i]
            keep = i < j
            i, j = i[keep], j[keep]
            n_pairs += len(i)
            diff += int((r["names"][i, 0] != r["names"][j, 0]).sum())
            hi_i = r["scores"][i, 0] >= 0.525
            hi_j = r["scores"][j, 0] >= 0.525
            split += int((hi_i != hi_j).sum())
            gaps.append(np.abs(r["scores"][i, 0] - r["scores"][j, 0]))
        gap = np.concatenate(gaps) if gaps else np.array([np.nan])
        print(f"{tau:5.2f} {n_pairs:7d} {diff / max(n_pairs, 1):22.1%} "
              f"{split / max(n_pairs, 1):14.1%} {gap.mean():16.3f}")

    # ------------------------------------------------------------------
    # Idea A. Precompute, per tau, the shared score matrices.
    # ------------------------------------------------------------------
    print("\n== Idea A. Group lookalike queries and share one answer ==")
    print("Threshold for each row is chosen on seeds 0-4. "
          "The score next to it is seeds 100-104, which the threshold did not see.")
    print(f"{'grouping':<12} {'tau':>5} {'thr':>6} {'tune':>7} {'report':>14} "
          f"{'known':>14} {'new':>14} {'val linked':>10} {'test linked':>11} {'purity':>7}")

    def prepare_grouped(run, tau, how):
        if how == "mutual":
            member_lists = groups_from_mutual(run["mutual_sim"], run["partner"], tau)
        else:
            labels = component_labels(Z[run["query"]], run["species"], tau, MAX_COMPONENT)
            member_lists = groups_from_components(labels)
        if not member_lists:
            return run["names"], run["scores"], run["names"], run["scores"], 0, np.nan
        pooled_rank = pool_scores(run["rank"], member_lists)
        # Rebuild a rank-shaped dict for pack().
        shaped = {}
        for sp, block in run["rank"].items():
            shaped[sp] = {"q": block["q"], "animals": block["animals"], "best": pooled_rank[sp]}
        pooled_names, pooled_scores, _ = pack(shaped)
        linked = np.zeros(len(run["truth"]), dtype=bool)
        same = []
        for members in member_lists:
            linked[members] = True
            raw = run["raw_id"][members]
            # A group is pure when every photo is the same animal.
            same.append(len(set(raw)) == 1)
        return (run["names"], run["scores"], pooled_names, pooled_scores,
                linked.mean(), float(np.mean(same)))

    cache = {}
    for how in ("mutual", "component"):
        for tau in TAUS:
            cache[(how, tau)] = [prepare_grouped(r, tau, how) for r in runs]

    def grouped_maps(how, tau, mode, threshold, which):
        """mode 'share' uses the pooled ranking for every grouped photo.
        mode 'rescue' uses it only when the photo's own best score is below
        the threshold.
        """
        out, known, new = [], [], []
        seed_set = TUNE_SEEDS if which == "tune" else REPORT_SEEDS
        for run, prepared in zip(runs, cache[(how, tau)]):
            if run["seed"] not in seed_set:
                continue
            own_names, own_scores, pool_names, pool_scores, _, _ = prepared
            if mode == "share":
                guesses = guesses_for(pool_names, pool_scores, threshold)
            else:
                guesses = apply_pool_rescue(own_names, own_scores, pool_names, pool_scores, threshold)
            pts = map_at_5(guesses, run["truth"])
            out.append(weighted(pts, run["species"]))
            is_new = run["truth"] == NEW
            known.append(pts[~is_new].mean())
            new.append(pts[is_new].mean())
        return out, known, new

    best_row = None
    for how, mode in (("mutual", "rescue"), ("mutual", "share"),
                      ("component", "rescue"), ("component", "share")):
        for tau in TAUS:
            curve = []
            for t in THRESHOLDS:
                vals, _, _ = grouped_maps(how, tau, mode, t, "tune")
                curve.append(np.mean(vals))
            t_star = float(THRESHOLDS[int(np.argmax(curve))])
            tune_map = float(np.max(curve))
            report_vals, known_vals, new_vals = grouped_maps(how, tau, mode, t_star, "report")
            # Link rate and purity do not depend on rescue vs share.
            prepared_report = [p for run, p in zip(runs, cache[(how, tau)]) if run["seed"] in REPORT_SEEDS]
            val_linked = np.mean([p[4] for p in prepared_report])
            purity = np.nanmean([p[5] for p in prepared_report])
            if how == "mutual":
                test_linked = float((test_mutual >= tau).mean())
            else:
                test_labels = component_labels(Z_test, test_species, tau, MAX_COMPONENT)
                uniq, counts = np.unique(test_labels, return_counts=True)
                test_linked = float(np.isin(test_labels, uniq[counts >= 2]).mean())
            label = f"{how}/{mode}"
            print(f"{label:<12} {tau:5.2f} {t_star:6.3f} {tune_map:7.3f} "
                  f"{mean_std(report_vals):>14} {mean_std(known_vals):>14} {mean_std(new_vals):>14} "
                  f"{val_linked:10.1%} {test_linked:11.1%} {purity:7.1%}")
            key = (tune_map, how, mode, tau, t_star, report_vals)
            if best_row is None or tune_map > best_row[0]:
                best_row = key

    _, how, mode, tau, t_star, report_vals = best_row
    base = np.array(retuned)
    delta = np.array(report_vals) - base
    print(f"\nBest grouping by the tuning seeds: {how}/{mode} at tau {tau:.2f}, "
          f"threshold {t_star:.3f}.")
    print(f"Report seeds, versus retuned v1: {delta.mean():+.3f} ± {delta.std(ddof=1):.3f}")
    print(f"Retuned v1 on the same seeds: known {mean_std(known_rt)}, new {mean_std(new_rt)}.")

    # ------------------------------------------------------------------
    # Idea B. A typical photo, then the same nearest-neighbour rule.
    # ------------------------------------------------------------------
    print("\n== Idea B. Subtract a typical photo, then match as in v1 ==")
    print("per-species. 'gallery' is allowed today. 'both' also uses the unlabelled queries.")
    configs = [("mean", "gallery"), ("mean", "both"), ("whiten", "gallery"), ("whiten", "both")]
    print(f"{'transform':<22} {'thr':>6} {'tune':>7} {'report':>14} {'vs retuned v1':>14}")
    for kind, fit in configs:
        packed = []
        for run in runs:
            gZ, qZ = transform(Z[run["gallery"]], Z[run["query"]],
                               species[run["gallery"]], run["species"], fit, kind)
            rank = rankings(qZ, run["species"], gZ, ids[run["gallery"]], species[run["gallery"]])
            names, scores, _ = pack(rank)
            packed.append((names, scores))
        curve = []
        for t in THRESHOLDS:
            vals = []
            for run, (names, scores) in zip(runs, packed):
                if run["seed"] not in TUNE_SEEDS:
                    continue
                pts = map_at_5(guesses_for(names, scores, t), run["truth"])
                vals.append(weighted(pts, run["species"]))
            curve.append(np.mean(vals))
        t_star = float(THRESHOLDS[int(np.argmax(curve))])
        report_vals = []
        for run, (names, scores) in zip(runs, packed):
            if run["seed"] not in REPORT_SEEDS:
                continue
            pts = map_at_5(guesses_for(names, scores, t_star), run["truth"])
            report_vals.append(weighted(pts, run["species"]))
        delta = np.array(report_vals) - base
        name = f"{kind}, fit on {fit}"
        print(f"{name:<22} {t_star:6.3f} {max(curve):7.3f} {mean_std(report_vals):>14} "
              f"{delta.mean():+.3f} ± {delta.std(ddof=1):.3f}")

    # What the chosen grouping would change on the real test. No labels, so no score.
    print("\n== On the real test, how many rows the best grouping would change ==")
    full_rank = rankings(Z_test, test_species, Z, ids, species)
    own_names, own_scores, _ = pack(full_rank)
    if how == "mutual":
        member_lists = groups_from_mutual(test_mutual, test_partner, tau)
    else:
        member_lists = groups_from_components(component_labels(Z_test, test_species, tau, MAX_COMPONENT))
    pooled_rank = pool_scores(full_rank, member_lists) if member_lists else {sp: full_rank[sp]["best"] for sp in full_rank}
    shaped = {sp: {"q": full_rank[sp]["q"], "animals": full_rank[sp]["animals"], "best": pooled_rank[sp]} for sp in full_rank}
    pooled_names, pooled_scores, _ = pack(shaped)
    if mode == "share":
        new_guesses = guesses_for(pooled_names, pooled_scores, t_star)
    else:
        new_guesses = apply_pool_rescue(own_names, own_scores, pooled_names, pooled_scores, t_star)
    same_threshold = guesses_for(own_names, own_scores, t_star)
    old_threshold = guesses_for(own_names, own_scores, 0.525)
    changed_same = sum(a != b for a, b in zip(same_threshold, new_guesses))
    changed_old = sum(a != b for a, b in zip(old_threshold, new_guesses))
    print(f"{how}/{mode}, tau {tau:.2f}: {len(member_lists)} groups.")
    print(f"{changed_same} of {len(test)} rows differ from v1 at the same threshold ({t_star:.3f}).")
    print(f"{changed_old} differ from v1 at its original threshold 0.525, "
          f"mostly because the threshold itself moved.")
    print("No test score is available for this change. It is not written to submissions/.")


if __name__ == "__main__":
    main()
