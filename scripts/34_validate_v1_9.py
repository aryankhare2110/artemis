"""Leakage-free test-like validation for the v1.9 query-neighbour reranker.

Trains the v1.8 placement model and its keypoint filter on one animal half,
reports on the other, and uses the 0.72 near-duplicate ruler for report queries.
The report queries' labels are used only by MAP@5 after predictions are fixed.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, SiftStore, load_global_features, load_tables, unit_length  # noqa: E402
from reid.keypoint_filter import FilteredCache, train_filter  # noqa: E402
from reid.metrics import map_at_5  # noqa: E402
from reid.models import v1_4_new_rank, v1_5, v1_7, v1_8, v1_9  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

T0 = time.time()
RULER_TUNE, RULER_REPORT = 0.85, 0.72
TRAIN_SEEDS, REPORT_SEEDS = v1_8.TRAIN_SEEDS, [100, 101, 102, 103, 104]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}

train, test = load_tables()
test_mix = test.species.value_counts(normalize=True).to_dict()
Z = load_global_features(train.id)
X = v1_7.prepare_descriptors(Z)
ids, species = train.identity.to_numpy(), train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
image_ids = train.id.to_numpy()
cache = v1_5._cache_for(SiftStore("train"))
groups = {tau: near_duplicate_groups(ids, unit_length(Z), tau) for tau in (RULER_TUNE, RULER_REPORT)}

rng = np.random.default_rng(2026)
halves = {"A": [], "B": []}
for sp in test_mix:
    animals = np.unique(ids[species == sp])
    rng.shuffle(animals)
    mid = len(animals) // 2
    halves["A"].extend(animals[:mid])
    halves["B"].extend(animals[mid:])
HALVES = {k: np.flatnonzero(np.isin(ids, v)) for k, v in halves.items()}


def weighted(points, query_species):
    return sum(test_mix[sp] * points[query_species == sp].mean() for sp in test_mix)


def build_run(half, seed, tau, filtered_cache):
    pool = HALVES[half]
    external = HALVES["B" if half == "A" else "A"]
    split = make_split(train.iloc[pool].reset_index(drop=True), groups[tau][pool], seed,
                       new_share=NEW_SHARE)
    q = pool[split.query]
    g = np.concatenate((external, pool[split.gallery]))
    ranker = v1_7.Ranker().fit(X[g], ids[g], species[g])
    names, scores, inliers = ranker.rank(X[q], species[q], image_ids[q], cache, image_ids[g], cache)
    placement = v1_8.placement_features(
        ranker, names, scores, inliers, X[q], species[q], viewpoints[q], image_ids[q],
        ids[g], train.viewpoint.fillna("(missing)").to_numpy()[g], image_ids[g], filtered_cache)
    return split.truth, species[q], names, scores, inliers, X[q], placement


results = []
for tune_half, report_half in (("A", "B"), ("B", "A")):
    filter_model = train_filter(HALVES[tune_half], X, ids, species, groups[RULER_TUNE], image_ids, cache)
    filtered_cache = FilteredCache(filter_model, cache)
    tune = [build_run(tune_half, seed, RULER_TUNE, filtered_cache) for seed in TRAIN_SEEDS]
    placement_model = v1_7.fit_placement(
        np.vstack([r[6] for r in tune]),
        np.concatenate([v1_4_new_rank.training_labels(r[2], r[0]) for r in tune]))
    for seed in REPORT_SEEDS:
        truth, qs, names, scores, inliers, query_X, features = build_run(
            report_half, seed, RULER_REPORT, filtered_cache)
        probabilities = v1_7.placement_probabilities(placement_model, features)
        baseline = v1_4_new_rank.make_predictions(names, probabilities)
        reranked_names, reranked_scores, reranked_inliers = v1_9.rerank(
            query_X, qs, names, scores, inliers)
        candidate = v1_4_new_rank.make_predictions(reranked_names, probabilities)
        base_points = map_at_5(baseline, truth)
        cand_points = map_at_5(candidate, truth)
        results.append((tune_half + "→" + report_half, seed,
                        weighted(base_points, qs), weighted(cand_points, qs),
                        weighted(cand_points - base_points, qs),
                        (truth != NEW), base_points, cand_points))
        print(f"{tune_half}→{report_half} seed={seed}: base={weighted(base_points, qs):.4f} "
              f"v1.9={weighted(cand_points, qs):.4f} "
              f"delta={weighted(cand_points-base_points, qs):+.4f} [{time.time()-T0:.0f}s]",
              flush=True)

for fold in ("A→B", "B→A"):
    rows = [r for r in results if r[0] == fold]
    base = np.array([r[2] for r in rows]); cand = np.array([r[3] for r in rows])
    delta = np.array([r[4] for r in rows])
    print(f"SUMMARY {fold}: base={base.mean():.4f} v1.9={cand.mean():.4f} "
          f"paired_delta={delta.mean():+.4f}±{delta.std(ddof=1):.4f}", flush=True)
