"""RootSIFT + mutual-NN + OpenCV affine re-rank of v2's top 30 animals.

Run from the repository root:

    /usr/local/bin/python3 scripts/28_try_opencv_sift.py

For each pretend-test photo, take the 30 closest catalogue animals under the
v2 fused score. Match RootSIFT spots with a mutual nearest-neighbour ratio
test, then keep pairs that fit a 4-dof affine (cv2.estimateAffinePartial2D).
Queries with fewer than 50 keypoints keep the global ranking.

Reports (D-021, 31% new):
  1. whether the right animal has more inliers
  2. re-order by inliers (same v1.4 placement model)
  3. fuse cosine + γ log(1+inliers)
  4. only move an animal first when its inlier margin is large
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
from reid.models import v1_4_new_rank, v2_lda  # noqa: E402
from reid.sift_match import MIN_KEYPOINTS, RootSiftCache, inliers as count_inliers  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

PARTITION_SEED = 2026
TUNE_SEEDS = [0, 1, 2]
REPORT_SEEDS = [100, 101, 102]
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
PCA_DIM, LDA_DIM, ALPHA = 512, 128, 0.5
SHORTLIST = 30
N_PHOTOS = 2
GAMMAS = [0.0, 0.02, 0.04, 0.08, 0.12]
COND_MIN = 8
COND_RATIO = 2.0

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z = unit_length(load_global_features(train.id))
ids = train.identity.to_numpy()
species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
image_ids = train.id.to_numpy()
groups = near_duplicate_groups(ids, Z)
store = SiftStore("train")
cache = RootSiftCache(store)

rng = np.random.default_rng(PARTITION_SEED)
first_ids, second_ids = [], []
for sp in TEST_MIX:
    sid = np.unique(ids[species == sp])
    rng.shuffle(sid)
    mid = len(sid) // 2
    first_ids.extend(sid[:mid])
    second_ids.extend(sid[mid:])
first_half = np.flatnonzero(np.isin(ids, first_ids))
second_half = np.flatnonzero(np.isin(ids, second_ids))


def weighted(points, qs):
    return sum(TEST_MIX[sp] * points[qs == sp].mean() for sp in TEST_MIX)


print("Preloading train RootSIFT…", flush=True)
t_load = time.time()
for img in image_ids:
    cache.get(img)
print(f"  {len(image_ids)} photos in {time.time() - t_load:.0f}s", flush=True)


def match_shortlist(query_row, gallery_rows, animal_names, photo_sims):
    """Best affine-inlier count for each shortlisted animal."""
    q_id = image_ids[query_row]
    q_xy, q_desc = cache.get(q_id)
    out = np.zeros(len(animal_names), dtype=np.float32)
    if len(q_desc) < MIN_KEYPOINTS:
        return out
    for j, animal in enumerate(animal_names):
        if animal is None:
            continue
        idxs = np.flatnonzero(ids[gallery_rows] == animal)
        if not len(idxs):
            continue
        sims = photo_sims[idxs]
        take = min(N_PHOTOS, len(idxs))
        choice = np.argpartition(-sims, take - 1)[:take]
        best = 0
        for c in choice:
            g_xy, g_desc = cache.get(image_ids[gallery_rows[idxs[c]]])
            if len(g_desc) < MIN_KEYPOINTS:
                continue
            best = max(best, count_inliers(q_xy, q_desc, g_xy, g_desc))
        out[j] = best
    return out


def prepare(query_pool, external, seed):
    local = train.iloc[query_pool].reset_index(drop=True)
    split = make_split(local, groups[query_pool], seed, new_share=NEW_SHARE)
    q = query_pool[split.query]
    g = np.concatenate((external, query_pool[split.gallery]))
    projectors = v2_lda.fit_projectors(Z[g], ids[g], species[g], PCA_DIM, LDA_DIM)
    qP = v2_lda.project(Z[q], species[q], projectors)
    gP = v2_lda.project(Z[g], species[g], projectors)
    names, scores = v2_lda.fused_top_identities(
        Z[q], qP, species[q], Z[g], gP, ids[g], species[g],
        alpha=ALPHA, k=SHORTLIST,
    )
    kpts = np.array([cache.n_keypoints(image_ids[i]) for i in q], dtype=np.int32)
    inl = np.zeros((len(q), SHORTLIST), dtype=np.float32)
    t0 = time.time()
    for sp in np.unique(species[q]):
        qi = np.where(species[q] == sp)[0]
        gi = np.where(species[g] == sp)[0]
        S = (1 - ALPHA) * cosine(Z[q[qi]], Z[g[gi]]) + ALPHA * cosine(qP[qi], gP[gi])
        for local_i, global_i in enumerate(qi):
            photo_sims = np.full(len(g), -np.inf, dtype=np.float32)
            photo_sims[gi] = S[local_i]
            inl[global_i] = match_shortlist(q[global_i], g, names[global_i], photo_sims)
    return {
        "truth": split.truth,
        "raw_id": ids[q],
        "species": species[q],
        "viewpoints": viewpoints[q],
        "g_ids": ids[g],
        "names": names,
        "scores": scores,
        "inliers": inl,
        "kpts": kpts,
        "match_s": time.time() - t0,
        "n": len(q),
    }


def order_by(names, scores, key):
    rank = np.lexsort((-scores, -key))
    rows = np.arange(len(rank))[:, None]
    return names[rows, rank], scores[rows, rank], key[rows, rank]


def fused_key(run, gamma):
    return run["scores"] + gamma * np.log1p(run["inliers"])


def cond_key(run):
    """Keep cosine order unless another animal has a clear inlier lead."""
    names, scores, inl = run["names"], run["scores"], run["inliers"]
    key = scores.copy()
    for i in range(len(names)):
        if run["kpts"][i] < MIN_KEYPOINTS:
            continue
        j = int(np.argmax(inl[i]))
        lead = float(inl[i, j])
        base = float(inl[i, 0])
        if j > 0 and lead >= COND_MIN and lead >= COND_RATIO * max(base, 1.0):
            # bump that animal above the rest; keep cosine elsewhere
            key[i, j] = float(scores[i].max()) + 1.0
    return key


def top5_features(names, scores, g_ids, query_species, viewpoints):
    n5, s5 = names[:, :5], scores[:, :5]
    counts = v1_4_new_rank.candidate_counts(n5, g_ids)
    feats = v1_4_new_rank.build_features(s5, counts, query_species, viewpoints)
    return n5, s5, feats


def fit_place(tune_runs, names_fn):
    feats, labels = [], []
    for run in tune_runs:
        names, scores, _ = names_fn(run)
        n5, s5, f = top5_features(
            names, scores, run["g_ids"], run["species"], run["viewpoints"],
        )
        feats.append(f)
        labels.append(v1_4_new_rank.training_labels(n5, run["truth"]))
    return v1_4_new_rank.fit(np.vstack(feats), np.concatenate(labels))


def eval_place(runs, model, names_fn):
    ws, ks, ns = [], [], []
    for run in runs:
        names, scores, _ = names_fn(run)
        n5, s5, f = top5_features(
            names, scores, run["g_ids"], run["species"], run["viewpoints"],
        )
        preds = v1_4_new_rank.make_predictions(
            n5, v1_4_new_rank.class_probabilities(model, f),
        )
        pts = map_at_5(preds, run["truth"])
        ws.append(weighted(pts, run["species"]))
        known = pts[run["truth"] != NEW]
        new = pts[run["truth"] == NEW]
        ks.append(known.mean() if len(known) else 0.0)
        ns.append(new.mean() if len(new) else 0.0)
    return float(np.mean(ws)), float(np.std(ws, ddof=1)), float(np.mean(ks)), float(np.mean(ns))


def diagnose(runs):
    true_in, wrong_in, in_list, used = [], [], [], []
    for run in runs:
        for i, truth in enumerate(run["raw_id"]):
            if run["truth"][i] == NEW:
                continue
            used.append(run["kpts"][i] >= MIN_KEYPOINTS)
            slot = np.where(run["names"][i] == truth)[0]
            if len(slot) == 0:
                in_list.append(0)
                continue
            in_list.append(1)
            others = run["inliers"][i].copy()
            others[slot[0]] = -1
            true_in.append(run["inliers"][i, slot[0]])
            wrong_in.append(others.max())
    true_in, wrong_in = np.asarray(true_in), np.asarray(wrong_in)
    print(
        f"  known queries with ≥{MIN_KEYPOINTS} kpts: {np.mean(used):.1%}; "
        f"right animal in top {SHORTLIST}: {np.mean(in_list):.1%}"
    )
    if len(true_in):
        print(
            f"  when it is: median inliers right {np.median(true_in):.0f}, "
            f"best wrong {np.median(wrong_in):.0f}; "
            f"right has strictly more: {(true_in > wrong_in).mean():.1%}"
        )


def identity_order(run):
    return run["names"], run["scores"], run["inliers"]


def reorder_inliers(run):
    key = run["inliers"].copy()
    key[run["kpts"] < MIN_KEYPOINTS] = run["scores"][run["kpts"] < MIN_KEYPOINTS]
    return order_by(run["names"], run["scores"], key)


def fused_order(run, gamma):
    return order_by(run["names"], run["scores"], fused_key(run, gamma))


def cond_order(run):
    return order_by(run["names"], run["scores"], cond_key(run))


folds = [("A→B", first_half, second_half), ("B→A", second_half, first_half)]
print(
    f"v2 shortlist {SHORTLIST}, {N_PHOTOS} photos/animal, "
    f"RootSIFT + mutual NN + affine RANSAC ({MIN_KEYPOINTS} kpt floor)."
)

for fold_name, tune_pool, report_pool in folds:
    print(f"\n=== {fold_name} ===", flush=True)
    tune, report = [], []
    for seed in TUNE_SEEDS:
        t0 = time.time()
        run = prepare(tune_pool, report_pool, seed)
        print(f"  tune seed {seed}: {run['n']} queries, match {run['match_s']:.0f}s, total {time.time()-t0:.0f}s", flush=True)
        tune.append(run)
    for seed in REPORT_SEEDS:
        t0 = time.time()
        run = prepare(report_pool, tune_pool, seed)
        print(f"  report seed {seed}: {run['n']} queries, match {run['match_s']:.0f}s, total {time.time()-t0:.0f}s", flush=True)
        report.append(run)

    print("Diagnostics on report seeds:")
    diagnose(report)

    print("| variant | MAP@5 | known | new | Δ vs v2 |")
    print("|---|---:|---:|---:|---:|")

    base_model = fit_place(tune, identity_order)
    base_m, base_s, base_k, base_n = eval_place(report, base_model, identity_order)
    print(f"| v2 + v1.4 (no SIFT reorder) | {base_m:.3f}±{base_s:.3f} | {base_k:.3f} | {base_n:.3f} | +0.000 |")

    variants = [
        ("inliers reorder", reorder_inliers),
        ("conditional inliers", cond_order),
    ]
    for gamma in GAMMAS[1:]:
        variants.append((f"fuse γ={gamma:.2f}", lambda run, g=gamma: fused_order(run, g)))

    for label, fn in variants:
        model = fit_place(tune, fn)
        m, s, k, n = eval_place(report, model, fn)
        print(f"| {label} | {m:.3f}±{s:.3f} | {k:.3f} | {n:.3f} | {m - base_m:+.3f} |")
        sys.stdout.flush()
