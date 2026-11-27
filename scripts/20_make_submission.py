"""Write and check Kaggle submission files. Nothing is uploaded.

Run from the repository root:

    python3 scripts/20_make_submission.py probe      # submission #1: new_individual everywhere
    python3 scripts/20_make_submission.py probe-hyena  # submission #8: new_individual for hyenas only (Q-12)
    python3 scripts/20_make_submission.py v1         # submission #2: v1 baseline
    python3 scripts/20_make_submission.py v1.4       # submission #3: learned new_individual rank
    python3 scripts/20_make_submission.py v1.5       # submission #4: v1.4 plus lined-up spot counts
    python3 scripts/20_make_submission.py v1.6       # submission #5: LDA-fused ranking + v1.5 placement
    python3 scripts/20_make_submission.py v1.7       # submission #6: + MLP blend, SIFT bonus, test twins
    python3 scripts/20_make_submission.py v1.8       # submission #7: + PLDA and filtered-spot placement inputs
    python3 scripts/20_make_submission.py v1.9       # submission #9: v1.8 trained on 40% / 24% new (D-034)
    python3 scripts/20_make_submission.py v2.0       # submission #10: Kaggle check of mixed training etc. (D-035)
    python3 scripts/20_make_submission.py v2 [--inliers PATH]    # exhaustive spots + shared query evidence
    python3 scripts/20_make_submission.py v2.1 [--inliers PATH]  # + pseudo-catalogue, MLP blend, cluster/side inputs
    python3 scripts/20_make_submission.py v2.2 [--inliers PATH]  # + learned candidate re-ranker (LightGBM)
    python3 scripts/20_make_submission.py v2.3 [--inliers PATH]  # v2.2 with 30 re-ranker candidates
    python3 scripts/20_make_submission.py v2.5 [--inliers PATH]  # second pseudo-catalogue pass
    python3 scripts/20_make_submission.py v2.6 [--inliers PATH]  # pairwise second-pass reranking
    python3 scripts/20_make_submission.py v2.7 [--inliers PATH] [--sift-dir PATH]  # + scratch novelty
    python3 scripts/20_make_submission.py v2.8 [--inliers PATH] [--sift-dir PATH]  # 80/20 blend of v2.7 and pairwise-aware placement
    python3 scripts/20_make_submission.py v2.9 [--inliers PATH] [--sift-dir PATH]  # v2.8 + reverse-neighbour re-ranker inputs
    python3 scripts/20_make_submission.py v2.13 [--inliers PATH] [--sift-dir PATH] # v2.12 + gallery-fitted WCA evidence
    python3 scripts/20_make_submission.py check submissions/<file>.csv

File names follow the git-tag convention (D-010): sub-NN-vX-YYYY-MM-DD.csv.
The date is the planned upload date; if you upload on another day, rename the
file and use that date in the tag (see PROJECT.md, "Submissions").
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import DATA_DIR, SiftStore, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import check_submission, read_submission, to_submission  # noqa: E402
from reid.keypoint_filter import FilteredCache, train_filter  # noqa: E402
from reid.models import v1_4_new_rank, v1_5, v1_7, v1_8, v1_knn, v2, v2_0, v2_lda  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

SUBMISSIONS = ROOT / "submissions"
PROBE_FILE = SUBMISSIONS / "sub-01-v0-2026-11-22.csv"
PROBE_HYENA_FILE = SUBMISSIONS / "sub-08-v0.1-2026-11-24.csv"
V1_FILE = SUBMISSIONS / "sub-02-v1-2026-11-22.csv"
V1_4_FILE = SUBMISSIONS / "sub-03-v1.4-2026-11-22.csv"
V1_5_FILE = SUBMISSIONS / "sub-04-v1.5-2026-11-23.csv"
V1_6_FILE = SUBMISSIONS / "sub-05-v1.6-2026-11-23.csv"
V1_7_FILE = SUBMISSIONS / "sub-06-v1.7-2026-11-24.csv"
V1_8_FILE = SUBMISSIONS / "sub-07-v1.8-2026-11-24.csv"
V1_9_FILE = SUBMISSIONS / "sub-09-v1.9-2026-11-25.csv"
V2_0_FILE = SUBMISSIONS / "sub-10-v2.0-2026-11-25.csv"
V2_FILE = SUBMISSIONS / "sub-08-v2-2026-11-24.csv"
V2_1_FILE = SUBMISSIONS / "sub-08-v2.1-2026-11-24.csv"
V2_2_FILE = SUBMISSIONS / "sub-09-v2.2-2026-11-25.csv"
V2_3_FILE = SUBMISSIONS / "sub-10-v2.3-2026-11-25.csv"
V2_4_FILE = SUBMISSIONS / "sub-11-v2.4-2026-11-25.csv"
V2_5_FILE = SUBMISSIONS / "sub-12-v2.5-2026-11-25.csv"
V2_6_FILE = SUBMISSIONS / "sub-13-v2.6-2026-11-26.csv"
V2_7_FILE = SUBMISSIONS / "sub-14-v2.7-2026-11-26.csv"
V2_8_FILE = SUBMISSIONS / "sub-16-v2.8-2026-11-26.csv"
V2_9_FILE = SUBMISSIONS / "sub-17-v2.9-2026-11-26.csv"
V2_10_FILE = SUBMISSIONS / "sub-18-v2.10-2026-11-26.csv"
V2_11_FILE = SUBMISSIONS / "sub-18-v2.11-2026-11-26.csv"
V2_12_FILE = SUBMISSIONS / "sub-18-v2.12-2026-11-27.csv"
V2_13_FILE = SUBMISSIONS / "sub-19-v2.13-2026-11-27.csv"
MODELS = ROOT / "models"
INLIERS = ROOT / "cache" / "sift_inliers_r0.8_t8.npy"   # written by: python3 -m reid.sift_allpairs
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
MEASURED_NEW_SHARE = {"hyena": 0.40, "leopard": 0.24}  # probe 2 (D-033)
TRAIN_SEEDS = [0, 1, 2, 3, 4]
V16_PCA, V16_LDA, V16_ALPHA = 512, 128, 0.5


def check(path: Path) -> bool:
    train, test = load_tables()
    errors, warnings = check_submission(read_submission(path), train, test)
    print(f"Checking {path.relative_to(ROOT)}")
    for e in errors:
        print("  ERROR:  ", e)
    for w in warnings:
        print("  warning:", w)
    print("  RESULT:", "OK to upload" if not errors else "DO NOT UPLOAD")
    return not errors


def make_probe() -> Path:
    SUBMISSIONS.mkdir(exist_ok=True)
    shutil.copyfile(DATA_DIR / "sample_submission.csv", PROBE_FILE)
    return PROBE_FILE


def make_probe_hyena() -> Path:
    """Second probe (Q-12): measures the share of new animals among hyenas.

    Hyena rows: new_individual (scores 1 if the hyena is new). Leopard rows: a placeholder
    label that is not a training identity, so it "simply never counts as correct" [PS p.10]
    and every leopard row scores 0. Public score = new hyenas / all public photos, so
    hyena new share ~ score / hyena share of test, and leopard new share follows from the
    first probe's 0.31113. The checker flags the placeholder as an unknown label; that is
    intended here.
    """
    SUBMISSIONS.mkdir(exist_ok=True)
    _, test = load_tables()
    labels = np.where(test.species.to_numpy() == "hyena", "new_individual", "probe_none")
    pd.DataFrame({"id": test.id, "predictions": labels}).to_csv(PROBE_HYENA_FILE, index=False)
    share = (test.species == "hyena").mean()
    print(f"probe-hyena: {len(test)} rows, hyena rows {share:.1%}. After upload: hyena new share "
          f"~ score / {share:.3f}; leopard new share ~ (0.31113 - score) / {1 - share:.3f}")
    return PROBE_HYENA_FILE


def make_v1(*, sift_dir: Path = DATA_DIR, models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    train, test = load_tables()
    raw = load_global_features(train.id)
    signature = training_signature("v1", train, raw, None, sift_dir)
    artifact = Path(models_dir) / "v1" / "models.pkl"
    bundle = load_fitted_bundle(artifact, signature, mode)
    if bundle is None:
        Ztr = unit_length(raw)
        bundle = dict(version="v1", training_signature=signature, gallery=Ztr, identities=train.identity.to_numpy(), species=train.species.to_numpy())
        save_fitted_bundle(artifact, bundle)
    if mode == "train":
        return None

    Zte = unit_length(load_global_features(test.id))
    guesses = v1_knn.predict(Zte, test.species.to_numpy(), bundle["gallery"], bundle["identities"],
                             bundle["species"])
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    to_submission(test.id, guesses).to_csv(V1_FILE, index=False)
    new_first = sum(g[0] == "new_individual" for g in guesses) / len(guesses)
    print(f"v1 (threshold {v1_knn.THRESHOLD}): new_individual ranked first for "
          f"{new_first:.1%} of test photos")
    return V1_FILE


def make_v1_4(*, sift_dir: Path = DATA_DIR, models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    train, test = load_tables()
    raw = load_global_features(train.id)
    Ztr = unit_length(raw)
    ids = train.identity.to_numpy()
    species = train.species.to_numpy()
    viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
    signature = training_signature("v1.4", train, raw, None, sift_dir)
    artifact = Path(models_dir) / "v1.4" / "models.pkl"
    bundle = load_fitted_bundle(artifact, signature, mode)
    if bundle is None:
        groups = near_duplicate_groups(ids, Ztr)

        training_features = []
        training_labels = []
        for seed in TRAIN_SEEDS:
            split = make_split(train, groups, seed, new_share=NEW_SHARE)
            names, scores = v1_knn.top_identities(
                Ztr[split.query], species[split.query], Ztr[split.gallery],
                ids[split.gallery], species[split.gallery],
            )
            counts = v1_4_new_rank.candidate_counts(names, ids[split.gallery])
            training_features.append(v1_4_new_rank.build_features(
                scores, counts, species[split.query], viewpoints[split.query]
            ))
            training_labels.append(v1_4_new_rank.training_labels(names, split.truth))

        model = v1_4_new_rank.fit(
            np.vstack(training_features), np.concatenate(training_labels)
        )
        bundle = dict(version="v1.4", training_signature=signature, placement=model)
        save_fitted_bundle(artifact, bundle)
    if mode == "train":
        return None
    model = bundle["placement"]

    Zte = unit_length(load_global_features(test.id))
    test_species = test.species.to_numpy()
    names, scores = v1_knn.top_identities(
        Zte, test_species, Ztr, ids, species
    )
    counts = v1_4_new_rank.candidate_counts(names, ids)
    test_viewpoints = test.viewpoint.fillna("(missing)").to_numpy()
    features = v1_4_new_rank.build_features(
        scores, counts, test_species, test_viewpoints
    )
    probabilities = v1_4_new_rank.class_probabilities(model, features)
    guesses = v1_4_new_rank.make_predictions(names, probabilities)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    to_submission(test.id, guesses).to_csv(V1_4_FILE, index=False)
    rank_share = np.bincount(
        v1_4_new_rank.choose_new_positions(probabilities) - 1, minlength=5
    ) / len(test)
    print("v1.4: new_individual rank shares: "
          + ", ".join(f"{i + 1}={share:.1%}" for i, share in enumerate(rank_share)))
    return V1_4_FILE


def make_v1_5(*, sift_dir: Path = DATA_DIR, models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    """Same training splits as v1.4. Spot counts are an extra input. See D-024."""
    train, test = load_tables()
    raw = load_global_features(train.id)
    Ztr = unit_length(raw)
    ids = train.identity.to_numpy()
    image_ids = train.id.to_numpy()
    species = train.species.to_numpy()
    viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
    train_spots = SiftStore("train", sift_dir)
    signature = training_signature("v1.5", train, raw, None, sift_dir)
    artifact = Path(models_dir) / "v1.5" / "models.pkl"
    bundle = load_fitted_bundle(artifact, signature, mode)
    if bundle is None:
        groups = near_duplicate_groups(ids, Ztr)

        training_features = []
        training_labels = []
        for seed in TRAIN_SEEDS:
            split = make_split(train, groups, seed, new_share=NEW_SHARE)
            names, features = v1_5.features_for(
                Ztr[split.query], species[split.query], viewpoints[split.query],
                image_ids[split.query],
                Ztr[split.gallery], ids[split.gallery], species[split.gallery],
                image_ids[split.gallery],
                train_spots, train_spots,
            )
            training_features.append(features)
            training_labels.append(v1_4_new_rank.training_labels(names, split.truth))
            print(f"v1.5: trained on seed {seed} ({len(split.query)} queries)", flush=True)

        model = v1_4_new_rank.fit(
            np.vstack(training_features), np.concatenate(training_labels)
        )
        bundle = dict(version="v1.5", training_signature=signature, placement=model)
        save_fitted_bundle(artifact, bundle)
    if mode == "train":
        return None
    model = bundle["placement"]

    Zte = unit_length(load_global_features(test.id))
    names, features = v1_5.features_for(
        Zte, test.species.to_numpy(), test.viewpoint.fillna("(missing)").to_numpy(),
        test.id.to_numpy(),
        Ztr, ids, species, image_ids,
        SiftStore("test", sift_dir), train_spots,
    )
    probabilities = v1_4_new_rank.class_probabilities(model, features)
    guesses = v1_4_new_rank.make_predictions(names, probabilities)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    to_submission(test.id, guesses).to_csv(V1_5_FILE, index=False)
    rank_share = np.bincount(
        v1_4_new_rank.choose_new_positions(probabilities) - 1, minlength=5
    ) / len(test)
    print("v1.5: new_individual rank shares: "
          + ", ".join(f"{i + 1}={share:.1%}" for i, share in enumerate(rank_share)))
    return V1_5_FILE


def _v2_names_scores_inliers(query_Z, query_species, query_ids, query_store,
                             gallery_Z, gallery_ids, gallery_species, gallery_image_ids,
                             gallery_store, projectors):
    """LDA-fused top-5 plus lined-up SIFT counts for the top 4 (v1.5-style)."""
    from reid.data import cosine as _cosine

    query_P = v2_lda.project(query_Z, query_species, projectors)
    gallery_P = v2_lda.project(gallery_Z, gallery_species, projectors)
    names, scores = v2_lda.fused_top_identities(
        query_Z, query_P, query_species,
        gallery_Z, gallery_P, gallery_ids, gallery_species,
        alpha=V16_ALPHA,
    )
    q_cache = v1_5._cache_for(query_store)
    g_cache = q_cache if query_store is gallery_store else v1_5._cache_for(gallery_store)
    inliers = np.zeros((len(query_Z), 4), dtype=np.float32)
    for sp in np.unique(query_species):
        q = np.where(query_species == sp)[0]
        g = np.where(gallery_species == sp)[0]
        S = (1.0 - V16_ALPHA) * _cosine(query_Z[q], gallery_Z[g])
        S = S + V16_ALPHA * _cosine(query_P[q], gallery_P[g])
        for local_i, qi in enumerate(q):
            q_xy, q_desc = q_cache.get(query_ids[qi])
            photo_sims = np.full(len(gallery_Z), -np.inf, dtype=np.float32)
            photo_sims[g] = S[local_i]
            for j in range(4):
                animal = names[qi, j]
                if animal is None:
                    continue
                idxs = np.flatnonzero(gallery_ids == animal)
                if not len(idxs):
                    continue
                sims = photo_sims[idxs]
                take = min(v1_5.N_PHOTOS, len(idxs))
                choice = np.argpartition(-sims, take - 1)[:take]
                best = 0
                for c in choice:
                    g_xy, g_desc = g_cache.get(gallery_image_ids[idxs[c]])
                    best = max(best, v1_5._match_inliers(q_xy, q_desc, g_xy, g_desc))
                inliers[qi, j] = best
    return names, scores, inliers


def make_v1_6(*, sift_dir: Path = DATA_DIR, models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    """PCA→LDA fused ranking (α=0.5) + v1.5-style placement with SIFT features.

    Validated in scripts/27_validate_v2_sift.py (~0.844 / 0.866 on D-021 folds).
    """
    train, test = load_tables()
    raw = load_global_features(train.id)
    Ztr = unit_length(raw)
    ids = train.identity.to_numpy()
    image_ids = train.id.to_numpy()
    species = train.species.to_numpy()
    viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
    train_spots = SiftStore("train", sift_dir)
    signature = training_signature("v1.6", train, raw, None, sift_dir)
    artifact = Path(models_dir) / "v1.6" / "models.pkl"
    bundle = load_fitted_bundle(artifact, signature, mode)
    if bundle is None:
        groups = near_duplicate_groups(ids, Ztr)

        training_features = []
        training_labels = []
        for seed in TRAIN_SEEDS:
            split = make_split(train, groups, seed, new_share=NEW_SHARE)
            q, g = split.query, split.gallery
            proj = v2_lda.fit_projectors(
                Ztr[g], ids[g], species[g], pca_dim=V16_PCA, lda_dim=V16_LDA,
            )
            names, scores, inliers = _v2_names_scores_inliers(
                Ztr[q], species[q], image_ids[q], train_spots,
                Ztr[g], ids[g], species[g], image_ids[g], train_spots, proj,
            )
            counts = v1_4_new_rank.candidate_counts(names, ids[g])
            training_features.append(v1_5.build_features(
                scores, counts, species[q], viewpoints[q], inliers,
            ))
            training_labels.append(v1_4_new_rank.training_labels(names, split.truth))
            print(f"v1.6: trained on seed {seed} ({len(q)} queries)", flush=True)

        model = v1_4_new_rank.fit(
            np.vstack(training_features), np.concatenate(training_labels)
        )

        projectors = v2_lda.fit_projectors(
            Ztr, ids, species, pca_dim=V16_PCA, lda_dim=V16_LDA,
        )
        bundle = dict(version="v1.6", training_signature=signature, placement=model, projectors=projectors)
        save_fitted_bundle(artifact, bundle)
    if mode == "train":
        return None
    model = bundle["placement"]
    projectors = bundle["projectors"]

    Zte = unit_length(load_global_features(test.id))
    test_species = test.species.to_numpy()
    names, scores, inliers = _v2_names_scores_inliers(
        Zte, test_species, test.id.to_numpy(), SiftStore("test", sift_dir),
        Ztr, ids, species, image_ids, train_spots, projectors,
    )
    counts = v1_4_new_rank.candidate_counts(names, ids)
    features = v1_5.build_features(
        scores, counts, test_species,
        test.viewpoint.fillna("(missing)").to_numpy(), inliers,
    )
    probabilities = v1_4_new_rank.class_probabilities(model, features)
    guesses = v1_4_new_rank.make_predictions(names, probabilities)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    to_submission(test.id, guesses).to_csv(V1_6_FILE, index=False)
    rank_share = np.bincount(
        v1_4_new_rank.choose_new_positions(probabilities) - 1, minlength=5
    ) / len(test)
    print(
        f"v1.6 (PCA{V16_PCA}/LDA{V16_LDA}/alpha={V16_ALPHA}+sift): new_individual rank shares: "
        + ", ".join(f"{i + 1}={share:.1%}" for i, share in enumerate(rank_share))
    )
    return V1_6_FILE


def make_v1_7(*, sift_dir: Path = DATA_DIR, models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    """v1.6 ranking + MLP blend + SIFT bonus; placement with spot counts and test twins.

    All model code is in src/reid/models/v1_7.py, the same code that
    scripts/32_validate_v1_7.py validates. See D-028 and D-029.
    """
    train, test = load_tables()
    raw = load_global_features(train.id)
    X = v1_7.prepare_descriptors(raw)
    ids = train.identity.to_numpy()
    image_ids = train.id.to_numpy()
    species = train.species.to_numpy()
    viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
    train_cache = v1_5._cache_for(SiftStore("train", sift_dir))
    signature = training_signature("v1.7", train, raw, None, sift_dir)
    artifact = Path(models_dir) / "v1.7" / "models.pkl"
    bundle = load_fitted_bundle(artifact, signature, mode)
    if bundle is None:
        groups = near_duplicate_groups(ids, unit_length(raw))

        features, labels = [], []
        for seed in v1_7.TRAIN_SEEDS:
            split = make_split(train, groups, seed, new_share=NEW_SHARE)
            q, g = split.query, split.gallery
            ranker = v1_7.Ranker().fit(X[g], ids[g], species[g])
            names, scores, inliers = ranker.rank(X[q], species[q], image_ids[q], train_cache,
                                                 image_ids[g], train_cache)
            features.append(v1_7.placement_features(names, scores, inliers, ids[g], species[q],
                                                    viewpoints[q], X[q]))
            labels.append(v1_4_new_rank.training_labels(names, split.truth))
            print(f"v1.7: trained on seed {seed} ({len(q)} queries)", flush=True)
        model = v1_7.fit_placement(np.vstack(features), np.concatenate(labels))
        ranker = v1_7.Ranker().fit(X, ids, species)
        bundle = dict(version="v1.7", training_signature=signature, placement=model, ranker=ranker)
        save_fitted_bundle(artifact, bundle)
    if mode == "train":
        return None
    model, ranker = bundle["placement"], bundle["ranker"]

    # The real catalogue is all of train; the query set is the whole test set.
    Xte = v1_7.prepare_descriptors(load_global_features(test.id))
    test_species = test.species.to_numpy()
    names, scores, inliers = ranker.rank(Xte, test_species, test.id.to_numpy(),
                                         v1_5._cache_for(SiftStore("test", sift_dir)), image_ids, train_cache)
    test_features = v1_7.placement_features(names, scores, inliers, ids, test_species,
                                            test.viewpoint.fillna("(missing)").to_numpy(), Xte)
    probabilities = v1_7.placement_probabilities(model, test_features)
    guesses = v1_4_new_rank.make_predictions(names, probabilities)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    to_submission(test.id, guesses).to_csv(V1_7_FILE, index=False)
    rank_share = np.bincount(v1_4_new_rank.choose_new_positions(probabilities) - 1, minlength=5) / len(test)
    print("v1.7: new_individual rank shares: "
          + ", ".join(f"{i + 1}={share:.1%}" for i, share in enumerate(rank_share)))
    return V1_7_FILE


def make_v1_8(new_share=None, out_file=None, *, version="v1.8", sift_dir: Path = DATA_DIR, models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    """v1.7's ranking; placement also gets PLDA scores and filtered spot counts; 10 training splits.

    Model code: src/reid/models/v1_8.py (validated by scripts/33_validate_v1_8.py). See D-031.
    """
    new_share = new_share or NEW_SHARE
    out_file = out_file or V1_8_FILE
    train, test = load_tables()
    raw = load_global_features(train.id)
    X = v1_7.prepare_descriptors(raw)
    ids = train.identity.to_numpy()
    image_ids = train.id.to_numpy()
    species = train.species.to_numpy()
    viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
    train_cache = v1_5._cache_for(SiftStore("train", sift_dir))
    signature = training_signature(version, train, raw, None, sift_dir, new_share=new_share)
    artifact = Path(models_dir) / version / "models.pkl"
    bundle = load_fitted_bundle(artifact, signature, mode)
    if bundle is None:
        from reid.plda import PLDA

        groups = near_duplicate_groups(ids, unit_length(raw))
        # The keypoint filter learns from catalogue (train) photos only.
        filter_model = train_filter(np.arange(len(train)), X, ids, species, groups, image_ids, train_cache)
        train_filtered = FilteredCache(filter_model, train_cache)
        print("v1.8: keypoint filter trained", flush=True)

        features, labels = [], []
        for seed in v1_8.TRAIN_SEEDS:
            split = make_split(train, groups, seed, new_share=new_share)
            q, g = split.query, split.gallery
            ranker = v1_7.Ranker().fit(X[g], ids[g], species[g])
            names, scores, inliers = ranker.rank(X[q], species[q], image_ids[q], train_cache,
                                                 image_ids[g], train_cache)
            features.append(v1_8.placement_features(ranker, names, scores, inliers, X[q], species[q],
                                                    viewpoints[q], image_ids[q], ids[g], viewpoints[g],
                                                    image_ids[g], train_filtered))
            labels.append(v1_4_new_rank.training_labels(names, split.truth))
            print(f"v1.8: trained on seed {seed} ({len(q)} queries)", flush=True)
        model = v1_7.fit_placement(np.vstack(features), np.concatenate(labels))
        ranker = v1_7.Ranker().fit(X, ids, species)
        ranker.fitted_plda = {
            sp: PLDA(pca_dim=v1_8.PLDA_DIM).fit(X[data["g"]], ids[data["g"]])
            for sp, data in ranker.per_species.items()
        }
        bundle = dict(version=version, training_signature=signature, placement=model, ranker=ranker, keypoint_filter=filter_model)
        save_fitted_bundle(artifact, bundle)
    if mode == "train":
        return None
    model, ranker = bundle["placement"], bundle["ranker"]
    filter_model = bundle["keypoint_filter"]
    train_filtered = FilteredCache(filter_model, train_cache)
    test_cache = v1_5._cache_for(SiftStore("test", sift_dir))

    # The real catalogue is all of train; the query set is the whole test set.
    Xte = v1_7.prepare_descriptors(load_global_features(test.id))
    test_species = test.species.to_numpy()
    names, scores, inliers = ranker.rank(Xte, test_species, test.id.to_numpy(), test_cache,
                                         image_ids, train_cache)

    class _Both:
        """Filtered keypoints for test photos (te_ ids) and train photos (tr_ ids)."""
        def __init__(self):
            self.test, self.train = FilteredCache(filter_model, test_cache), train_filtered

        def get(self, image_id):
            return (self.test if image_id.startswith("te_") else self.train).get(image_id)

    test_features = v1_8.placement_features(ranker, names, scores, inliers, Xte, test_species,
                                            test.viewpoint.fillna("(missing)").to_numpy(),
                                            test.id.to_numpy(), ids, viewpoints, image_ids, _Both())
    probabilities = v1_7.placement_probabilities(model, test_features)
    guesses = v1_4_new_rank.make_predictions(names, probabilities)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    to_submission(test.id, guesses).to_csv(out_file, index=False)
    rank_share = np.bincount(v1_4_new_rank.choose_new_positions(probabilities) - 1, minlength=5) / len(test)
    print(f"{out_file.name}: new_individual rank shares: "
          + ", ".join(f"{i + 1}={share:.1%}" for i, share in enumerate(rank_share)))
    return out_file


def make_v1_9(*, sift_dir: Path = DATA_DIR, models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    """v1.8 with placement trained on the measured per-species new shares (D-033, D-034)."""
    return make_v1_8(new_share=MEASURED_NEW_SHARE, out_file=V1_9_FILE, version="v1.9",
                     sift_dir=sift_dir, models_dir=models_dir, mode=mode)


def make_v2_0(*, sift_dir: Path = DATA_DIR, models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    """v2.0 ranker, placement, and filtered spot features."""
    from reid.plda import PLDA

    train, test = load_tables()
    Z_train = load_global_features(train.id)
    X = v1_7.prepare_descriptors(Z_train)
    ids = train.identity.to_numpy()
    image_ids = train.id.to_numpy()
    species = train.species.to_numpy()
    viewpoints = train.viewpoint.fillna("(missing)").to_numpy()
    signature = training_signature("v2.0", train, Z_train, None, sift_dir)
    artifact = Path(models_dir) / "v2.0" / "models.pkl"
    bundle = load_fitted_bundle(artifact, signature, mode)
    train_cache = v1_5._cache_for(SiftStore("train", sift_dir))
    if bundle is None:
        groupings = {tau: near_duplicate_groups(ids, unit_length(Z_train), tau) for tau in v2_0.TRAIN_GROUPINGS}
        filter_model = train_filter(np.arange(len(train)), X, ids, species, groupings[0.85], image_ids, train_cache)
        train_filtered = FilteredCache(filter_model, train_cache)
        print("v2.0: keypoint filter trained", flush=True)
        features, labels = [], []
        for tau in v2_0.TRAIN_GROUPINGS:
            for seed in v1_8.TRAIN_SEEDS:
                split = make_split(train, groupings[tau], seed, new_share=NEW_SHARE)
                q, g = split.query, split.gallery
                ranker = v1_7.Ranker().fit(X[g], ids[g], species[g])
                names, F = v2_0.rank_and_features(ranker, X[q], species[q], viewpoints[q], image_ids[q], train_cache,
                                                  ids[g], viewpoints[g], image_ids[g], train_cache, train_filtered)
                features.append(F)
                labels.append(v1_4_new_rank.training_labels(names, split.truth))
                print(f"v2.0: trained on groups {tau}, seed {seed} ({len(q)} queries)", flush=True)
        model = v1_7.fit_placement(np.vstack(features), np.concatenate(labels))
        ranker = v1_7.Ranker().fit(X, ids, species)
        ranker.fitted_plda = {
            sp: PLDA(pca_dim=v1_8.PLDA_DIM).fit(X[data["g"]], ids[data["g"]])
            for sp, data in ranker.per_species.items()
        }
        bundle = dict(version="v2.0", training_signature=signature, ranker=ranker,
                      placement=model, keypoint_filter=filter_model)
        save_fitted_bundle(artifact, bundle)
    if mode == "train":
        return None

    filter_model = bundle["keypoint_filter"]
    train_filtered = FilteredCache(filter_model, train_cache)
    test_cache = v1_5._cache_for(SiftStore("test", sift_dir))

    class _Both:
        def __init__(self):
            self.test, self.train = FilteredCache(filter_model, test_cache), train_filtered

        def get(self, image_id):
            return (self.test if image_id.startswith("te_") else self.train).get(image_id)

    Xte = v1_7.prepare_descriptors(load_global_features(test.id))
    names, F = v2_0.rank_and_features(bundle["ranker"], Xte, test.species.to_numpy(),
                                      test.viewpoint.fillna("(missing)").to_numpy(), test.id.to_numpy(),
                                      test_cache, ids, viewpoints, image_ids, train_cache, _Both())
    probabilities = v1_7.placement_probabilities(bundle["placement"], F)
    guesses = v1_4_new_rank.make_predictions(names, probabilities)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    to_submission(test.id, guesses).to_csv(V2_0_FILE, index=False)
    rank_share = np.bincount(v1_4_new_rank.choose_new_positions(probabilities) - 1, minlength=5) / len(test)
    print("v2.0: new_individual rank shares: "
          + ", ".join(f"{i + 1}={share:.1%}" for i, share in enumerate(rank_share)))
    return V2_0_FILE


def training_signature(version, train, raw, C, sift_dir, *, new_share=None):
    """Identity of the fitted code and training inputs, independent of test queries."""
    import hashlib
    from importlib.metadata import version as package_version

    digest = hashlib.sha256()
    add = digest.update
    add(version.encode())
    if new_share is not None:
        add(repr(sorted(new_share.items())).encode())
    for package in ("numpy", "scipy", "scikit-learn", "lightgbm", "pandas"):
        add(f"{package}={package_version(package)}\n".encode())
    add(repr((v2.TRAIN_SEEDS, v2.RANKER_SEEDS, v2.NEW_SHARE, v2.TRAIN_TAU)).encode())
    for relative in ("script", "models/v2.py", "models/v26_pairwise.py", "models/v27_novelty.py",
                     "models/v2_lda.py", "plda.py", "keypoint_filter.py", "validation.py",
                     "data.py", "models/v1_4_new_rank.py", "models/v1_7.py",
                     "models/v1_knn.py", "models/v1_5.py", "models/v1_8.py", "models/v2_0.py"):
        path = Path(__file__) if relative == "script" else Path(v2.__file__).parents[1] / relative
        add(path.read_text(encoding="utf-8").encode())
    n = len(train)
    add(train.to_csv(index=False, lineterminator="\n").encode())
    add(raw[:n].tobytes())
    if C is not None:
        add(C.dtype.str.encode())
        for start in range(0, n, 256):
            add(C[start:min(start + 256, n), :n].tobytes())
    needs_raw_sift = (version in ("v1.5", "v1.6", "v1.7", "v1.8", "v1.9", "v2.0")
                      or (C is not None and v2.SCRATCH_NOVELTY))
    if needs_raw_sift:
        store = SiftStore("train", sift_dir)
        for photo in train.id:
            for array in store.get(photo):
                add(repr((array.dtype.str, array.shape)).encode())
                add(array.tobytes())
    return digest.hexdigest()


def load_fitted_bundle(path, signature, mode):
    import pickle

    if mode == "train":
        return None
    if path.is_file():
        try:
            with path.open("rb") as file:
                bundle = pickle.load(file)
            if isinstance(bundle, dict) and bundle.get("training_signature") == signature:
                print(f"Using fitted models from {path}", flush=True)
                return bundle
        except (OSError, EOFError, pickle.UnpicklingError, ImportError, AttributeError) as error:
            if mode == "infer":
                raise ValueError(f"Could not load fitted models at {path}") from error
    if mode == "infer":
        raise ValueError(f"No compatible fitted model at {path}. Run with --mode train first.")
    if path.exists():
        print(f"Fitted model at {path} is from an older run or different inputs. Refitting.", flush=True)
    return None


def save_fitted_bundle(path, bundle):
    import pickle
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            pickle.dump(bundle, temporary, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    print(f"Saved fitted models to {path}", flush=True)


def make_v2(inliers: Path = INLIERS, version: str = "v2", sift_dir: Path = DATA_DIR,
            *, models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    """Fit and save when needed, or predict directly from a matching fitted bundle."""
    if mode not in ("auto", "train", "infer"):
        raise ValueError(f"Unknown model mode: {mode}")
    v2.set_version(version)
    v2._MEMO.clear()
    v2._OPENSET_CACHE.clear()
    out_file = {"v2": V2_FILE, "v2.1": V2_1_FILE, "v2.2": V2_2_FILE, "v2.3": V2_3_FILE,
                "v2.4": V2_4_FILE, "v2.5": V2_5_FILE, "v2.6": V2_6_FILE, "v2.7": V2_7_FILE, "v2.8": V2_8_FILE, "v2.9": V2_9_FILE, "v2.10": V2_10_FILE, "v2.11": V2_11_FILE, "v2.12": V2_12_FILE, "v2.13": V2_13_FILE}[version]
    train, test = load_tables()
    n = len(train)
    active_test = test.iloc[:0] if mode == "train" else test
    raw = load_global_features(pd.concat([train.id, active_test.id], ignore_index=True))
    Z = unit_length(raw)
    ids = np.r_[train.identity.to_numpy(), np.full(len(active_test), None, dtype=object)]
    species = np.r_[train.species.to_numpy(), active_test.species.to_numpy()]
    views = np.r_[train.viewpoint.fillna("(missing)").to_numpy(),
                  active_test.viewpoint.fillna("(missing)").to_numpy()]
    C = np.load(inliers, mmap_mode="r", allow_pickle=False)
    if mode == "train" and C.ndim == 2 and C.shape[0] == C.shape[1] and C.shape[0] >= n:
        C = C[:n, :n]
    if C.shape != (len(Z), len(Z)):
        raise ValueError(f"Expected an inlier matrix for {len(Z)} photos, got {C.shape}")
    if mode != "train" and v2.PAIRWISE and (not C[n:, :n].any() or not C[n:, n:].any()):
        raise ValueError(f"{version} submissions need the full SIFT cache, including test-image pairs")
    P = v2.Photos(Z, ids, species, views, C)
    q, g = np.arange(n, len(Z)), np.arange(n)
    signature = training_signature(version, train, raw, C, sift_dir)
    artifact = Path(models_dir) / version / "models.pkl"
    bundle = load_fitted_bundle(artifact, signature, mode)
    novelty = None
    if v2.SCRATCH_NOVELTY:
        from reid.models.v27_novelty import NoveltyFeatures

        keypoint_model = bundle["keypoint_filter"] if bundle is not None else None
        novelty = NoveltyFeatures(train, active_test, raw, Z, sift_dir, g, keypoint_model=keypoint_model)
    del raw

    if bundle is None:
        groups = near_duplicate_groups(ids[:n], Z[:n], v2.TRAIN_TAU)
        splits = []
        for seed in v2.TRAIN_SEEDS:
            split = make_split(train, groups, seed, new_share=v2.NEW_SHARE)
            splits.append((split.query, split.gallery, split.truth))
        print(f"{version}: fitting models on {len(splits)} splits", flush=True)
        bundle = dict(version=version, training_signature=signature)
        if version in v2.TWO_PASS_VERSIONS:
            models25 = v2.fit_v25(P, splits, novelty=novelty)
            bundle.update(two_pass=models25, ranker=models25["ranker"], placement=models25["placement"])
        elif version in ("v2.2", "v2.3", "v2.4"):
            bundle["ranker"], bundle["placement"] = v2.fit_v22(P, splits)
        else:
            features, labels = [], []
            for query, gallery, truth in splits:
                _, _, f, y = v2.run_split(P, query, gallery, truth)
                features.append(f)
                labels.append(y)
            bundle["placement"] = v2.fit_placement(np.vstack(features), np.concatenate(labels))
        v2._MEMO.clear()
        print(f"{version}: fitting deployment transforms on the training gallery", flush=True)
        bundle["catalogue"] = v2.fit_catalogue(P, g)
        if novelty is not None:
            bundle.update(keypoint_filter=novelty.keypoint_model, novelty_catalogue=novelty.fit_catalogue(g))
        save_fitted_bundle(artifact, bundle)

    if mode == "train":
        return None
    P.catalogue = bundle["catalogue"]
    if novelty is not None:
        novelty.catalogue = bundle["novelty_catalogue"]
    print(f"{version}: predicting {len(q)} test queries", flush=True)
    if version in v2.TWO_PASS_VERSIONS:
        guesses, probabilities = v2.predict_v25(P, q, g, bundle["two_pass"], novelty=novelty)
    elif version in ("v2.2", "v2.3", "v2.4"):
        guesses, probabilities = v2.predict_v22(P, q, g, bundle["ranker"], bundle["placement"])
    else:
        names, _, f, _ = v2.run_split(P, q, g)
        guesses, probabilities = v2.predict(bundle["placement"], names, f)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    to_submission(test.id, guesses).to_csv(out_file, index=False)
    rank_share = np.bincount(v1_4_new_rank.choose_new_positions(probabilities) - 1, minlength=5) / len(test)
    print(f"{version}: new_individual rank shares: "
          + ", ".join(f"{i + 1}={share:.1%}" for i, share in enumerate(rank_share)))
    (MODELS / version).mkdir(parents=True, exist_ok=True)
    np.save(MODELS / version / "test_new_probabilities.npy", probabilities)
    return out_file


MODEL_RUNNERS = {
    "v1": make_v1, "v1.4": make_v1_4, "v1.5": make_v1_5, "v1.6": make_v1_6,
    "v1.7": make_v1_7, "v1.8": make_v1_8, "v1.9": make_v1_9, "v2.0": make_v2_0,
}
INLIER_VERSIONS = ("v2", "v2.1", "v2.2", "v2.3", "v2.4", *v2.TWO_PASS_VERSIONS)
MODEL_VERSIONS = (*MODEL_RUNNERS, *INLIER_VERSIONS)


def make_model(version: str, *, inliers: Path = INLIERS, sift_dir: Path = DATA_DIR,
               models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    if mode not in ("auto", "train", "infer"):
        raise ValueError(f"Unknown model mode: {mode}")
    if version in INLIER_VERSIONS:
        return make_v2(inliers, version, sift_dir, models_dir=models_dir, mode=mode)
    return MODEL_RUNNERS[version](sift_dir=sift_dir, models_dir=models_dir, mode=mode)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("probe", "probe-hyena", *MODEL_VERSIONS, "check"))
    ap.add_argument("path", nargs="?")
    ap.add_argument("--inliers", type=Path, default=INLIERS)
    ap.add_argument("--sift-dir", type=Path, default=DATA_DIR, help="Folder for versions that use the raw SIFT files")
    ap.add_argument("--models-dir", type=Path, default=MODELS, help="Parent folder for model bundles")
    ap.add_argument("--mode", choices=("auto", "train", "infer"), default="auto",
                    help="Reuse or fit, fit only, or require a saved bundle")
    a = ap.parse_args()
    if a.mode != "auto" and a.what not in MODEL_VERSIONS:
        ap.error("--mode train/infer applies to model versions")
    if a.what == "check":
        ok = check(Path(a.path).resolve())
    elif a.what in MODEL_VERSIONS:
        path = make_model(a.what, inliers=a.inliers, sift_dir=a.sift_dir, models_dir=a.models_dir, mode=a.mode)
        ok = path is None or check(path)
    else:
        ok = check({"probe": make_probe, "probe-hyena": make_probe_hyena}[a.what]())
    sys.exit(0 if ok else 1)
