"""Build Artemis's final model (v2.13) and the two baselines it is compared with. Nothing is uploaded.

    v1     Baseline            cosine nearest neighbours, fixed new_individual threshold
    v2.1   Evidence fusion     LDA + all-pairs SIFT + MLP + pseudo-catalogue, learned placement
    v2.13  Final model         LightGBM LambdaRank over v2.1's top 20, refined placement

Run from the repository root:

    python3 scripts/02_build_model.py v2.13 [--inliers PATH] [--sift-dir PATH] [--mode train|infer|auto]
    python3 scripts/02_build_model.py v2.1  [--inliers PATH] [--mode ...]
    python3 scripts/02_build_model.py v1    [--mode ...]
    python3 scripts/02_build_model.py check <file>.csv

--mode train fits and saves models/<version>/models.pkl, infer only loads it, auto loads or fits.
v2.1 and v2.13 need the all-pairs SIFT matrix: python3 scripts/01_match_sift.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import DATA_DIR, SiftStore, load_global_features, load_tables, unit_length  # noqa: E402
from reid.metrics import check_submission, read_submission, to_submission  # noqa: E402
from reid.models import new_placement, knn_baseline, pipeline  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

SUBMISSIONS = ROOT / "outputs"   # new runs; the submitted file is submissions/v2.13.csv
V1_FILE = SUBMISSIONS / "v1.csv"
V2_1_FILE = SUBMISSIONS / "v2.1.csv"
V2_13_FILE = SUBMISSIONS / "v2.13.csv"
MODELS = ROOT / "models"
INLIERS = ROOT / "cache" / "sift_inliers_r0.8_t8.npy"   # written by: python3 scripts/01_match_sift.py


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
    guesses = knn_baseline.predict(Zte, test.species.to_numpy(), bundle["gallery"], bundle["identities"],
                             bundle["species"])
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    to_submission(test.id, guesses).to_csv(V1_FILE, index=False)
    new_first = sum(g[0] == "new_individual" for g in guesses) / len(guesses)
    print(f"v1 (threshold {knn_baseline.THRESHOLD}): new_individual ranked first for "
          f"{new_first:.1%} of test photos")
    return V1_FILE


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
    add(repr((pipeline.TRAIN_SEEDS, pipeline.RANKER_SEEDS, pipeline.NEW_SHARE, pipeline.TRAIN_TAU)).encode())
    for relative in ("script", "models/pipeline.py", "models/pairwise_ranker.py", "models/novelty_features.py",
                     "models/lda_projection.py", "plda.py", "keypoint_filter.py", "validation.py",
                     "data.py", "models/new_placement.py", "models/mlp_blend.py",
                     "models/knn_baseline.py", "models/spot_counts.py"):
        path = Path(__file__) if relative == "script" else Path(pipeline.__file__).parents[1] / relative
        add(path.read_text(encoding="utf-8").encode())
    n = len(train)
    add(train.to_csv(index=False, lineterminator="\n").encode())
    add(raw[:n].tobytes())
    if C is not None:
        add(C.dtype.str.encode())
        for start in range(0, n, 256):
            add(C[start:min(start + 256, n), :n].tobytes())
    needs_raw_sift = C is not None and pipeline.SCRATCH_NOVELTY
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


def make_v2(inliers: Path = INLIERS, version: str = "v2.13", sift_dir: Path = DATA_DIR,
            *, models_dir: Path = MODELS, mode: str = "auto") -> Path | None:
    """Fit and save when needed, or predict directly from a matching fitted bundle."""
    if mode not in ("auto", "train", "infer"):
        raise ValueError(f"Unknown model mode: {mode}")
    pipeline.set_version(version)
    pipeline._MEMO.clear()
    pipeline._OPENSET_CACHE.clear()
    out_file = {"v2.1": V2_1_FILE, "v2.13": V2_13_FILE}[version]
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
    if mode != "train" and pipeline.PAIRWISE and (not C[n:, :n].any() or not C[n:, n:].any()):
        raise ValueError(f"{version} submissions need the full SIFT cache, including test-image pairs")
    P = pipeline.Photos(Z, ids, species, views, C)
    q, g = np.arange(n, len(Z)), np.arange(n)
    signature = training_signature(version, train, raw, C, sift_dir)
    artifact = Path(models_dir) / version / "models.pkl"
    bundle = load_fitted_bundle(artifact, signature, mode)
    novelty = None
    if pipeline.SCRATCH_NOVELTY:
        from reid.models.novelty_features import NoveltyFeatures

        keypoint_model = bundle["keypoint_filter"] if bundle is not None else None
        novelty = NoveltyFeatures(train, active_test, raw, Z, sift_dir, g, keypoint_model=keypoint_model)
    del raw

    if bundle is None:
        groups = near_duplicate_groups(ids[:n], Z[:n], pipeline.TRAIN_TAU)
        splits = []
        for seed in pipeline.TRAIN_SEEDS:
            split = make_split(train, groups, seed, new_share=pipeline.NEW_SHARE)
            splits.append((split.query, split.gallery, split.truth))
        print(f"{version}: fitting models on {len(splits)} splits", flush=True)
        bundle = dict(version=version, training_signature=signature)
        if version in pipeline.TWO_PASS_VERSIONS:
            models25 = pipeline.fit_v25(P, splits, novelty=novelty)
            bundle.update(two_pass=models25, ranker=models25["ranker"], placement=models25["placement"])
        elif version in ("v2.2", "v2.3", "v2.4"):
            bundle["ranker"], bundle["placement"] = pipeline.fit_v22(P, splits)
        else:
            features, labels = [], []
            for query, gallery, truth in splits:
                _, _, f, y = pipeline.run_split(P, query, gallery, truth)
                features.append(f)
                labels.append(y)
            bundle["placement"] = pipeline.fit_placement(np.vstack(features), np.concatenate(labels))
        pipeline._MEMO.clear()
        print(f"{version}: fitting deployment transforms on the training gallery", flush=True)
        bundle["catalogue"] = pipeline.fit_catalogue(P, g)
        if novelty is not None:
            bundle.update(keypoint_filter=novelty.keypoint_model, novelty_catalogue=novelty.fit_catalogue(g))
        save_fitted_bundle(artifact, bundle)

    if mode == "train":
        return None
    P.catalogue = bundle["catalogue"]
    if novelty is not None:
        novelty.catalogue = bundle["novelty_catalogue"]
    print(f"{version}: predicting {len(q)} test queries", flush=True)
    if version in pipeline.TWO_PASS_VERSIONS:
        guesses, probabilities = pipeline.predict_v25(P, q, g, bundle["two_pass"], novelty=novelty)
    elif version in ("v2.2", "v2.3", "v2.4"):
        guesses, probabilities = pipeline.predict_v22(P, q, g, bundle["ranker"], bundle["placement"])
    else:
        names, _, f, _ = pipeline.run_split(P, q, g)
        guesses, probabilities = pipeline.predict(bundle["placement"], names, f)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    to_submission(test.id, guesses).to_csv(out_file, index=False)
    rank_share = np.bincount(new_placement.choose_new_positions(probabilities) - 1, minlength=5) / len(test)
    print(f"{version}: new_individual rank shares: "
          + ", ".join(f"{i + 1}={share:.1%}" for i, share in enumerate(rank_share)))
    (MODELS / version).mkdir(parents=True, exist_ok=True)
    np.save(MODELS / version / "test_new_probabilities.npy", probabilities)
    return out_file


MODEL_RUNNERS = {"v1": make_v1}
INLIER_VERSIONS = ("v2.1", "v2.13")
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
    ap.add_argument("what", choices=(*MODEL_VERSIONS, "check"))
    ap.add_argument("path", nargs="?")
    ap.add_argument("--inliers", type=Path, default=INLIERS)
    ap.add_argument("--sift-dir", type=Path, default=DATA_DIR, help="Folder with the raw SIFT files (v2.13)")
    ap.add_argument("--models-dir", type=Path, default=MODELS, help="Parent folder for model bundles")
    ap.add_argument("--mode", choices=("auto", "train", "infer"), default="auto",
                    help="Reuse or fit, fit only, or require a saved bundle")
    a = ap.parse_args()
    if a.what == "check":
        ok = check(Path(a.path).resolve())
    else:
        path = make_model(a.what, inliers=a.inliers, sift_dir=a.sift_dir, models_dir=a.models_dir, mode=a.mode)
        ok = path is None or check(path)
    sys.exit(0 if ok else 1)
