"""Loading the competition data (decision log D-002, D-016 in archive/notes/project_log.md).

Plain-language summary:
  * train.csv / test.csv are read as text; only empty cells count as missing.
  * The global descriptor of every image is looked up by id through
    miewid_ids.csv (never by row position).
  * SIFT keypoints are loaded per image on request, because loading all ~10,000
    images at once would use a lot of memory. The PDF says the SIFT data comes as
    .npz files; a downloaded .npz can also be auto-unzipped into a folder of
    .npy files with the same name. Both forms work here.

Only numpy and pandas are used. The training photos (train_images_*/) are never
read: the rules allow only the provided features.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "reid_student_data_main"
NEW = "new_individual"

_READ = dict(dtype=str, keep_default_na=False, na_values=[""])


def load_tables(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) tables."""
    train = pd.read_csv(data_dir / "train.csv", **_READ)
    test = pd.read_csv(data_dir / "test.csv", **_READ)
    return train, test


def load_global_features(ids, data_dir: Path = DATA_DIR) -> np.ndarray:
    """Return the 2,152-number descriptors for `ids`, in the same order as `ids`."""
    X = np.load(data_dir / "miewid_features.npy", allow_pickle=False)
    feat_ids = pd.read_csv(data_dir / "miewid_ids.csv", **_READ).id
    row_of = pd.Series(np.arange(len(feat_ids)), index=feat_ids)
    missing = pd.Index(ids).difference(row_of.index)
    if len(missing):
        raise KeyError(f"{len(missing)} ids have no global descriptor, e.g. {missing[:3].tolist()}")
    return X[row_of[list(ids)].to_numpy()]


def unit_length(X: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so a dot product is cosine similarity (D-003)."""
    X = X.astype(np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n == 0, 1, n)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between unit-length rows of a and b.

    numpy's Apple Accelerate backend on macOS prints false 'divide by zero /
    overflow' warnings for matmul; results were checked against float64 (max
    difference ~2e-6), so the warnings are silenced.
    """
    with np.errstate(all="ignore"):
        return a @ b.T


class SiftStore:
    """SIFT keypoints for one split ('train' or 'test').

    store.get("tr_00001") -> (xy, desc)
        xy   : (n, 2) float32, keypoint x, y in pixels of the cut-out
        desc : (n, 128) uint8, SIFT descriptor of each keypoint
    n is between 0 and 500.
    """

    def __init__(self, split: str, data_dir: Path = DATA_DIR):
        path = data_dir / f"sift_features_{split}.npz"
        if path.is_file():                       # real .npz archive (as in the PDF)
            self._npz = np.load(path, allow_pickle=False)
            self._dir = None
        elif path.is_dir():                      # auto-unzipped folder of .npy files
            self._npz = None
            self._dir = path
        else:
            raise FileNotFoundError(path)

    def _array(self, key: str) -> np.ndarray:
        if self._npz is not None:
            return self._npz[key]
        return np.load(self._dir / f"{key}.npy", allow_pickle=False)

    def get(self, image_id: str) -> tuple[np.ndarray, np.ndarray]:
        return self._array(f"{image_id}_xy"), self._array(f"{image_id}_desc")

    def keys(self) -> set[str]:
        if self._npz is not None:
            return set(self._npz.files)
        return {p.stem for p in self._dir.glob("*.npy")}
