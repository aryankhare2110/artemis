"""Exhaustive SIFT matching of every photo against every same-species photo (numpy only).

Classical keypoint matching, as allowed by the rules: RootSIFT descriptors, nearest-
neighbour matching with Lowe's ratio test and a mutual (cross) check, then RANSAC with
a 2-point similarity transform (rotation + uniform scale + shift). The score of a pair
is the number of RANSAC inliers ("lined-up spots").

Output: an int16 matrix over all 9,954 photos (train rows first, then test rows, in
train.csv / test.csv order), symmetrised by max. Different-species pairs stay 0.

Run from the repository root (uses all CPU cores):
    python3 -m reid.sift_allpairs            # with src/ on PYTHONPATH
Writes cache/sift_inliers_r0.8_t8.npy.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker process

import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from .data import SiftStore, load_tables

MAXK = 512
RATIO = 0.8
TOL = 8.0
N_HYP = 128
MIN_SCALE, MAX_SCALE = 0.33, 3.0
BATCH = 64

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "cache" / f"sift_inliers_r{RATIO}_t{TOL:g}.npy"

_DQ = _DG = _XY = _N = _SP = None


def _root_sift(d):
    x = d.astype(np.float32)
    x = x / np.maximum(x.sum(1, keepdims=True), 1e-12)
    x = np.sqrt(x)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def load_all():
    train, test = load_tables()
    ids = np.r_[train.id.to_numpy(), test.id.to_numpy()]
    species = np.r_[train.species.to_numpy(), test.species.to_numpy()]
    stores = {"train": SiftStore("train"), "test": SiftStore("test")}
    n = len(ids)
    desc = np.zeros((n, MAXK, 128), np.float32)
    xy = np.zeros((n, MAXK, 2), np.float32)
    cnt = np.zeros(n, np.int64)
    for i, img in enumerate(ids):
        p_xy, d = stores["train" if i < len(train) else "test"].get(img)
        k = min(len(d), MAXK)
        if k:
            desc[i, :k] = _root_sift(d[:k])
            xy[i, :k] = p_xy[:k]
        cnt[i] = k
    return ids, species, desc, xy, cnt


def match_one_to_many(qd, qxy, qn, gd, gxy, gn, rng):
    """qd (K,129) query-role descriptors, gd (B,K,129) gallery-role -> inlier counts (B,).

    The 129th column makes padded gallery keypoints score -10 against every real query
    keypoint, so no masking pass is needed (see _augment).
    """
    B = len(gd)
    kq = np.arange(MAXK)
    qmask = kq < qn
    sim = (gd.reshape(-1, gd.shape[-1]) @ qd.T).reshape(B, MAXK, MAXK)   # (B, Kg, Kq)
    nn_q = sim.argmax(1)                                                 # (B, Kq) best gallery kp
    v1 = np.take_along_axis(sim, nn_q[:, None, :], 1)[:, 0, :]
    nn_g = sim.argmax(2)                                                 # (B, Kg) best query kp
    np.put_along_axis(sim, nn_q[:, None, :], -4.0, 1)
    v1.6 = sim.max(1)
    d1 = np.maximum(2 - 2 * v1, 0)
    d2 = np.maximum(2 - 2 * v1.6, 0)
    mutual = np.take_along_axis(nn_g, nn_q, 1) == kq[None, :]
    M = (d1 < RATIO ** 2 * d2) & mutual & qmask[None, :] & (v1 > -2)
    out = np.zeros(B, np.int64)
    src_all = qxy[:, 0] + 1j * qxy[:, 1]
    for b in range(B):
        idx = np.flatnonzero(M[b])
        n = len(idx)
        if n < 4:
            continue
        src = src_all[idx]
        g = gxy[b, nn_q[b, idx]]
        dst = g[:, 0] + 1j * g[:, 1]
        pick = rng.integers(0, n, (N_HYP, 2))
        pick[:, 1] = np.where(pick[:, 1] == pick[:, 0], (pick[:, 1] + 1) % n, pick[:, 1])
        s0, s1 = src[pick[:, 0]], src[pick[:, 1]]
        t0, t1 = dst[pick[:, 0]], dst[pick[:, 1]]
        ds = s1 - s0
        ok = np.abs(ds) >= 1e-3
        a = np.where(ok, (t1 - t0) / np.where(ok, ds, 1), 0)
        ok &= (np.abs(a) > MIN_SCALE) & (np.abs(a) < MAX_SCALE)
        b0 = t0 - a * s0
        pred = a[:, None] * src[None, :] + b0[:, None]                 # (H, n)
        inl = (np.abs(pred - dst[None, :]) < TOL).sum(1) * ok
        out[b] = inl.max()
    return out


def _augment(D, N):
    """Query-role and gallery-role copies with one extra column (see match_one_to_many)."""
    valid = np.arange(MAXK)[None, :] < N[:, None]
    Dq = np.concatenate([D, valid[..., None].astype(np.float32)], axis=2)
    Dg = np.concatenate([D, np.where(valid, 0.0, -10.0)[..., None].astype(np.float32)], axis=2)
    return Dq, Dg


def _init(D, XY, N, SP):
    global _DQ, _DG, _XY, _N, _SP
    _DQ, _DG = _augment(D, N)
    _XY, _N, _SP = XY, N, SP


def _row(i):
    rng = np.random.default_rng(i)
    n = len(_SP)
    same = np.flatnonzero((_SP == _SP[i]) & (np.arange(n) > i))
    res = np.zeros(len(same), np.int16)
    for c in range(0, len(same), BATCH):
        j = same[c:c + BATCH]
        res[c:c + BATCH] = match_one_to_many(_DQ[i], _XY[i], _N[i], _DG[j], _XY[j], _N[j], rng)
    return i, same, res


def main(processes: int | None = None):
    t0 = time.time()
    ids, species, D, XY, N = load_all()
    print(f"loaded {len(ids)} photos [{time.time() - t0:.0f}s]", flush=True)
    n = len(ids)
    out = np.zeros((n, n), np.int16)
    order = np.argsort([-(species == species[i]).sum() + i for i in range(n)])  # long rows first
    _init(D, XY, N, species)          # built once; forked workers share it copy-on-write
    del D
    with mp.get_context("fork").Pool(processes or os.cpu_count()) as pool:
        for k, (i, same, res) in enumerate(pool.imap_unordered(_row, order, chunksize=4)):
            out[i, same] = res
            if k % 500 == 0:
                print(f"  {k}/{n} [{time.time() - t0:.0f}s]", flush=True)
    out = np.maximum(out, out.T)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT, out)
    print(f"wrote {OUT} [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
