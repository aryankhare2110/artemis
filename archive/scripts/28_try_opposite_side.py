"""Run from the repository root:  python3 scripts/28_try_opposite_side.py

Feasibility of idea 1: a projection learned only from same-animal OPPOSITE-side pairs.

Cross-side LDA: within-class scatter from (left - right) differences of the same animal,
between-class scatter from animal means. Fitted on gallery photos only.
Evaluated on the hard subset: known queries (left or right side) whose animal has NO
same-side photo in the gallery but does have an opposite-side photo.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, warnings
import numpy as np
from scipy.linalg import eigh

warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, cosine, load_global_features, load_tables, unit_length
from reid.models import v2_lda
from reid.validation import make_split, near_duplicate_groups
from sklearn.decomposition import PCA

train, _ = load_tables()
Z = unit_length(load_global_features(train.id)); ids = train.identity.to_numpy(); sp = train.species.to_numpy()
vp = train.viewpoint.fillna("(missing)").to_numpy()
SIDE = {"left": "L", "frontleft": "L", "backleft": "L", "right": "R", "frontright": "R", "backright": "R"}
side = np.array([SIDE.get(v, "") for v in vp])
groups = near_duplicate_groups(ids, Z)


def cross_side_projection(gi, dims, pca_dim=256, shrink=0.1):
    pca = PCA(pca_dim, random_state=0).fit(Z[gi])
    X = pca.transform(Z[gi])
    diffs, means = [], []
    for a in np.unique(ids[gi]):
        m = ids[gi] == a
        means.append(X[m].mean(0))
        L, R = X[m & (side[gi] == "L")], X[m & (side[gi] == "R")]
        if len(L) and len(R):
            # all left-right pairs (capped) of this animal
            li = np.repeat(np.arange(len(L)), len(R)); ri = np.tile(np.arange(len(R)), len(L))
            if len(li) > 50:
                pick = np.random.default_rng(0).choice(len(li), 50, replace=False); li, ri = li[pick], ri[pick]
            diffs.append(L[li] - R[ri])
    D = np.vstack(diffs); M = np.vstack(means)
    Sw = D.T @ D / len(D); Sb = np.cov(M.T)
    Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    vals, vecs = eigh(Sb, Sw)
    W = vecs[:, ::-1][:, :dims]
    return lambda rows: unit_length((pca.transform(Z[rows]) @ W).astype(np.float32)), len(D)


for seed in [100, 101, 102]:
    s = make_split(train, groups, seed, new_share={"hyena": .31, "leopard": .31})
    q, g = s.query, s.gallery
    proj = v2_lda.fit_projectors(Z[g], ids[g], sp[g], 512, 128)
    Pq, Pg = v2_lda.project(Z[q], sp[q], proj), v2_lda.project(Z[g], sp[g], proj)
    print(f"seed {seed}")
    for k in ["hyena", "leopard"]:
        qi = np.flatnonzero(sp[q] == k); gi_local = np.flatnonzero(sp[g] == k); gi = g[gi_local]
        animals = np.unique(ids[gi])
        # hard subset: known, has a side, and its animal has no same-side but some opposite-side gallery photo
        hard = []
        for j in qi:
            t = s.truth[j]; sd = side[q[j]]
            if t == NEW or not sd:
                continue
            gm = ids[gi] == t
            if not np.any(gm & (side[gi] == sd)) and np.any(gm & (side[gi] == ("R" if sd == "L" else "L"))):
                hard.append(j)
        hard = np.array(hard)
        if len(hard) < 5:
            print(f"  {k}: only {len(hard)} hard queries"); continue
        def rank_of_truth(S):
            best = np.full((len(hard), len(animals)), -np.inf)
            for c, a in enumerate(animals):
                best[:, c] = S[:, ids[gi] == a].max(1)
            order = np.argsort(-best, axis=1)
            return np.array([int(np.flatnonzero(animals[order[r]] == s.truth[h])[0]) + 1 for r, h in enumerate(hard)])
        S_cos = cosine(Z[q[hard]], Z[gi])
        S_v16 = 0.5 * S_cos + 0.5 * cosine(Pq[hard], Pg[gi_local])
        res = {"cosine (v1)": rank_of_truth(S_cos), "v1.6 (cosine + LDA)": rank_of_truth(S_v16)}
        for dims in [32, 64]:
            f, npairs = cross_side_projection(gi, dims)
            S_x = cosine(f(q[hard]), f(gi))
            res[f"cross-side projection {dims}d"] = rank_of_truth(S_x)
            res[f"v1.6 + cross-side {dims}d (50/50)"] = rank_of_truth(0.5 * S_v16 + 0.5 * S_x)
        print(f"  {k}: {len(hard)} hard queries (animal has only opposite-side photos), {npairs} left-right training pairs")
        for name, r in res.items():
            print(f"    {name:<34} right animal 1st {np.mean(r==1):5.1%}  top-5 {np.mean(r<=5):5.1%}  median rank {np.median(r):.0f}")
