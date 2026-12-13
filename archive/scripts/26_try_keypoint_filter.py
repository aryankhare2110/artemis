"""Run from the repository root:  python3 scripts/26_try_keypoint_filter.py

Gate test: does a learned keypoint filter make SIFT matching much cleaner?

1. On catalogue (gallery) photos of split seed 100, match each photo against
   - its 2 closest same-animal photos from a DIFFERENT near-duplicate group (positives), and
   - its 2 most similar photos of DIFFERENT animals (negatives).
   Keypoints that are RANSAC inliers in a same-animal pair are "useful"; inliers in a
   different-animal pair, plus a sample of never-matched keypoints, are "not useful".
2. Train logistic regression and boosted trees on RootSIFT (128) + position features.
3. Exhaustive matching (every catalogue photo of the species) for hard known queries,
   A-type known queries and new animals, with all keypoints vs filtered keypoints.
Decision: big win only if hard-case top-5 rises a lot AND new animals' false matches drop.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, SiftStore, cosine, load_global_features, load_tables, unit_length
from reid.models import v1_knn
from reid.validation import make_split, near_duplicate_groups
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

T0 = time.time()
RATIO, TOL, ITERS = 0.75, 12.0, 40
train, _ = load_tables()
Z = unit_length(load_global_features(train.id)); ids = train.identity.to_numpy(); sp = train.species.to_numpy()
img = train.id.to_numpy(); groups = near_duplicate_groups(ids, Z)
store = SiftStore("train")
RAW = {}


def raw(i):
    if i not in RAW:
        xy, d = store.get(img[i]); RAW[i] = (xy.astype(np.float32), d.astype(np.float32))
    return RAW[i]


def match(q_xy, q_d, g_xy, g_d):
    """Ratio test + 2-point similarity RANSAC (same as v1_5). Returns count, query idx, gallery idx of inliers."""
    if len(q_d) < 2 or len(g_d) < 2:
        return 0, np.array([], int), np.array([], int)
    with np.errstate(all="ignore"):
        d2 = np.maximum((q_d * q_d).sum(1)[:, None] + (g_d * g_d).sum(1)[None, :] - 2 * q_d @ g_d.T, 0)
    part = np.argpartition(d2, 1, axis=1)[:, :2]; rows = np.arange(len(q_d))[:, None]
    near = np.take_along_axis(d2, part, 1); o = np.argsort(near, 1)
    nn = part[rows, o][:, 0]; d1 = near[rows, o][:, 0]; d2b = near[rows, o][:, 1]
    keep = np.flatnonzero((d2b > 1e-6) & (d1 < RATIO ** 2 * d2b))
    src, dst = q_xy[keep], g_xy[nn[keep]]
    n = len(src)
    if n < 4:
        return 0, np.array([], int), np.array([], int)
    rng = np.random.default_rng(0); best, best_mask = 0, None
    for _ in range(ITERS):
        i, j = rng.choice(n, 2, replace=False)
        vs, vd = src[j] - src[i], dst[j] - dst[i]
        ns, nd = np.hypot(*vs), np.hypot(*vd)
        if ns < 1e-3 or nd < 1e-3:
            continue
        sc = nd / ns; ang = np.arctan2(vd[1], vd[0]) - np.arctan2(vs[1], vs[0])
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
        pred = sc * (src @ R.T) + (dst[i] - sc * (R @ src[i]))
        m = np.hypot(*(pred - dst).T) < TOL
        if m.sum() > best:
            best, best_mask = int(m.sum()), m
    if best_mask is None:
        return 0, np.array([], int), np.array([], int)
    return best, keep[best_mask], nn[keep][best_mask]


def kp_features(xy, d):
    r = d / (d.sum(1, keepdims=True) + 1e-7); r = np.sqrt(r)
    lo, hi = xy.min(0), xy.max(0); span = np.maximum(hi - lo, 1)
    nxy = (xy - lo) / span
    edge = np.minimum(nxy, 1 - nxy).min(1, keepdims=True)
    center = np.hypot(*(nxy - 0.5).T)[:, None]
    return np.hstack([r, nxy, edge, center, np.full((len(xy), 1), np.log1p(len(xy)))]).astype(np.float32)


s = make_split(train, groups, 100, new_share={"hyena": .31, "leopard": .31})
q, g = s.query, s.gallery
rng = np.random.default_rng(0)

# ---------- 1. collect labelled keypoints from gallery pairs ----------
Xs, ys = [], []
gal_sample = rng.choice(g, size=min(1400, len(g)), replace=False)
Sg = cosine(Z[gal_sample], Z[g])
for n_i, i in enumerate(gal_sample):
    same = (ids[g] == ids[i]) & (groups[g] != groups[i])
    diff = (ids[g] != ids[i]) & (sp[g] == sp[i])
    pos = g[same][np.argsort(-Sg[n_i, same])[:2]] if same.any() else []
    neg = g[diff][np.argsort(-Sg[n_i, diff])[:2]]
    xy_i, d_i = raw(i)
    if len(d_i) < 10:
        continue
    F = kp_features(xy_i, d_i)
    good, bad = set(), set()
    for j in pos:
        c, qi, _ = match(xy_i, d_i, *raw(j))
        if c >= 6: good.update(qi.tolist())
    for j in neg:
        c, qi, _ = match(xy_i, d_i, *raw(j))
        if c >= 4: bad.update(qi.tolist())
    bad -= good
    never = np.setdiff1d(np.arange(len(d_i)), list(good | bad))
    never = rng.choice(never, size=min(len(never), max(5, len(good))), replace=False) if len(never) else []
    for idx, lab in [(list(good), 1), (list(bad), 0), (list(never), 0)]:
        if len(idx):
            Xs.append(F[idx]); ys.append(np.full(len(idx), lab))
X = np.vstack(Xs); y = np.concatenate(ys)
print(f"keypoint training set: {len(y):,} keypoints, {y.mean():.1%} useful [{time.time()-T0:.0f}s]", flush=True)
perm = rng.permutation(len(y)); cut = int(0.8 * len(y)); tr, te = perm[:cut], perm[cut:]
models = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
    "boosted": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0),
}
for name, m in models.items():
    m.fit(X[tr], y[tr]); print(f"  {name}: held-out keypoint AUC {roc_auc_score(y[te], m.predict_proba(X[te])[:,1]):.3f}", flush=True)
filt = models["boosted"].fit(X, y)

FILTERED = {}


def filtered(i, keep_frac):
    key = (i, keep_frac)
    if key not in FILTERED:
        xy, d = raw(i)
        if len(d) < 10:
            FILTERED[key] = (xy, d)
        else:
            p = filt.predict_proba(kp_features(xy, d))[:, 1]
            k = max(10, int(len(d) * keep_frac)); top = np.argsort(-p)[:k]
            FILTERED[key] = (xy[top], d[top])
    return FILTERED[key]


# ---------- 2. exhaustive matching: all keypoints vs filtered ----------
names, sc = v1_knn.top_identities(Z[q], sp[q], Z[g], ids[g], sp[g], k=50)
rank = np.array([(list(n).index(t) + 1 if t in n else 99) for n, t in zip(names, s.truth)])
known = s.truth != NEW
cats = {"hard (cosine rank >= 6)": np.flatnonzero(known & (rank > 5)),
        "A (rank 1, cosine < 0.5)": np.flatnonzero(known & (rank == 1) & (sc[:, 0] < 0.5)),
        "new animal": np.flatnonzero(~known)}
VARIANTS = ["all keypoints", "filter keep 50%", "filter keep 30%"]
for cname, pool in cats.items():
    pick = rng.choice(pool, size=min(35, len(pool)), replace=False)
    stats = {v: dict(rank=[], true=[], wrong=[]) for v in VARIANTS}
    for qq in pick:
        qrow = q[qq]; gal = g[sp[g] == sp[qrow]]; t = s.truth[qq]
        for v in VARIANTS:
            qxy, qd = raw(qrow) if v == "all keypoints" else filtered(qrow, 0.5 if "50" in v else 0.3)
            best = {}
            for r in gal:
                gxy, gd = raw(r) if v == "all keypoints" else filtered(r, 0.5 if "50" in v else 0.3)
                c = match(qxy, qd, gxy, gd)[0]
                if c > best.get(ids[r], -1): best[ids[r]] = c
            order = sorted(best, key=lambda a: -best[a])
            stats[v]["wrong"].append(max(best[a] for a in best if a != t))
            if t != NEW:
                stats[v]["true"].append(best[t]); stats[v]["rank"].append(order.index(t) + 1)
    print(f"\n{cname} (n={len(pick)}) [{time.time()-T0:.0f}s]", flush=True)
    for v in VARIANTS:
        st = stats[v]; w = np.array(st["wrong"])
        if st["rank"]:
            r = np.array(st["rank"]); tt = np.array(st["true"])
            print(f"  {v:<16} SIFT rank of right animal: 1st {np.mean(r==1):4.0%}, top-5 {np.mean(r<=5):4.0%} | "
                  f"right animal median spots {np.median(tt):4.0f} vs best wrong {np.median(w):4.0f}", flush=True)
        else:
            print(f"  {v:<16} best WRONG animal: median spots {np.median(w):4.0f}, >=10: {np.mean(w>=10):4.0%}, >=15: {np.mean(w>=15):4.0%}", flush=True)
print(f"[{time.time()-T0:.0f}s]")
