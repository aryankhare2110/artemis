"""Run from the repository root:  python3 scripts/52_v1_7_tweak_sweep.py

v1.8 candidate sweep on the D-021 folds (paired against v1.7).

Rows change one thing each. Every row is scored on the normal report splits AND on
"test-like" report splits, thinned so the twin rate matches the real test.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, SiftStore, cosine, load_global_features, load_tables, unit_length
from reid.metrics import map_at_5
from reid.models import v1_4_new_rank as nr, v1_5, v1_7
from reid.validation import make_split, near_duplicate_groups
from sklearn.ensemble import HistGradientBoostingClassifier

T0 = time.time()
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}
REPORT = [100, 101, 102, 103, 104]
TWIN_CUT = 0.85

train, test = load_tables()
TEST_MIX = test.species.value_counts(normalize=True).to_dict()
Z_raw = load_global_features(train.id); Z_plain = unit_length(Z_raw)
ids = train.identity.to_numpy(); species = train.species.to_numpy()
viewpoints = train.viewpoint.fillna("(missing)").to_numpy(); image_ids = train.id.to_numpy()
cache = v1_5._cache_for(SiftStore("train"))
groups = near_duplicate_groups(ids, Z_plain)

# twin rate on the real test (same definition as used below)
Zte = unit_length(load_global_features(test.id)); tsp = test.species.to_numpy()
QQt = cosine(Zte, Zte); np.fill_diagonal(QQt, -1); QQt[tsp[:, None] != tsp[None, :]] = -1
TEST_TWIN = float(np.mean(QQt.max(1) >= TWIN_CUT))
print(f"test twin rate (another test photo with cosine >= {TWIN_CUT}): {TEST_TWIN:.1%}", flush=True)

rng = np.random.default_rng(2026)
first_ids, second_ids = [], []
for spc in TEST_MIX:
    a = np.unique(ids[species == spc]); rng.shuffle(a); m = len(a) // 2
    first_ids.extend(a[:m]); second_ids.extend(a[m:])
HALVES = {"A": np.flatnonzero(np.isin(ids, first_ids)), "B": np.flatnonzero(np.isin(ids, second_ids))}
weighted = lambda pts, qs: sum(TEST_MIX[s] * pts[qs == s].mean() for s in TEST_MIX)

FITTED, RANKED = {}, {}


def ranked(half, seed, signed_sqrt):
    """split, query rows, gallery rows, ranker output (names, scores, inliers), descriptors used."""
    v1_7.SIGNED_SQRT = signed_sqrt
    X = v1_7.prepare_descriptors(Z_raw)
    key = (half, seed, signed_sqrt)
    if key not in FITTED:
        pool = HALVES[half]; ext = HALVES["B" if half == "A" else "A"]
        split = make_split(train.iloc[pool].reset_index(drop=True), groups[pool], seed, new_share=NEW_SHARE)
        q = pool[split.query]; g = np.concatenate((ext, pool[split.gallery]))
        r = v1_7.Ranker().fit(X[g], ids[g], species[g])
        RANKED[key] = (split, q, g, r.rank(X[q], species[q], image_ids[q], cache, image_ids[g], cache), X)
        FITTED[key] = True
        print(f"    ranked {key} [{time.time()-T0:.0f}s]", flush=True)
    return RANKED[key]


def thin_to_test_twin_rate(X_q, qs, seed):
    """Indices of a query subset whose twin rate matches the real test."""
    keep = np.ones(len(qs), bool); r = np.random.default_rng(seed)
    QQ = cosine(X_q, X_q); np.fill_diagonal(QQ, -1); QQ[qs[:, None] != qs[None, :]] = -1
    while True:
        sub = np.flatnonzero(keep)
        tw = (QQ[np.ix_(sub, sub)].max(1) >= TWIN_CUT)
        if tw.mean() <= TEST_TWIN:
            return sub
        keep[sub[r.choice(np.flatnonzero(tw))]] = False


def cluster_features(X_q, qs, names, scores, inliers):
    QQ = cosine(X_q, X_q); np.fill_diagonal(QQ, -1); QQ[qs[:, None] != qs[None, :]] = -1
    out = []
    for tau in (0.6, 0.7):
        N = QQ > tau
        same_top = names[:, 0][None, :] == names[:, 0][:, None]
        agree = N & same_top
        n_nb = N.sum(1); n_agree = agree.sum(1)
        sc_agree = np.where(agree, scores[:, 0][None, :], -1).max(1)
        inl_agree = np.where(agree, inliers[:, 0][None, :], 0).max(1)
        unfamiliar = (N & (scores[:, 0][None, :] < 0.5)).sum(1)
        out += [np.log1p(n_nb), np.log1p(n_agree), n_agree / (n_nb + 1), sc_agree, np.log1p(inl_agree), np.log1p(unfamiliar)]
    return np.column_stack(out).astype(np.float32)


def build(item, subset=None, cluster=False):
    split, q, g, (names, scores, inliers), X = item
    idx = np.arange(len(q)) if subset is None else subset
    qq = q[idx]; nm, sc, il = names[idx], scores[idx], inliers[idx]
    F = v1_7.placement_features(nm, sc, il, ids[g], species[qq], viewpoints[qq], X[qq])
    if cluster:
        F = np.column_stack([F, cluster_features(X[qq], species[qq], nm, sc, il)])
    return F, nm, split.truth[idx], species[qq]


def fit(F, y, sp_rows, kind):
    w = None
    if kind == "hyena-weighted":
        share = np.mean(sp_rows == "hyena")
        w = np.where(sp_rows == "hyena", TEST_MIX["hyena"] / share, TEST_MIX["leopard"] / (1 - share))
    if kind == "bagged":
        r = np.random.default_rng(0); ms = []
        for b in range(5):
            i = r.choice(len(y), len(y), replace=True)
            ms.append(HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                                     min_samples_leaf=40, l2_regularization=1.0, random_state=b).fit(F[i], y[i]))
        return ms
    return [HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
                                           l2_regularization=1.0, random_state=0).fit(F, y, sample_weight=w)]


def probs(models, F):
    P = np.zeros((len(F), nr.N_CLASSES))
    for m in models:
        P[:, m.classes_.astype(int)] += m.predict_proba(F) / len(models)
    return P


ROWS = {
    "v1.7": dict(),
    "+ cluster clues": dict(cluster=True),
    "+ bagged placement": dict(kind="bagged"),
    "+ hyena-weighted placement": dict(kind="hyena-weighted"),
    "+ test-like (thinned) training": dict(thin_train=True),
    "+ signed sqrt descriptor": dict(signed_sqrt=True),
    "+ 10 training splits": dict(n_train=10),
}
res = {}
for fold, (th, rh) in {"A→B": ("A", "B"), "B→A": ("B", "A")}.items():
    for row, c in ROWS.items():
        ss = c.get("signed_sqrt", False); cl = c.get("cluster", False)
        tune_items = [ranked(th, s, ss) for s in range(c.get("n_train", 5))]
        Fs, ys, sps = [], [], []
        for k, it in enumerate(tune_items):
            sub = thin_to_test_twin_rate(it[4][it[1]], species[it[1]], k) if c.get("thin_train") else None
            F, nm, truth, spr = build(it, sub, cl); Fs.append(F); ys.append(nr.training_labels(nm, truth)); sps.append(spr)
        models = fit(np.vstack(Fs), np.concatenate(ys), np.concatenate(sps), c.get("kind", "plain"))
        normal, testlike = [], []
        for s in REPORT:
            it = ranked(rh, s, ss)
            for store_, sub in [(normal, None), (testlike, thin_to_test_twin_rate(it[4][it[1]], species[it[1]], 1000 + s))]:
                F, nm, truth, spr = build(it, sub, cl)
                pts = map_at_5(nr.make_predictions(nm, probs(models, F)), truth)
                store_.append(weighted(pts, spr))
        res[(row, fold)] = (np.array(normal), np.array(testlike))
        print(f"  {row:<32} {fold}: normal {np.mean(normal):.3f}  test-like {np.mean(testlike):.3f}  [{time.time()-T0:.0f}s]", flush=True)

print("\n| Row | A→B normal | B→A normal | change (normal) | A→B test-like | B→A test-like | change (test-like) |")
print("|---|---:|---:|---:|---:|---:|---:|")
for row in ROWS:
    cells = []
    for k in (0, 1):
        vals = [res[(row, f)][k] for f in ("A→B", "B→A")]
        base = [res[("v1.7", f)][k] for f in ("A→B", "B→A")]
        d = [v - b for v, b in zip(vals, base)]
        cells += [f"{vals[0].mean():.3f}", f"{vals[1].mean():.3f}", " / ".join(f"{x.mean():+.3f}±{x.std(ddof=1):.3f}" for x in d)]
    print(f"| {row} | " + " | ".join(cells) + " |")
print(f"[{time.time()-T0:.0f}s]")
