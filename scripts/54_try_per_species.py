"""Run from the repository root:  python3 scripts/54_try_per_species.py

Per-species ranking settings, plus the opposite-side projection for hyenas.

Photo score = (1-a)*cosine + a*LDA-cosine, then animal score = best photo,
then (1-w)*that + w*sqrt(MLP prob), and for hyenas optionally
(1-b)*photo score + b*cross-side-cosine before taking the best photo.
Choose (a, w, b) per species on seeds 0-2; report per species on 100-102.
Placement here is a plain threshold (tuned per species), so only ranking quality differs.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, time, itertools, warnings
import numpy as np
from scipy.linalg import eigh

warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, cosine, load_global_features, load_tables, unit_length
from reid.metrics import map_at_5
from reid.models import v2_lda
from reid.validation import make_split, near_duplicate_groups
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier

T0 = time.time()
train, _ = load_tables()
Z = unit_length(load_global_features(train.id)); ids = train.identity.to_numpy(); sp = train.species.to_numpy()
vp = train.viewpoint.fillna("(missing)").to_numpy()
SIDE = {"left": "L", "frontleft": "L", "backleft": "L", "right": "R", "frontright": "R", "backright": "R"}
side = np.array([SIDE.get(v, "") for v in vp])
groups = near_duplicate_groups(ids, Z)


def cross_side(gi, dims=32, pca_dim=256, shrink=0.1):
    pca = PCA(pca_dim, random_state=0).fit(Z[gi]); X = pca.transform(Z[gi])
    diffs, means = [], []
    rng = np.random.default_rng(0)
    for a in np.unique(ids[gi]):
        m = ids[gi] == a; means.append(X[m].mean(0))
        L, R = X[m & (side[gi] == "L")], X[m & (side[gi] == "R")]
        if len(L) and len(R):
            li = np.repeat(np.arange(len(L)), len(R)); ri = np.tile(np.arange(len(R)), len(L))
            if len(li) > 50:
                pick = rng.choice(len(li), 50, replace=False); li, ri = li[pick], ri[pick]
            diffs.append(L[li] - R[ri])
    D = np.vstack(diffs); Sw = D.T @ D / len(D); Sb = np.cov(np.vstack(means).T)
    Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    W = eigh(Sb, Sw)[1][:, ::-1][:, :dims]
    return lambda rows: unit_length((pca.transform(Z[rows]) @ W).astype(np.float32))


def prepare(seed):
    s = make_split(train, groups, seed, new_share={"hyena": .31, "leopard": .31})
    q, g = s.query, s.gallery
    proj = v2_lda.fit_projectors(Z[g], ids[g], sp[g], 512, 128)
    Pq, Pg = v2_lda.project(Z[q], sp[q], proj), v2_lda.project(Z[g], sp[g], proj)
    per = {}
    for k in ["hyena", "leopard"]:
        qi = np.flatnonzero(sp[q] == k)
        gl = np.flatnonzero(sp[g] == k); gl = gl[np.argsort(ids[g][gl], kind="stable")]; gi = g[gl]
        animals, starts = np.unique(ids[gi], return_index=True)
        pca = PCA(256, random_state=0).fit(Z[gi])
        with np.errstate(all="ignore"):
            mlp = MLPClassifier((1024,), alpha=1e-3, max_iter=300, random_state=0).fit(unit_length(pca.transform(Z[gi])), ids[gi])
            P = np.sqrt(mlp.predict_proba(unit_length(pca.transform(Z[q[qi]]))))
        d = dict(qi=qi, animals=animals, starts=starts, C0=cosine(Z[q[qi]], Z[gi]), C1=cosine(Pq[qi], Pg[gl]), P=P,
                 truth=s.truth[qi])
        if k == "hyena":
            f = cross_side(gi); d["CX"] = cosine(f(q[qi]), f(gi))
        per[k] = d
    print(f"  prepared seed {seed} [{time.time()-T0:.0f}s]", flush=True)
    return per


def species_map(d, a, w, b, t=None):
    photo = (1 - a) * d["C0"] + a * d["C1"]
    if b > 0:
        photo = (1 - b) * photo + b * d["CX"]
    S = (1 - w) * np.maximum.reduceat(photo, d["starts"], axis=1) + w * d["P"]
    top = np.argsort(-S, axis=1)[:, :5]; names = d["animals"][top]; conf = np.take_along_axis(S, top[:, :1], 1)[:, 0]
    def score(tt):
        g = [[NEW] + list(n[:4]) if c < tt else [n[0], NEW] + list(n[1:4]) for n, c in zip(names, conf)]
        return map_at_5(g, d["truth"]).mean()
    known = d["truth"] != NEW
    if t is None:
        return conf, score
    return score(t), np.mean(names[known, 0] == d["truth"][known])


tune = [prepare(s) for s in [0, 1, 2]]
report = [prepare(s) for s in [100, 101, 102]]
GRID = {"hyena": list(itertools.product([0.3, 0.5, 0.7], [0.0, 0.1, 0.2], [0.0, 0.2, 0.35, 0.5])),
        "leopard": list(itertools.product([0.3, 0.5, 0.7], [0.0, 0.1, 0.2], [0.0]))}
BASE = (0.5, 0.1, 0.0)  # v1.7's shared setting
for k in ["hyena", "leopard"]:
    def tuned(cfg):
        confs, scorers = zip(*[species_map(r[k], *cfg) for r in tune])
        ts = np.quantile(np.concatenate(confs), np.linspace(0.05, 0.95, 121))
        vals = [np.mean([f(t) for f in scorers]) for t in ts]; i = int(np.argmax(vals))
        return vals[i], ts[i]
    results = sorted(((tuned(c), c) for c in GRID[k]), key=lambda x: -x[0][0])
    base_t = tuned(BASE)[1]
    base_rep = [species_map(r[k], *BASE, t=base_t) for r in report]
    print(f"\n{k}: report seeds 100-102 (species MAP@5, known ranked 1st)")
    print(f"  v1.7 setting a=0.5 w=0.1 b=0     MAP {np.mean([x[0] for x in base_rep]):.3f}  known 1st {np.mean([x[1] for x in base_rep]):.1%}")
    for (tune_score, t), cfg in results[:4]:
        rep = [species_map(r[k], *cfg, t=t) for r in report]
        diff = np.array([x[0] for x in rep]) - np.array([x[0] for x in base_rep])
        print(f"  a={cfg[0]} w={cfg[1]} b={cfg[2]:<4}  tune {tune_score:.3f} | MAP {np.mean([x[0] for x in rep]):.3f}  "
              f"known 1st {np.mean([x[1] for x in rep]):.1%}  change {diff.mean():+.4f} (per seed {', '.join(f'{x:+.3f}' for x in diff)})")
print(f"[{time.time()-T0:.0f}s]")
