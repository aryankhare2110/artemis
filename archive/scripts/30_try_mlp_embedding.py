"""Run from the repository root:  python3 scripts/30_try_mlp_embedding.py

Feasibility: MLP hidden layer as a learned descriptor, then kNN in that space.

Compared on the same splits with v1 (cosine) and v1.6's fused ranking.
Threshold tuned on seed 100, reported on 101 and 102.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, cosine, load_global_features, load_tables, unit_length
from reid.metrics import map_at_5
from reid.models import v2_lda
from reid.validation import make_split, near_duplicate_groups
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score

T0 = time.time()
train, test = load_tables()
Z = unit_length(load_global_features(train.id)); ids = train.identity.to_numpy(); sp = train.species.to_numpy()
groups = near_duplicate_groups(ids, Z)
mix = test.species.value_counts(normalize=True).to_dict()
w = lambda p, s_: sum(mix[k] * p[s_ == k].mean() for k in mix)
place = lambda n, c, t: [[NEW] + list(a[:4]) if b < t else [a[0], NEW] + list(a[1:4]) for a, b in zip(n, c)]


def prepare(seed):
    s = make_split(train, groups, seed, new_share={"hyena": .31, "leopard": .31})
    q, g = s.query, s.gallery
    proj = v2_lda.fit_projectors(Z[g], ids[g], sp[g], 512, 128)
    qP, gP = v2_lda.project(Z[q], sp[q], proj), v2_lda.project(Z[g], sp[g], proj)
    per = {}
    for k in ["hyena", "leopard"]:
        qi = np.flatnonzero(sp[q] == k)
        gi = np.flatnonzero(sp[g] == k); gi = gi[np.argsort(ids[g][gi], kind="stable")]
        animals, starts = np.unique(ids[g][gi], return_index=True)
        C0 = cosine(Z[q[qi]], Z[g[gi]]); C1 = cosine(qP[qi], gP[gi])
        embeds = {}
        for hidden in [512, 1024]:
            pca = PCA(256, random_state=0).fit(Z[g[gi]])
            Xg, Xq = unit_length(pca.transform(Z[g[gi]])), unit_length(pca.transform(Z[q[qi]]))
            with np.errstate(all="ignore"):
                mlp = MLPClassifier((hidden,), alpha=1e-3, max_iter=300, random_state=0).fit(Xg, ids[g[gi]])
                Hg = np.maximum(Xg @ mlp.coefs_[0] + mlp.intercepts_[0], 0)
                Hq = np.maximum(Xq @ mlp.coefs_[0] + mlp.intercepts_[0], 0)
            embeds[hidden] = cosine(unit_length(Hq.astype(np.float32)), unit_length(Hg.astype(np.float32)))
        per[k] = dict(qi=qi, animals=animals, starts=starts, C0=C0, C1=C1, H=embeds)
    print(f"  prepared seed {seed} [{time.time()-T0:.0f}s]", flush=True)
    return s, sp[q], per


def rank(run, photo_score):
    s, qs, per = run
    names = np.empty((len(qs), 5), dtype=object); conf = np.zeros(len(qs))
    for k, d in per.items():
        S = np.maximum.reduceat(photo_score(d), d["starts"], axis=1)
        top = np.argsort(-S, axis=1)[:, :5]
        names[d["qi"]] = d["animals"][top]; conf[d["qi"]] = np.take_along_axis(S, top[:, :1], 1)[:, 0]
    return names, conf


runs = {sd: prepare(sd) for sd in [100, 101, 102]}
VARIANTS = {
    "v1: cosine":                          lambda d: d["C0"],
    "v1.6: cosine + LDA (50/50)":          lambda d: 0.5 * d["C0"] + 0.5 * d["C1"],
    "MLP-hidden 512 kNN alone":            lambda d: d["H"][512],
    "MLP-hidden 1024 kNN alone":           lambda d: d["H"][1024],
    "cosine + MLP-hidden 1024 (50/50)":    lambda d: 0.5 * d["C0"] + 0.5 * d["H"][1024],
    "cosine + LDA + MLP-hidden (1/3 each)": lambda d: (d["C0"] + d["C1"] + d["H"][1024]) / 3,
    "v1.6 + MLP-hidden 1024 (0.75/0.25)":  lambda d: 0.75 * (0.5 * d["C0"] + 0.5 * d["C1"]) + 0.25 * d["H"][1024],
}
print("threshold tuned on seed 100, reported on 101 / 102")
for name, f in VARIANTS.items():
    s, qs, _ = runs[100]; n, c = rank(runs[100], f)
    ts = np.quantile(c, np.linspace(0.05, 0.95, 181))
    t = max(ts, key=lambda x: w(map_at_5(place(n, c, x), s.truth), qs))
    out = []
    for sd in [101, 102]:
        s, qs, _ = runs[sd]; n, c = rank(runs[sd], f); known = s.truth != NEW
        out.append((w(map_at_5(place(n, c, t), s.truth), qs), np.mean(n[known, 0] == s.truth[known]), roc_auc_score(known, c)))
    print(f"  {name:<40} MAP@5 {out[0][0]:.3f} / {out[1][0]:.3f}   known 1st {out[0][1]:.1%} / {out[1][1]:.1%}   AUC {out[0][2]:.3f} / {out[1][2]:.3f}", flush=True)
