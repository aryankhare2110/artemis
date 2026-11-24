"""H1: multi-shot set scoring. Does pooling evidence over a query photo's occasion help?

Run from the repository root:  python3 scripts/60_try_multishot.py

Query photos of one species are grouped into occasions (connected components of the query-query
similarity graph above a cutoff). Each animal's score for a photo becomes a blend of the photo's
own v1.6 score and the occasion's pooled score (mean or max over members). Measured on known
queries that belong to an occasion of 2+ photos, plus overall MAP@5 with threshold placement.
Threshold tuned on seed 100, reported on 101 / 102, on both rulers (groups 0.85 and 0.72).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import warnings
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

warnings.filterwarnings("ignore")
from reid.data import NEW, cosine, load_global_features, load_tables, unit_length
from reid.metrics import map_at_5
from reid.models import v2_lda
from reid.validation import make_split, near_duplicate_groups
from sklearn.metrics import roc_auc_score

train, test = load_tables()
Z = unit_length(load_global_features(train.id)); ids = train.identity.to_numpy(); sp = train.species.to_numpy()
mix = test.species.value_counts(normalize=True).to_dict()
wavg = lambda p, s_: sum(mix[k] * p[s_ == k].mean() for k in mix)
place = lambda n, c, t: [[NEW] + list(a[:4]) if b < t else [a[0], NEW] + list(a[1:4]) for a, b in zip(n, c)]


def prepare(seed, groups):
    s = make_split(train, groups, seed, new_share={"hyena": .31, "leopard": .31})
    q, g = s.query, s.gallery
    proj = v2_lda.fit_projectors(Z[g], ids[g], sp[g], 512, 128)
    Pq, Pg = v2_lda.project(Z[q], sp[q], proj), v2_lda.project(Z[g], sp[g], proj)
    out = {}
    for k in ["hyena", "leopard"]:
        qi = np.flatnonzero(sp[q] == k)
        gl = np.flatnonzero(sp[g] == k); gl = gl[np.argsort(ids[g][gl], kind="stable")]; gi = g[gl]
        animals, starts = np.unique(ids[gi], return_index=True)
        A = np.maximum.reduceat(0.5 * cosine(Z[q[qi]], Z[gi]) + 0.5 * cosine(Pq[qi], Pg[gl]), starts, axis=1)
        QQ = 0.5 * cosine(Z[q[qi]], Z[q[qi]]) + 0.5 * cosine(Pq[qi], Pq[qi])
        out[k] = dict(qi=qi, animals=animals, A=A, QQ=QQ, truth=s.truth[qi])
    return s, out


def scores(d, cut, mode, w):
    if mode == "single":
        return d["A"], np.ones(len(d["A"]), bool)
    adj = csr_matrix(d["QQ"] >= cut); n, lab = connected_components(adj, directed=False)
    size = np.bincount(lab)[lab]
    pooled = np.zeros_like(d["A"])
    for c in np.unique(lab):
        m = lab == c
        pooled[m] = d["A"][m].mean(0) if mode == "mean" else d["A"][m].max(0)
    return (1 - w) * d["A"] + w * pooled, size >= 2


def rank(run, cut, mode, w):
    s, out = run; qs = sp[s.query]
    names = np.empty((len(qs), 5), dtype=object); conf = np.zeros(len(qs)); multi = np.zeros(len(qs), bool)
    for k, d in out.items():
        S, mm = scores(d, cut, mode, w)
        top = np.argsort(-S, axis=1)[:, :5]
        names[d["qi"]] = d["animals"][top]; conf[d["qi"]] = np.take_along_axis(S, top[:, :1], 1)[:, 0]; multi[d["qi"]] = mm
    return s, qs, names, conf, multi


for tau in (0.85, 0.72):
    groups = near_duplicate_groups(ids, Z, tau)
    runs = {sd: prepare(sd, groups) for sd in (100, 101, 102)}
    print(f"\nruler: groups at {tau}")
    for cut, mode, w in [(None, "single", 0)] + [(c, m, w) for c in (0.75, 0.85) for m in ("mean", "max") for w in (0.5, 1.0)]:
        s, qs, n, c, multi = rank(runs[100], cut, mode, w)
        ts = np.quantile(c, np.linspace(0.02, 0.98, 241))
        t = max(ts, key=lambda x: wavg(map_at_5(place(n, c, x), s.truth), qs))
        res = []
        for sd in (101, 102):
            s, qs, n, c, multi = rank(runs[sd], cut, mode, w)
            _, _, n0, _, multi0 = rank(runs[sd], 0.75 if cut is None else cut, "mean", 0)  # same occasion set for comparison
            known = s.truth != NEW; sel = known & multi0
            res.append((wavg(map_at_5(place(n, c, t), s.truth), qs), np.mean(n[sel, 0] == s.truth[sel]), sel.sum(), roc_auc_score(known, c)))
        label = "single photo (v1.6)" if mode == "single" else f"pool={mode} cut={cut} weight={w}"
        print(f"  {label:<34} MAP@5 {res[0][0]:.3f} / {res[1][0]:.3f}   known-in-occasion ranked 1st {res[0][1]:.1%} / {res[1][1]:.1%} "
              f"(n={res[0][2]}/{res[1][2]})   AUC {res[0][3]:.3f} / {res[1][3]:.3f}", flush=True)
