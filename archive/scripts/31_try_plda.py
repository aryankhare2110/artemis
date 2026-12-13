"""Run from the repository root:  python3 scripts/31_try_plda.py

PLDA (two-covariance model) for open-set re-ID, on the old (0.85) and test-like (0.72) rulers.

x = mu + y_identity + e,  y ~ N(0, B),  e ~ N(0, W). Fitted per species on catalogue photos
(after PCA, then simultaneous diagonalisation so W = I and B = diag(psi)).
Score for query q vs an enrolled identity with n photos (mean m):
  LLR = log N(q; mu + n psi/(1+n psi) (m-mu), psi/(1+n psi) + 1) - log N(q; mu, psi + 1)
Variants: identity = animal; identity = (animal, side); per photo (n = 1, best photo per animal).
Threshold placement tuned on seed 100, reported on 101 / 102 for each ruler.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, time, warnings
import numpy as np
from scipy.linalg import eigh

warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, cosine, load_global_features, load_tables, unit_length
from reid.metrics import map_at_5
from reid.models import v2_lda
from reid.validation import make_split, near_duplicate_groups
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

T0 = time.time()
train, test = load_tables()
Z = unit_length(load_global_features(train.id)); ids = train.identity.to_numpy(); sp = train.species.to_numpy()
vp = train.viewpoint.fillna("(missing)").to_numpy()
SIDE = {"left": "L", "frontleft": "L", "backleft": "L", "right": "R", "frontright": "R", "backright": "R"}
side = np.array([SIDE.get(v, "O") for v in vp])
mix = test.species.value_counts(normalize=True).to_dict()
wavg = lambda p, s_: sum(mix[k] * p[s_ == k].mean() for k in mix)
place = lambda n, c, t: [[NEW] + list(a[:4]) if b < t else [a[0], NEW] + list(a[1:4]) for a, b in zip(n, c)]


class PLDA:
    def fit(self, X, y, pca_dim=150, shrink=0.05):
        self.pca = PCA(pca_dim, random_state=0).fit(X); P = self.pca.transform(X)
        self.mu = P.mean(0)
        classes = np.unique(y)
        means = np.vstack([P[y == c].mean(0) for c in classes])
        counts = np.array([(y == c).sum() for c in classes])
        R = P - means[np.searchsorted(classes, y)]
        W = R.T @ R / max(len(P) - len(classes), 1)
        multi = counts >= 2
        Bm = np.cov((means[multi] - self.mu).T)
        B = Bm - W * np.mean(1.0 / counts[multi])        # remove within-class noise from the spread of means
        d = len(W)
        W = (1 - shrink) * W + shrink * np.trace(W) / d * np.eye(d)
        vals, vecs = eigh(B, W)                           # vecs.T W vecs = I, vecs.T B vecs = diag(vals)
        self.T = vecs; self.psi = np.maximum(vals, 1e-6)
        return self

    def transform(self, X):
        return (self.pca.transform(X) - self.mu) @ self.T

    def llr(self, Q, M, n):
        """Q: (nq, d) transformed queries; M: (nc, d) transformed identity means; n: (nc,) photo counts."""
        psi = self.psi[None, :]
        gain = (n[:, None] * psi) / (1 + n[:, None] * psi)            # (nc, d)
        mean_c = gain * M                                             # (nc, d)
        var_c = psi / (1 + n[:, None] * psi) + 1                       # (nc, d)
        var_0 = psi + 1                                               # (1, d)
        # log N(q; mean_c, var_c) - log N(q; 0, var_0), summed over dims
        const = -0.5 * (np.log(var_c).sum(1) - np.log(var_0).sum())   # (nc,)
        a = (Q ** 2) @ (1 / var_0 - 0).T * 0                          # placeholder, replaced below
        qq_c = (Q ** 2) @ (1 / var_c).T                               # sum q^2/var_c  (nq, nc)
        qm_c = Q @ (mean_c / var_c).T                                 # sum q*mean/var
        mm_c = ((mean_c ** 2) / var_c).sum(1)                         # (nc,)
        q0 = ((Q ** 2) / var_0).sum(1, keepdims=True)                 # (nq, 1)
        return const[None, :] - 0.5 * (qq_c - 2 * qm_c + mm_c[None, :]) + 0.5 * q0


def evaluate(tau):
    groups = near_duplicate_groups(ids, Z, tau)
    runs = {}
    for seed in [100, 101, 102]:
        s = make_split(train, groups, seed, new_share={"hyena": .31, "leopard": .31})
        q, g = s.query, s.gallery
        proj = v2_lda.fit_projectors(Z[g], ids[g], sp[g], 512, 128)
        Pq, Pg = v2_lda.project(Z[q], sp[q], proj), v2_lda.project(Z[g], sp[g], proj)
        out = {}
        for k in ["hyena", "leopard"]:
            qi = np.flatnonzero(sp[q] == k)
            gl = np.flatnonzero(sp[g] == k); gl = gl[np.argsort(ids[g][gl], kind="stable")]; gi = g[gl]
            animals, starts = np.unique(ids[gi], return_index=True)
            v16 = np.maximum.reduceat(0.5 * cosine(Z[q[qi]], Z[gi]) + 0.5 * cosine(Pq[qi], Pg[gl]), starts, axis=1)
            pl = PLDA().fit(Z[gi], ids[gi]); Tq, Tg = pl.transform(Z[q[qi]]), pl.transform(Z[gi])
            # (a) identity = animal
            M = np.vstack([Tg[ids[gi] == a].mean(0) for a in animals]); n = np.array([(ids[gi] == a).sum() for a in animals], float)
            ll_animal = pl.llr(Tq, M, n)
            # (b) identity = (animal, side); animal score = best of its sides
            keys = np.array([f"{a}|{s_}" for a, s_ in zip(ids[gi], side[gi])]); sub = np.unique(keys)
            Ms = np.vstack([Tg[keys == u].mean(0) for u in sub]); ns = np.array([(keys == u).sum() for u in sub], float)
            ll_sub = pl.llr(Tq, Ms, ns); owner = np.searchsorted(animals, [u.split("|")[0] for u in sub])
            ll_side = np.full((len(qi), len(animals)), -np.inf)
            for j, o in enumerate(owner):
                ll_side[:, o] = np.maximum(ll_side[:, o], ll_sub[:, j])
            # (c) per photo (n = 1), best photo per animal
            ll_photo = np.maximum.reduceat(pl.llr(Tq, Tg, np.ones(len(gi))), starts, axis=1)
            out[k] = dict(qi=qi, animals=animals, v16=v16, animal=ll_animal, side=ll_side, photo=ll_photo, truth=s.truth[qi])
        runs[seed] = (s, out)
    print(f"  prepared tau {tau} [{time.time()-T0:.0f}s]", flush=True)

    def rank(seed, fn):
        s, out = runs[seed]; qs = sp[s.query]
        names = np.empty((len(qs), 5), dtype=object); conf = np.zeros(len(qs))
        for k, d in out.items():
            S = fn(d); top = np.argsort(-S, axis=1)[:, :5]
            names[d["qi"]] = d["animals"][top]; conf[d["qi"]] = np.take_along_axis(S, top[:, :1], 1)[:, 0]
        return s, qs, names, conf

    def z(S):  # per-query standardisation, to mix scores on different scales
        return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)

    variants = {
        "v1.6 (cosine + LDA)": lambda d: d["v16"],
        "PLDA, identity = animal": lambda d: d["animal"],
        "PLDA, identity = animal+side": lambda d: d["side"],
        "PLDA, per photo (best photo)": lambda d: d["photo"],
        "v1.6 + 0.02 x PLDA per photo": lambda d: d["v16"] + 0.02 * np.tanh(d["photo"] / 20) * 20,
        "v1.6 + 0.005 x PLDA animal+side": lambda d: d["v16"] + 0.005 * np.clip(d["side"], -200, 200),
    }
    for name, fn in variants.items():
        s, qs, n, c = rank(100, fn)
        ts = np.quantile(c, np.linspace(0.02, 0.98, 241))
        t = max(ts, key=lambda x: wavg(map_at_5(place(n, c, x), s.truth), qs))
        res = []
        for sd in [101, 102]:
            s, qs, n, c = rank(sd, fn); known = s.truth != NEW
            res.append((wavg(map_at_5(place(n, c, t), s.truth), qs), np.mean(n[known, 0] == s.truth[known]), roc_auc_score(known, c)))
        print(f"    {name:<34} MAP@5 {res[0][0]:.3f} / {res[1][0]:.3f}  known 1st {res[0][1]:.1%} / {res[1][1]:.1%}  "
              f"new-vs-known AUC {res[0][2]:.3f} / {res[1][2]:.3f}", flush=True)


if __name__ == '__main__':
  for tau in [0.85, 0.72]:
    print(f"\nruler: groups at {tau}  ({'old' if tau == 0.85 else 'test-like, tracks Kaggle'})")
    evaluate(tau)
  print(f"[{time.time()-T0:.0f}s]")
