"""Run from the repository root:  python3 scripts/57_try_vlad.py

New method test: a VLAD descriptor built from SIFT, alone and mixed into v1.6's ranking.

Per split: k-means vocabulary (64 words) on RootSIFT keypoints of catalogue photos only,
VLAD with intra- and power-normalisation, PCA-whitening fitted on catalogue photos,
optional per-species LDA on top. Threshold tuned on seed 100, reported on 101 / 102.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, SiftStore, cosine, load_global_features, load_tables, unit_length
from reid.metrics import map_at_5
from reid.models import v2_lda
from reid.validation import make_split, near_duplicate_groups
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

T0 = time.time()
K = 64
train, test = load_tables()
Z = unit_length(load_global_features(train.id)); ids = train.identity.to_numpy(); sp = train.species.to_numpy()
img = train.id.to_numpy(); groups = near_duplicate_groups(ids, Z)
store = SiftStore("train")
mix = test.species.value_counts(normalize=True).to_dict()
w = lambda p, s_: sum(mix[k] * p[s_ == k].mean() for k in mix)
place = lambda n, c, t: [[NEW] + list(a[:4]) if b < t else [a[0], NEW] + list(a[1:4]) for a, b in zip(n, c)]

DESC = {}
for i in range(len(img)):
    _, d = store.get(img[i]); d = d.astype(np.float32)
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)) if len(d) else d.reshape(0, 128)
    DESC[i] = d
print(f"loaded RootSIFT for {len(DESC)} photos [{time.time()-T0:.0f}s]", flush=True)


def vlad_all(km):
    C = km.cluster_centers_.astype(np.float32); V = np.zeros((len(img), K * 128), np.float32)
    for i, d in DESC.items():
        if not len(d):
            continue
        a = km.predict(d)
        v = np.zeros((K, 128), np.float32)
        np.add.at(v, a, d - C[a])
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-7          # intra-normalisation
        v = v.ravel(); v = np.sign(v) * np.sqrt(np.abs(v))             # power normalisation
        V[i] = v / (np.linalg.norm(v) + 1e-7)
    return V


def prepare(seed):
    s = make_split(train, groups, seed, new_share={"hyena": .31, "leopard": .31})
    q, g = s.query, s.gallery
    rng = np.random.default_rng(seed)
    sample = np.vstack([DESC[i][rng.choice(len(DESC[i]), min(30, len(DESC[i])), replace=False)]
                        for i in rng.choice(g, 3000, replace=False) if len(DESC[i])])
    km = MiniBatchKMeans(K, batch_size=4096, n_init=3, random_state=0).fit(sample)
    V = vlad_all(km)
    pca = PCA(512, whiten=True, random_state=0).fit(V[g])
    Vp = unit_length(pca.transform(V).astype(np.float32))
    proj = v2_lda.fit_projectors(Vp[g], ids[g], sp[g], 256, 128)
    VL = v2_lda.project(Vp, sp, proj)
    projZ = v2_lda.fit_projectors(Z[g], ids[g], sp[g], 512, 128)
    ZL = v2_lda.project(Z, sp, projZ)
    print(f"  prepared seed {seed} [{time.time()-T0:.0f}s]", flush=True)
    return s, dict(Z=Z, ZL=ZL, V=Vp, VL=VL)


def rank(s, photo_fn):
    q, g = s.query, s.gallery; qs = sp[q]
    names = np.empty((len(q), 5), dtype=object); conf = np.zeros(len(q))
    for k in ["hyena", "leopard"]:
        qi = np.flatnonzero(qs == k); gi = g[sp[g] == k]; gi = gi[np.argsort(ids[gi], kind="stable")]
        animals, starts = np.unique(ids[gi], return_index=True)
        S = np.maximum.reduceat(photo_fn(q[qi], gi), starts, axis=1)
        top = np.argsort(-S, axis=1)[:, :5]
        names[qi] = animals[top]; conf[qi] = np.take_along_axis(S, top[:, :1], 1)[:, 0]
    return names, conf


runs = {sd: prepare(sd) for sd in [100, 101, 102]}
def C(F, a, b): return cosine(F[a], F[b])
VARIANTS = {
    "v1: cosine": lambda F, a, b: C(F["Z"], a, b),
    "v1.6: cosine + LDA": lambda F, a, b: 0.5 * C(F["Z"], a, b) + 0.5 * C(F["ZL"], a, b),
    "VLAD alone": lambda F, a, b: C(F["V"], a, b),
    "VLAD + LDA alone": lambda F, a, b: C(F["VL"], a, b),
    "v1.6 + 10% VLAD-LDA": lambda F, a, b: 0.9 * (0.5 * C(F["Z"], a, b) + 0.5 * C(F["ZL"], a, b)) + 0.1 * C(F["VL"], a, b),
    "v1.6 + 20% VLAD-LDA": lambda F, a, b: 0.8 * (0.5 * C(F["Z"], a, b) + 0.5 * C(F["ZL"], a, b)) + 0.2 * C(F["VL"], a, b),
    "v1.6 + 20% VLAD": lambda F, a, b: 0.8 * (0.5 * C(F["Z"], a, b) + 0.5 * C(F["ZL"], a, b)) + 0.2 * C(F["V"], a, b),
}
print("threshold tuned on seed 100, reported on 101 / 102")
for name, fn in VARIANTS.items():
    s, F = runs[100]; n, c = rank(s, lambda a, b: fn(F, a, b))
    ts = np.quantile(c, np.linspace(0.05, 0.95, 181))
    t = max(ts, key=lambda x: w(map_at_5(place(n, c, x), s.truth), sp[s.query]))
    out = []
    for sd in [101, 102]:
        s, F = runs[sd]; n, c = rank(s, lambda a, b: fn(F, a, b)); known = s.truth != NEW
        out.append((w(map_at_5(place(n, c, t), s.truth), sp[s.query]), np.mean(n[known, 0] == s.truth[known]), roc_auc_score(known, c)))
    print(f"  {name:<24} MAP@5 {out[0][0]:.3f} / {out[1][0]:.3f}   known 1st {out[0][1]:.1%} / {out[1][1]:.1%}   AUC {out[0][2]:.3f} / {out[1][2]:.3f}", flush=True)
print(f"[{time.time()-T0:.0f}s]")
