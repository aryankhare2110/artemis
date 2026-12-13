"""The evidence-fusion pipeline (v1.6 to v3): exhaustive spot matching fused into the ranking, query photos share evidence,
and one placement model over descriptor, spot, twin and PLDA clues.

Everything here uses numpy / scipy / scikit-learn / LightGBM only.

Photos are addressed by *global row*: train rows 0..7162 in train.csv order, then test
rows in test.csv order (the order of reid.sift_allpairs' inlier matrix C).

Ranking (per species):
  1. photo score = 0.5 * cosine + 0.5 * cosine after PCA->LDA (v1.3)
                   + GAMMA * log(1 + lined-up spots)         [exhaustive: every catalogue photo]
  2. animal score = its best photo.
  3. (v2) pseudo-catalogue: a query whose top animal has >= PSEUDO_SPOTS lined-up spots with
     it becomes an extra photo of that animal; every query's score for an animal is raised to
     its best photo score against those extra photos (itself excluded).
  4. (v2) MLP blend: A <- (1 - MLP_WEIGHT) * A + MLP_WEIGHT * sqrt(P_mlp), with v1.4's
     MLPClassifier (PCA 256 -> 1,024 ReLU), fitted on the catalogue.
  5. Query photos linked by >= LINK_SPOTS spots or cosine >= LINK_COS (same species) share
     evidence: A <- (A + LAM * mean of linked queries' A) / (1 + LAM).
Placement: boosted trees on v1.1's inputs + spot block + test twins (v1.4) + PLDA (v1.5)
+ (v2) query-cluster and side-compatibility blocks, inserting new_individual where
expected MAP@5 is highest (v1.1).

VERSION = "v1.6" switches steps 3-4 and the v2 placement blocks off.

v2.1 adds a learned re-ranker: the K_CAND best animals of v2 become candidates, each described by
per-animal evidence (best raw / LDA cosine, mean of its 3 best photo scores, best and 2nd-best spots,
#photos with >=4 / >=8 spots, pseudo-catalogue score, MLP probability, linked-query mean, PLDA, #photos,
#same-side photos, v2 score / rank / gap). A LightGBM LambdaRank model (gradient boosting, allowed)
learned on validation splits of train re-orders them. Placement then runs on the re-ranked list; it is
trained on splits re-ranked out-of-fold (cross-fitting), so it sees lists like the test's.

v2.6 = v2.5 + reverse-neighbour inputs for every candidate animal (RECIPROCAL), appended after the
existing re-ranker columns. All are computed from the photo-score matrix S that v2 already builds,
on the query set being ranked (unlabelled test photos at submission time, which the rules allow):
  csls      best CSLS-corrected photo score 2*S - r_query - r_photo (Lample et al., 2018; v1.5b used it
            for placement only): r_query = mean of the query's 10 best catalogue scores, r_photo = mean
            of the catalogue photo's best RECIP_FRAC of query scores. Penalises "hub" animals.
  rrank     best reverse rank: where this query sits among all queries for the animal's photos, as a
            fraction of the query count (0 = this query is the photo's closest query).
  mutual    log(1 + #photos of the animal that are k-reciprocal neighbours of the query: in the query's
            top MUTUAL_K and the query in the photo's top RECIP_FRAC of queries; Zhong et al., 2017).
  claim     log(1 + other queries whose current #1 is this animal, relative to an even share).
  sameside  best photo score using only the animal's photos of the query's flank (-1 if none).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
import lightgbm as lgb

from ..data import NEW
from ..plda import PLDA
from . import new_placement, mlp_blend, lda_projection, pairwise_ranker

GAMMA = 0.08
LINK_SPOTS, LINK_COS, LAM = 10, 0.70, 0.5
CLUSTER_SPOTS, CLUSTER_COS = 15, 0.75
VERSION = "v2.1"
K_CAND = 20          # v2.1a uses 30 candidates (set by set_version)
RANKER_SEEDS = [0]   # >1 seed = bag of re-rankers whose scores are averaged
PASS2 = False        # v2.2: second pass whose pseudo-catalogue comes from pass 1's confident answers
PAIRWISE = False
SCRATCH_NOVELTY = False
PAIRWISE_PLACEMENT = False
RECIPROCAL = False   # v2.6: reverse-neighbour candidate inputs (see the docstring)
RECIP_FEATS = ["csls", "rrank", "mutual", "claim", "sameside"]
RECIP_FRAC, RECIP_MIN_K, MUTUAL_K = 0.01, 5, 10
MLP_BAG = 0          # v2.6a: number of MLPs in the bag (re-ranker input "mlpbag"); 0 = off
MLP_NOISE, MLP_COPIES = 0.02, 1   # augmentation: 1 noisy copy of every catalogue photo (PCA space, re-normalised)
OPENSET = False      # v2.6b: open-set (kernel density) placement inputs, see openset_features
OPENSET_SHRINK = 2   # pseudo-photos pulling each animal's own density towards its species' density
_OPENSET_CACHE: dict = {}
SPOTDIST = False     # v2.7: spot counts discounted by each photo's usual count with other animals (+ no-view flag)
SPOT_FEATS = ["spotdist", "spotcsls", "noview"]
SPOT_IMP_K, SPOT_Q_K = 3, 10
WCA = False          # v3: gallery-fitted within-class covariance whitening candidate evidence
WCA_SHRINKAGE = 0.5
TWO_PASS_VERSIONS = ("v2.2", "v2.3", "v2.4", "v2.5", "v2.6", "v2.6a", "v2.6b", "v2.7", "v3")
PASS2_CONF = 0.8     # placement's P(top-1 is right) needed to join the pass-2 pseudo-catalogue
PSEUDO_OVERRIDE: dict = {}   # global query row -> animal; replaces the spot-based pseudo set when non-empty
_MEMO: dict = {}     # (species, query set, catalogue) -> fitted projector / MLP probabilities / PLDA scores
RANKER = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, lambdarank_truncation_level=5, verbose=-1)
CAND_FEATS = ["final", "raw", "lda", "top3", "spots1", "spots2", "n4", "n8", "pseudo", "mlp", "nb", "plda",
              "nsame", "nphot"]
PSEUDO_SPOTS, PSEUDO_MARGIN = 10, 0.0
MLP_WEIGHT, MLP_PCA, MLP_HIDDEN, MLP_L2 = 0.10, 256, 1024, 1e-3
FITTED: dict = {}   # fitted per-species models of the last rank() call (saved by make_v2)
SIDE = {"left": "L", "frontleft": "L", "backleft": "L", "right": "R", "frontright": "R", "backright": "R"}
TRAIN_TAU = 0.72
TRAIN_SEEDS = list(range(10))
NEW_SHARE = {"hyena": 0.31, "leopard": 0.31}


class Photos:
    """All photos: unit descriptors, identities (None for test), species, viewpoints, inliers C."""

    def __init__(self, Z, ids, species, views, C):
        self.Z, self.ids, self.species, self.views, self.C = Z, ids, species, views, C
        self.logC = None
        self.catalogue = {}

    def log_spots(self, rows, cols):
        return np.log1p(self.C[np.ix_(rows, cols)].astype(np.float32))


def _per_animal_max(S, labels, n):
    """S (q, g) with gallery columns sorted by label -> (q, n) max per label."""
    starts = np.r_[0, np.flatnonzero(np.diff(labels)) + 1]
    return np.maximum.reduceat(S, starts, axis=1)


def set_version(version: str) -> None:
    """Set the shortlist, placement, and second-pass settings for a model version."""
    global VERSION, K_CAND, BLEND_A, PASS2, PAIRWISE, SCRATCH_NOVELTY, PAIRWISE_PLACEMENT, RECIPROCAL, MLP_BAG, OPENSET, SPOTDIST, WCA
    VERSION = "v2.1" if version == "v2.1b" or version in TWO_PASS_VERSIONS else version
    K_CAND = 30 if version == "v2.1a" else 20
    BLEND_A = 0.5 if version == "v2.1b" else 1.0
    PASS2 = version in TWO_PASS_VERSIONS
    PAIRWISE = version in ("v2.3", "v2.4", "v2.5", "v2.6", "v2.6a", "v2.6b", "v2.7", "v3")
    SCRATCH_NOVELTY = version in ("v2.4", "v2.5", "v2.6", "v2.6a", "v2.6b", "v2.7", "v3")
    PAIRWISE_PLACEMENT = version in ("v2.5", "v2.6", "v2.6a", "v2.6b", "v2.7", "v3")
    RECIPROCAL = version in ("v2.6", "v2.6a", "v2.6b", "v2.7", "v3")
    SPOTDIST = version in ("v2.7", "v3")
    MLP_BAG = 3 if version == "v2.6a" else 0
    OPENSET = version == "v2.6b"
    WCA = version == "v3"


def _unit(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.where(n == 0, 1, n)).astype(np.float32)


def _blocks(labels):
    starts = np.r_[0, np.flatnonzero(np.diff(labels)) + 1]
    return starts, np.r_[starts[1:], len(labels)]


def _per_animal_kth(S, labels, k):
    """k-th largest photo value per animal (the smallest available if it has fewer photos)."""
    starts, ends = _blocks(labels)
    out = np.empty((S.shape[0], len(starts)), np.float32)
    for a, (s0, s1) in enumerate(zip(starts, ends)):
        kk = min(k, s1 - s0)
        out[:, a] = -np.partition(-S[:, s0:s1], kk - 1, axis=1)[:, kk - 1] if s1 - s0 > 1 else S[:, s0]
    return out


def _per_animal_topk_mean(S, labels, k=3):
    starts, ends = _blocks(labels)
    out = np.empty((S.shape[0], len(starts)), np.float32)
    for a, (s0, s1) in enumerate(zip(starts, ends)):
        kk = min(k, s1 - s0)
        out[:, a] = np.sort(S[:, s0:s1], axis=1)[:, -kk:].mean(1)
    return out


def _per_animal_sum(M, labels, n):
    out = np.zeros((M.shape[0], n), np.float32)
    starts, ends = _blocks(labels)
    for a, (s0, s1) in enumerate(zip(starts, ends)):
        out[:, a] = M[:, s0:s1].sum(1)
    return out


def _fit_gallery_mlp(Zg, identities, seed):
    pca = PCA(MLP_PCA, random_state=seed).fit(Zg)
    with np.errstate(all="ignore"):
        mlp = MLPClassifier((MLP_HIDDEN,), alpha=MLP_L2, max_iter=300, random_state=seed).fit(
            _unit(pca.transform(Zg)), identities)
    return pca, mlp


def _fit_gallery_mlp_bag(Xg, identities):
    models = []
    ya = np.tile(identities, MLP_COPIES + 1)
    for b in range(MLP_BAG):
        rng = np.random.default_rng(1000 + b)
        Xa = np.vstack([Xg] + [
            _unit(Xg + MLP_NOISE * rng.standard_normal(Xg.shape).astype(np.float32))
            for _ in range(MLP_COPIES)
        ])
        with np.errstate(all="ignore"):
            model = MLPClassifier((MLP_HIDDEN,), alpha=MLP_L2, max_iter=200, random_state=1000 + b).fit(Xa, ya)
        models.append(model)
    return models


def fit_catalogue(P: Photos, gallery):
    """Fit the deployment transforms on the labelled gallery alone."""
    catalogue = {}
    for sp in np.unique(P.species[gallery]):
        g = gallery[P.species[gallery] == sp]
        g = g[np.argsort(P.ids[g], kind="stable")]
        Zg, ids = P.Z[g], P.ids[g]
        fitted = dict(rows=g, projector=lda_projection.SpeciesProjector(512, 128).fit(Zg, ids),
                      plda=PLDA().fit(Zg, ids))
        if VERSION != "v1.6":
            fitted["pca"], fitted["mlp"] = _fit_gallery_mlp(Zg, ids, 0)
        if MLP_BAG:
            fitted["mlp_bag"] = _fit_gallery_mlp_bag(_unit(fitted["pca"].transform(Zg)), ids)
        if WCA:
            fitted["wca_fit"] = _fit_wca(Zg, ids, WCA_SHRINKAGE)
        if SPOTDIST or OPENSET:
            _, labels = np.unique(ids, return_inverse=True)
            if SPOTDIST:
                fitted["spot_imp"] = spot_impostor_level(P, g, labels)
            if OPENSET:
                fitted["openset"] = _openset_reference(P, g, labels)
        catalogue[sp] = fitted
    return catalogue


def _catalogue_for(P, g):
    if not P.catalogue:
        return None
    fitted = P.catalogue[P.species[g[0]]]
    if not np.array_equal(fitted["rows"], g):
        raise ValueError("The saved catalogue does not match the inference gallery.")
    return fitted


def _fit_wca(X, labels, shrinkage=0.5):
    """Fit full-dimensional within-class whitening, with shrinkage toward isotropy."""
    labels = np.asarray(labels)
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    means = np.zeros((len(counts), X.shape[1]), dtype=np.float64)
    np.add.at(means, inverse, X)
    means /= counts[:, None]
    valid = counts[inverse] >= 2
    residual = X[valid].astype(np.float64) - means[inverse[valid]]
    with np.errstate(all="ignore"):
        cov = (residual.T @ residual) / max(len(residual), 1)
    eigval, eigvec = np.linalg.eigh(cov)
    eigval = np.maximum(eigval, 0.0)
    avg = max(float(eigval.mean()), 1e-12)
    scale = 1.0 / np.sqrt((1.0 - shrinkage) * eigval + shrinkage * avg)
    return X.mean(axis=0).astype(np.float32), eigvec.astype(np.float32), scale.astype(np.float32)


def _apply_wca(X, fitted):
    """Apply a gallery-fitted WCA transform and L2-normalise the output vectors."""
    mean, eigvec, scale = fitted
    with np.errstate(all="ignore"):
        return _unit(((X - mean) @ eigvec) * scale)


def _plda(P: Photos, qrows, g, n_animals):
    """Side-enrolled PLDA log-likelihood ratio per animal, plus per-(animal, side) scores and counts."""
    saved = _catalogue_for(P, g)
    model = saved["plda"] if saved is not None else PLDA().fit(P.Z[g], P.ids[g])
    Tq, Tg = model.transform(P.Z[qrows]), model.transform(P.Z[g])
    keys = np.array([f"{a}|{SIDE.get(v, 'O')}" for a, v in zip(P.ids[g], P.views[g])])
    sub, inv = np.unique(keys, return_inverse=True)        # sorted by animal, then side
    cnt = np.bincount(inv).astype(float)
    means = np.zeros((len(sub), Tg.shape[1]))
    np.add.at(means, inv, Tg)
    means /= cnt[:, None]
    per_sub = model.llr(Tq, means, cnt)
    sub_animal = np.array([k.split("|")[0] for k in sub])
    per_animal = _per_animal_max(per_sub, np.unique(sub_animal, return_inverse=True)[1], n_animals)
    return per_animal, per_sub, cnt


def rank_species(P: Photos, q, g, sp="", seed=0):
    """Animal scores for queries q (global rows) against catalogue g (global rows), one species.

    Returns animals (n_a,), final scores (len(q), n_a), gallery rows sorted by animal, labels,
    and (v2.1) a dict of per-animal evidence matrices for the re-ranker.
    """
    g = g[np.argsort(P.ids[g], kind="stable")]
    animals, labels = np.unique(P.ids[g], return_inverse=True)
    n = len(animals)
    key = (sp, len(q), int(q.sum()), len(g), int(g.sum()), seed)
    memo = _MEMO.setdefault(key, {})
    saved = _catalogue_for(P, g)
    if "proj" not in memo:
        memo["proj"] = (saved["projector"] if saved is not None
                        else lda_projection.SpeciesProjector(512, 128).fit(P.Z[g], P.ids[g]))
    proj = memo["proj"]
    Zq, Zg = P.Z[q], P.Z[g]
    Pq, Pg = proj.transform(Zq), proj.transform(Zg)
    raw, ldc = Zq @ Zg.T, Pq @ Pg.T
    Cg = P.C[np.ix_(q, g)].astype(np.float32)
    S = 0.5 * raw + 0.5 * ldc + GAMMA * np.log1p(Cg)
    A = _per_animal_max(S, labels, n)
    fitted = dict(projector=proj, animals=animals)
    ev = {}
    if WCA:
        if "wca_fit" not in memo:
            memo["wca_fit"] = (saved["wca_fit"] if saved is not None
                               else _fit_wca(Zg, P.ids[g], WCA_SHRINKAGE))
        Wq = _apply_wca(Zq, memo["wca_fit"])
        Wg = _apply_wca(Zg, memo["wca_fit"])
        Wsim = Wq @ Wg.T
    if VERSION != "v1.6":
        # pseudo-catalogue
        spots = _per_animal_max(Cg, labels, n)
        order = np.argsort(-A, axis=1)
        best, second = order[:, 0], order[:, 1] if n > 1 else order[:, 0]
        rows = np.arange(len(q))
        conf = (spots[rows, best] >= PSEUDO_SPOTS) & (A[rows, best] - A[rows, second] >= PSEUDO_MARGIN)
        if PSEUDO_OVERRIDE:   # v2.2 pass 2: pseudo-catalogue from pass 1's confident answers instead
            a_index = {a: k for k, a in enumerate(animals)}
            over = [PSEUDO_OVERRIDE.get(int(r)) for r in q]
            conf = np.array([o is not None and o in a_index for o in over])
            best = np.array([a_index[o] if (o is not None and o in a_index) else 0 for o in over])
        pseudo = np.full_like(A, -9.0)
        if conf.any():
            Sq = 0.5 * (Zq @ Zq.T) + 0.5 * (Pq @ Pq.T) + GAMMA * P.log_spots(q, q)
            np.fill_diagonal(Sq, -9.0)
            ci = np.flatnonzero(conf)
            for a in np.unique(best[ci]):
                pseudo[:, a] = Sq[:, ci[best[ci] == a]].max(axis=1)
        A = np.maximum(A, pseudo)
        # MLP blend
        if "mlp" not in memo:
            pca, mlp = ((saved["pca"], saved["mlp"]) if saved is not None
                        else _fit_gallery_mlp(Zg, P.ids[g], seed))
            with np.errstate(all="ignore"):
                memo.update(pca=pca, mlp=mlp, prob=mlp.predict_proba(_unit(pca.transform(Zq))))
        pca, mlp, prob = memo["pca"], memo["mlp"], memo["prob"]
        assert np.array_equal(mlp.classes_, animals)
        A = (1 - MLP_WEIGHT) * A + MLP_WEIGHT * np.sqrt(prob)
        fitted.update(pca=pca, mlp=mlp)
        if MLP_BAG and "bagprob" not in memo:
            models = (saved["mlp_bag"] if saved is not None
                      else _fit_gallery_mlp_bag(_unit(pca.transform(Zg)), P.ids[g]))
            Xq = _unit(pca.transform(Zq))
            for model in models:
                assert np.array_equal(model.classes_, animals)
            memo["bagprob"] = np.sqrt(np.mean([model.predict_proba(Xq) for model in models], axis=0)).astype(np.float32)
        if VERSION in ("v2.1", "v2.1a"):
            ev = dict(raw=_per_animal_max(raw, labels, n), lda=_per_animal_max(ldc, labels, n),
                      top3=_per_animal_topk_mean(S, labels, 3), spots1=spots, spots2=_per_animal_kth(Cg, labels, 2),
                      n4=_per_animal_sum((Cg >= 4).astype(np.float32), labels, n),
                      n8=_per_animal_sum((Cg >= 8).astype(np.float32), labels, n),
                      pseudo=pseudo, mlp=np.sqrt(prob).astype(np.float32))
    FITTED[sp] = fitted
    W = (P.C[np.ix_(q, q)] >= LINK_SPOTS) | (Zq @ Zq.T >= LINK_COS)
    np.fill_diagonal(W, False)
    deg = W.sum(1, keepdims=True)
    nb = (W.astype(np.float32) @ A) / np.maximum(deg, 1)
    smoothed = np.where(deg > 0, (A + LAM * nb) / (1 + LAM), A)
    if VERSION in ("v2.1", "v2.1a"):
        ev["nb"] = np.where(deg > 0, nb, A)
        if "plda" not in memo:
            memo["plda"] = np.clip(_plda(P, q, g, n)[0], -300, 300)
        ev["plda"] = memo["plda"]
        qside = np.array([SIDE.get(v, v) for v in P.views[q]])
        gside = np.array([SIDE.get(v, v) for v in P.views[g]])
        ev["nsame"] = _per_animal_sum((qside[:, None] == gside[None, :]).astype(np.float32), labels, n)
        ev["nphot"] = np.broadcast_to(np.bincount(labels, minlength=n).astype(np.float32), (len(q), n))
        ev["final"] = smoothed
        if RECIPROCAL:
            ev.update(reciprocal_evidence(S, smoothed, labels, n, qside, gside))
        if MLP_BAG:
            ev["mlpbag"] = memo["bagprob"]
        if SPOTDIST:
            if "spot_imp" not in memo:
                memo["spot_imp"] = (saved["spot_imp"] if saved is not None
                                    else spot_impostor_level(P, g, labels))
            ev.update(spot_evidence(Cg, memo["spot_imp"], labels, n, P.views[q] == "(missing)"))
        if WCA:
            ev["wca"] = _per_animal_max(Wsim, labels, n)
    return animals, smoothed, g, labels, ev


def spot_impostor_level(P: Photos, g, labels):
    """Per catalogue photo (sorted by animal): mean log-spots of its SPOT_IMP_K best matches with other animals."""
    L = np.log1p(P.C[np.ix_(g, g)].astype(np.float32))
    L[labels[:, None] == labels[None, :]] = 0
    k = min(SPOT_IMP_K, len(g))
    return -np.partition(-L, k - 1, axis=1)[:, :k].mean(1)


def spot_evidence(Cg, imp, labels, n, noview):
    """v2.7 per-(query, animal) inputs: spots minus the photo's impostor level (and the query's own level)."""
    L = np.log1p(Cg)
    k = min(SPOT_Q_K, L.shape[1])
    r_q = -np.partition(-L, k - 1, axis=1)[:, :k].mean(1)
    return dict(spotdist=_per_animal_max(L - imp[None, :], labels, n).astype(np.float32),
                spotcsls=_per_animal_max(2 * L - r_q[:, None] - imp[None, :], labels, n).astype(np.float32),
                noview=np.broadcast_to(noview.astype(np.float32)[:, None], (len(L), n)))


def reciprocal_evidence(S, final, labels, n, qside, gside):
    """v2.6 per-(query, animal) inputs from the photo scores S (q, g) and current animal scores (q, n)."""
    nq, ng = S.shape
    S = np.asarray(S, np.float32)
    kq = min(10, ng)
    kg = int(min(nq, max(RECIP_MIN_K, round(RECIP_FRAC * nq))))
    r_query = -np.partition(-S, kq - 1, axis=1)[:, :kq].mean(1)
    r_photo = -np.partition(-S, kg - 1, axis=0)[:kg].mean(0)
    csls = _per_animal_max(2 * S - r_query[:, None] - r_photo[None, :], labels, n)
    rev = np.empty((nq, ng), np.float32)          # rank of each query among all queries, per catalogue photo
    np.put_along_axis(rev, np.argsort(-S, axis=0, kind="stable"),
                      np.broadcast_to(np.arange(nq, dtype=np.float32)[:, None], (nq, ng)), axis=0)
    fwd = np.empty((nq, ng), np.float32)          # rank of each catalogue photo, per query
    np.put_along_axis(fwd, np.argsort(-S, axis=1, kind="stable"),
                      np.broadcast_to(np.arange(ng, dtype=np.float32)[None, :], (nq, ng)), axis=1)
    rrank = -_per_animal_max(-rev / nq, labels, n)
    mutual = np.log1p(_per_animal_sum(((fwd < MUTUAL_K) & (rev < kg)).astype(np.float32), labels, n))
    top = np.argmax(final, axis=1)
    mine = np.zeros((nq, n), np.float32)
    mine[np.arange(nq), top] = 1
    claim = np.log1p((np.bincount(top, minlength=n)[None, :] - mine) * n / nq)
    same = qside[:, None] == gside[None, :]
    sameside = _per_animal_max(np.where(same, S, np.float32(-1)), labels, n)
    return dict(csls=csls.astype(np.float32), rrank=rrank.astype(np.float32), mutual=mutual,
                claim=claim.astype(np.float32), sameside=sameside.astype(np.float32))


def extra_feats():
    """Re-ranker columns appended after the 20 base ones (order fixed)."""
    return (["wca"] if WCA else []) + (RECIP_FEATS if RECIPROCAL else []) + (["mlpbag"] if MLP_BAG else []) + (SPOT_FEATS if SPOTDIST else [])


def candidate_matrix(P: Photos, q, sp, animals, ev):
    """Top-K_CAND animals per query and their re-ranker features."""
    A = ev["final"]
    kk = min(K_CAND, A.shape[1])
    top = np.argsort(-A, axis=1)[:, :kk]
    F = np.stack([np.take_along_axis(ev[k], top, axis=1) for k in CAND_FEATS], -1)
    extra = extra_feats()
    X = np.zeros((len(q), K_CAND, len(CAND_FEATS) + 6 + len(extra)), np.float32)
    if extra:   # appended after the 6 derived columns, so every existing column index is unchanged
        X[:, :kk, len(CAND_FEATS) + 6:] = np.stack([np.take_along_axis(ev[k], top, axis=1) for k in extra], -1)
    names = np.full((len(q), K_CAND), None, dtype=object)
    names[:, :kk] = animals[top]
    X[:, :kk, :len(CAND_FEATS)] = F
    X[:, :kk, len(CAND_FEATS)] = np.arange(kk)[None, :]
    X[:, :kk, len(CAND_FEATS) + 1] = F[:, :1, 0] - F[:, :, 0]
    X[:, :kk, len(CAND_FEATS) + 2] = float(sp == "hyena")
    X[:, :kk, len(CAND_FEATS) + 3] = np.isin(P.views[q], ["left", "right"]).astype(np.float32)[:, None]
    X[:, :kk, len(CAND_FEATS) + 4] = np.log1p(np.log1p(F[:, :, CAND_FEATS.index("nsame")]) > 0)
    i_sp = CAND_FEATS.index("spots1")
    X[:, :kk, len(CAND_FEATS) + 5] = F[:, :1, i_sp].max(1, keepdims=True) - F[:, :, i_sp]
    return names, X


def rank(P: Photos, q, g):
    """Top-5 names and scores for all queries; plus per-species details for the features."""
    names = np.full((len(q), 5), None, dtype=object)
    scores = np.full((len(q), 5), -1.0, dtype=np.float32)
    detail = {}
    for sp in np.unique(P.species[q]):
        qi = np.flatnonzero(P.species[q] == sp)
        gs = g[P.species[g] == sp]
        animals, A, g_sorted, labels, ev = rank_species(P, q[qi], gs, sp)
        k = min(5, len(animals))
        top = np.argsort(-A, axis=1)[:, :k]
        names[qi, :k] = animals[top]
        scores[qi, :k] = np.take_along_axis(A, top, axis=1)
        detail[sp] = dict(qi=qi, animals=animals, g=g_sorted, labels=labels)
        if ev:
            detail[sp]["cand"] = candidate_matrix(P, q[qi], sp, animals, ev)
    return names, scores, detail


def candidates(P: Photos, q, g, truth=None):
    """v2.1: (names (n, K), X (n, K, f), y (n, K) or None, detail) for one query set."""
    _, _, detail = rank(P, q, g)
    names = np.full((len(q), K_CAND), None, dtype=object)
    X = None
    for sp, d in detail.items():
        nm, Xs = d.pop("cand")
        if X is None:
            X = np.zeros((len(q),) + Xs.shape[1:], np.float32)
        names[d["qi"]], X[d["qi"]] = nm, Xs
    y = None if truth is None else (names == np.asarray(truth, dtype=object)[:, None]).astype(np.float32)
    return names, X, y, detail


class _Bag:
    """Average of several re-rankers' scores (different random seeds)."""

    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)


def fit_ranker(Xs, ys):
    X = np.concatenate([x.reshape(-1, x.shape[-1]) for x in Xs])
    y = np.concatenate([v.reshape(-1) for v in ys])
    group = [K_CAND] * (len(y) // K_CAND)
    models = [lgb.LGBMRanker(**(RANKER | {"random_state": s})).fit(X, y, group=group) for s in RANKER_SEEDS]
    return models[0] if len(models) == 1 else _Bag(models)


def rerank(model, names, X):
    s = model.predict(X.reshape(-1, X.shape[-1])).reshape(len(names), K_CAND)
    s = np.where(names == None, -1e9, s)  # noqa: E711
    order = np.argsort(-s, axis=1)
    return np.take_along_axis(names, order, 1), np.take_along_axis(s, order, 1)


def reranked_features(P: Photos, q, g, names, X, detail, model):
    """Re-rank, then placement features on the new top 5 (+ the ranker's own scores)."""
    rn, rs = rerank(model, names, X)
    names5, sc5 = rn[:, :5], rs[:, :5].astype(np.float32)
    orig = np.full(names5.shape, -1.0, np.float32)          # v2 score of each re-ranked candidate
    for i in range(len(names)):
        pos = {a: j for j, a in enumerate(names[i]) if a is not None}
        orig[i] = [X[i, pos[a], 0] if a in pos else -1.0 for a in names5[i]]
    feats = placement_features(P, q, g, names5, orig, detail)
    if SPOTDIST:   # v2.7: distinctive-spot evidence of the re-ranked top 3, for the new_individual decision
        base = len(CAND_FEATS) + 6 + extra_feats().index("spotdist")
        sd = np.full((len(names5), 6), -1.0, np.float32)
        for i in range(len(names)):
            pos = {a: j for j, a in enumerate(names[i]) if a is not None}
            for t, a in enumerate(names5[i, :3]):
                if a in pos:
                    sd[i, 2 * t:2 * t + 2] = X[i, pos[a], base:base + 2]
        feats = np.column_stack([feats, sd])
    if WCA:   # v3: WCA evidence for the re-ranked top 3, for the new_individual decision
        base = len(CAND_FEATS) + 6 + extra_feats().index("wca")
        sw = np.full((len(names5), 3), -1.0, np.float32)
        for i in range(len(names)):
            pos = {a: j for j, a in enumerate(names[i]) if a is not None}
            for t, a in enumerate(names5[i, :3]):
                if a in pos:
                    sw[i, t] = X[i, pos[a], base]
        feats = np.column_stack([feats, sw])
    return names5, np.column_stack([feats, sc5, sc5[:, :4] - sc5[:, 1:5]])


def fit_one_pass(P: Photos, splits):
    """splits: list of (q, g, truth) from train. Returns (ranker on all splits, placement model)."""
    cands = [candidates(P, q, g, t) for q, g, t in splits]
    ranker = fit_ranker([c[1] for c in cands], [c[2] for c in cands])
    half = len(splits) // 2
    first = fit_ranker([c[1] for c in cands[half:]], [c[2] for c in cands[half:]])   # re-ranks splits[:half]
    second = fit_ranker([c[1] for c in cands[:half]], [c[2] for c in cands[:half]])  # re-ranks splits[half:]
    feats, labels = [], []
    for i, ((q, g, t), (names, X, _, detail)) in enumerate(zip(splits, cands)):
        n5, f = reranked_features(P, q, g, names, X, detail, first if i < half else second)
        feats.append(f)
        labels.append(new_placement.training_labels(n5, t))
    return ranker, fit_placement(np.vstack(feats), np.concatenate(labels))


def _confident(P: Photos, q, g, ranker, placement, thr):
    """Pass 1: {query row: re-ranked top-1 animal} for queries whose P(top-1 right) >= thr."""
    PSEUDO_OVERRIDE.clear()
    names, X, _, detail = candidates(P, q, g)
    n5, f = reranked_features(P, q, g, names, X, detail, ranker)
    probs = np.zeros((len(f), new_placement.N_CLASSES))
    probs[:, placement.classes_.astype(int)] = placement.predict_proba(f)
    ok = probs[:, 1] >= thr
    return {int(r): a for r, a in zip(q[ok], n5[ok, 0])}


def fit_candidate_preferences(ranker, candidates):
    features = np.concatenate([candidate[1] for candidate in candidates])
    answers = np.concatenate([candidate[2] for candidate in candidates]).astype(bool)
    return pairwise_ranker.fit_preference(ranker, features, answers)


def fit_two_pass(P: Photos, splits, *, novelty=None):
    """v2.2. Pass-1 confident sets for the training splits come from v2.1 models fitted on the *other* half of
    the splits (cross-fitting); pass-2 re-ranker and placement are then fitted on pass-2 candidates."""
    if SCRATCH_NOVELTY and novelty is None:
        raise ValueError("Scratch novelty features are required for v2.4 and v2.5")
    half = len(splits) // 2
    PSEUDO_OVERRIDE.clear()
    pass1 = fit_one_pass(P, splits)
    fold_models = (fit_one_pass(P, splits[half:]), fit_one_pass(P, splits[:half]))   # predict splits[:half], splits[half:]
    overrides = []
    for i, (q, g, _) in enumerate(splits):
        overrides.append(_confident(P, q, g, *fold_models[0 if i < half else 1], PASS2_CONF))
    cands = []
    for (q, g, t), over in zip(splits, overrides):
        PSEUDO_OVERRIDE.clear()
        PSEUDO_OVERRIDE.update(over)
        cands.append(candidates(P, q, g, t))
    PSEUDO_OVERRIDE.clear()
    ranker = fit_ranker([c[1] for c in cands], [c[2] for c in cands])
    first = fit_ranker([c[1] for c in cands[half:]], [c[2] for c in cands[half:]])
    second = fit_ranker([c[1] for c in cands[:half]], [c[2] for c in cands[:half]])
    if PAIRWISE_PLACEMENT:
        first_preference = fit_candidate_preferences(first, cands[half:])
        second_preference = fit_candidate_preferences(second, cands[:half])
        baseline_features, baseline_labels = [], []
    feats, labels = [], []
    for i, ((q, g, t), (names, X, _, detail)) in enumerate(zip(splits, cands)):
        held_ranker = first if i < half else second
        n5, f = reranked_features(P, q, g, names, X, detail, held_ranker)
        if SCRATCH_NOVELTY:
            f = np.column_stack((f, novelty(q, g)))
        if PAIRWISE_PLACEMENT:
            baseline_features.append(f)
            baseline_labels.append(new_placement.training_labels(n5, t))
            held_preference = first_preference if i < half else second_preference
            n5, pairwise_fields = pairwise_ranker.placement_inputs(held_ranker, held_preference, names, X)
            f = np.column_stack((f, pairwise_fields))
        feats.append(f)
        labels.append(new_placement.training_labels(n5, t))
    models = dict(pass1=pass1, ranker=ranker, placement=fit_placement(np.vstack(feats), np.concatenate(labels)))
    if SCRATCH_NOVELTY:
        models["scratch_novelty"] = True
    if PAIRWISE:
        models["preference"] = fit_candidate_preferences(ranker, cands)
    if PAIRWISE_PLACEMENT:
        models["pairwise_placement"] = True
        models["baseline_placement"] = fit_placement(np.vstack(baseline_features), np.concatenate(baseline_labels))
    return models


def blend_placement_probabilities(baseline, pairwise):
    """v2.5 blends v2.4's placement probabilities with the pairwise-aware head."""
    return 0.80 * baseline + 0.20 * pairwise


def predict_two_pass(P: Photos, q, g, models, *, novelty=None):
    if models.get("scratch_novelty") and novelty is None:
        raise ValueError("Scratch novelty features are required for v2.4 and v2.5")
    over = _confident(P, q, g, *models["pass1"], PASS2_CONF)
    PSEUDO_OVERRIDE.clear()
    PSEUDO_OVERRIDE.update(over)
    try:
        names, X, _, detail = candidates(P, q, g)
    finally:
        PSEUDO_OVERRIDE.clear()
    n5, f = reranked_features(P, q, g, names, X, detail, models["ranker"])
    if models.get("scratch_novelty"):
        f = np.column_stack((f, novelty(q, g)))
    if models.get("pairwise_placement"):
        n5, pairwise_fields = pairwise_ranker.placement_inputs(models["ranker"], models["preference"], names, X)
        guesses, pairwise = predict(models["placement"], n5, np.column_stack((f, pairwise_fields)))
        baseline_model = models.get("baseline_placement")
        if baseline_model is None:
            return guesses, pairwise
        _, baseline = predict(baseline_model, n5, f)
        probs = blend_placement_probabilities(baseline, pairwise)
        return new_placement.make_predictions(n5, probs), probs
    guesses, probs = predict(models["placement"], n5, f)
    if "preference" in models:
        known = pairwise_ranker.ranked_animals(models["ranker"], models["preference"], names, X)
        guesses = new_placement.make_predictions(known, probs)
    return guesses, probs


def predict_one_pass(P: Photos, q, g, ranker, placement):
    names, X, _, detail = candidates(P, q, g)
    n5, f = reranked_features(P, q, g, names, X, detail, ranker)
    guesses, probs = predict(placement, n5, f)
    if BLEND_A < 1:
        probs = cluster_blend(P, q, probs)
        guesses = new_placement.make_predictions(n5, probs)
    return guesses, probs


# ------------------------------------------------------------------ placement features
def spot_features(P: Photos, q, names, detail):
    out = np.zeros((len(q), 12), np.float32)
    for sp, d in detail.items():
        qi, g, labels, animals = d["qi"], d["g"], d["labels"], d["animals"]
        A = _per_animal_max(P.C[np.ix_(q[qi], g)].astype(np.float32), labels, len(animals))
        As = -np.sort(-A, axis=1)
        qq = P.C[np.ix_(q[qi], q[qi])].astype(np.float32)
        np.fill_diagonal(qq, 0)
        qqs = -np.sort(-qq, axis=1)
        a_index = {a: k for k, a in enumerate(animals)}
        for li, r in enumerate(qi):
            top = [a_index[a] for a in names[r, :4] if isinstance(a, str)]
            out[r, :len(top)] = A[li, top]
        out[qi, 4], out[qi, 5] = As[:, 0], As[:, 1]
        out[qi, 6], out[qi, 7] = (A >= 8).sum(1), (A >= 15).sum(1)
        out[qi, 8], out[qi, 9] = qqs[:, 0], qqs[:, 1]
        out[qi, 10] = (qq >= 15).sum(1)
        out[qi, 11] = qqs[:, 0] - As[:, 0]
    return np.log1p(np.abs(out)) * np.sign(out)


def plda_features(P: Photos, q, names, detail):
    out = np.zeros((len(q), 8), np.float32)
    for sp, d in detail.items():
        qi, g, animals = d["qi"], d["g"], d["animals"]
        per_animal, per_sub, cnt = _plda(P, q[qi], g, len(animals))
        ranked = -np.sort(-per_animal, axis=1)
        a_index = {a: k for k, a in enumerate(animals)}
        for li, r in enumerate(qi):
            top = [a_index[a] for a in names[r, :4] if isinstance(a, str)]
            out[r, :len(top)] = per_animal[li, top]
        out[qi, 4] = ranked[:, 0]
        out[qi, 5] = ranked[:, 0] - ranked[:, 1]
        out[qi, 6] = [float(np.argmax(per_animal[li]) == a_index.get(names[r, 0], -1)) for li, r in enumerate(qi)]
        out[qi, 7] = np.log1p(cnt[np.argmax(per_sub, axis=1)])
    return np.clip(out, -300, 300)


def cluster_features(P: Photos, q, names, scores, detail):
    out = np.zeros((len(q), 6), np.float32)
    for sp, d in detail.items():
        qi, g = d["qi"], d["g"]
        Zq = P.Z[q[qi]]
        W = (P.C[np.ix_(q[qi], q[qi])] >= CLUSTER_SPOTS) | (Zq @ Zq.T >= CLUSTER_COS)
        n, comp = connected_components(csr_matrix(W), directed=False)
        best_sift = P.C[np.ix_(q[qi], g)].max(1).astype(float)
        top1, nm = scores[qi, 0], names[qi, 0]
        size = np.bincount(comp)
        comp_sift = np.zeros(n)
        np.maximum.at(comp_sift, comp, best_sift)
        comp_top = np.full(n, -9.0)
        np.maximum.at(comp_top, comp, top1)
        order = np.lexsort((-top1, comp))
        first = np.r_[True, comp[order][1:] != comp[order][:-1]]
        lead = np.zeros(n, int)
        lead[comp[order][first]] = order[first]
        agree = np.array([(nm[comp == comp[i]] == nm[i]).sum() - 1 for i in range(len(qi))])
        out[qi, 0] = np.log(size[comp])
        out[qi, 1] = np.log1p(comp_sift[comp])
        out[qi, 2] = comp_top[comp]
        out[qi, 3] = comp_top[comp] - top1
        out[qi, 4] = agree
        out[qi, 5] = (nm[lead[comp]] == nm).astype(float)
    return out


def side_features(P: Photos, q, g, names):
    """Does each top-4 animal have a catalogue photo of the query's side, and how many."""
    out = np.zeros((len(q), 10), np.float32)
    by_animal: dict = {}
    for a, v in zip(P.ids[g], P.views[g]):
        by_animal.setdefault(a, []).append(SIDE.get(v, v))
    for r, row in enumerate(q):
        qs = SIDE.get(P.views[row], P.views[row])
        out[r, 8] = float(qs in ("L", "R"))
        for j in range(4):
            a = names[r, j]
            if isinstance(a, str):
                same = sum(s == qs for s in by_animal.get(a, []))
                out[r, j], out[r, 4 + j] = float(same > 0), np.log1p(same)
        out[r, 9] = out[r, :4].max()
    return out


def placement_features(P: Photos, q, g, names, scores, detail):
    counts = new_placement.candidate_counts(names, P.ids[g])
    cols = [new_placement.build_features(scores, counts, P.species[q], P.views[q]),
            spot_features(P, q, names, detail),
            mlp_blend.twin_features(P.Z[q], P.species[q], names, scores),
            plda_features(P, q, names, detail)]
    if VERSION != "v1.6":
        cols += [cluster_features(P, q, names, scores, detail), side_features(P, q, g, names)]
    if OPENSET:
        cols.append(openset_features(P, q, names, detail))
    return np.column_stack(cols)


def _silverman(x):
    x = np.asarray(x, np.float64)
    iqr = np.subtract(*np.percentile(x, [75, 25])) / 1.34
    spread = min(x.std(), iqr) if iqr > 0 else x.std()
    return max(0.9 * spread * len(x) ** -0.2, 1e-3)


def _log_kde(points, x, h):
    """Gaussian kernel density estimate of `points` (1-D) evaluated at x, as log density."""
    z = (np.asarray(x, np.float64)[..., None] - np.asarray(points, np.float64)) / h
    return np.logaddexp.reduce(-0.5 * z * z, axis=-1) - np.log(len(points) * h * np.sqrt(2 * np.pi))


def _openset_reference(P: Photos, g, labels):
    """Catalogue-only statistics: for every catalogue photo, its best score against the same animal's other
    photos (genuine) and against any other animal (impostor). Score = raw cosine + GAMMA * log(1 + spots),
    which is not fitted on the catalogue, so catalogue and query scores are comparable."""
    saved = _catalogue_for(P, g)
    if saved is not None:
        return saved["openset"]
    key = (len(g), int(g.sum()), int(g[:50].sum()))
    if key not in _OPENSET_CACHE:
        Zg = P.Z[g]
        S = Zg @ Zg.T + GAMMA * np.log1p(np.asarray(P.C[np.ix_(g, g)], np.float32))
        np.fill_diagonal(S, -9.0)
        same = labels[:, None] == labels[None, :]
        genuine = np.where(same, S, -9.0).max(1)
        impostor = np.where(same, -9.0, S).max(1)
        has = genuine > -9.0
        G, I = genuine[has], impostor
        if len(_OPENSET_CACHE) >= 8:
            _OPENSET_CACHE.pop(next(iter(_OPENSET_CACHE)))
        _OPENSET_CACHE[key] = dict(genuine=genuine, has=has, impostor=impostor, G=G, I=I,
                                   hG=_silverman(G), hI=_silverman(I))
    return _OPENSET_CACHE[key]


def openset_features(P: Photos, q, names, detail):
    """v2.6b open-set inputs (kernel density estimates, allowed): for the top 3 animals, is this query's score
    what a real match to *this* animal looks like, or what a different animal looks like?

    Per candidate: species log-likelihood ratio log p_genuine(s) - log p_impostor(s); the same with the animal's
    own genuine scores (shrunk towards the species density by OPENSET_SHRINK pseudo-photos); s minus the
    animal's mean impostor score (how far above its usual nearest other animal); log(1 + #genuine scores).
    Plus the species ratio for the query's best raw score over all animals."""
    out = np.zeros((len(q), 13), np.float32)
    for sp, d in detail.items():
        qi, g, labels, animals = d["qi"], d["g"], d["labels"], d["animals"]
        ref = _openset_reference(P, g, labels)
        n = len(animals)
        Sq = P.Z[q[qi]] @ P.Z[g].T + GAMMA * np.log1p(np.asarray(P.C[np.ix_(q[qi], g)], np.float32))
        A = _per_animal_max(Sq, labels, n)
        imp_mean = np.bincount(labels, ref["impostor"], minlength=n) / np.bincount(labels, minlength=n)
        a_index = {a: k for k, a in enumerate(animals)}
        logG = lambda x: _log_kde(ref["G"], x, ref["hG"])  # noqa: E731
        logI = lambda x: _log_kde(ref["I"], x, ref["hI"])  # noqa: E731
        top_all = A.max(1)
        out[qi, 12] = logG(top_all) - logI(top_all)
        for j in range(3):
            idx = np.array([a_index.get(names[r, j], -1) if isinstance(names[r, j], str) else -1 for r in qi])
            ok = idx >= 0
            if not ok.any():
                continue
            rows, k = qi[ok], idx[ok]
            s = A[np.flatnonzero(ok), k]
            lg, li = logG(s), logI(s)
            own = np.empty(len(s))
            nown = np.zeros(len(s))
            for t, (a, x) in enumerate(zip(k, s)):
                pts = ref["genuine"][(labels == a) & ref["has"]]
                nown[t] = len(pts)
                mix = np.log(OPENSET_SHRINK) + lg[t]
                if len(pts):
                    mix = np.logaddexp(mix, np.log(len(pts)) + _log_kde(pts, x, ref["hG"]))
                own[t] = mix - np.log(OPENSET_SHRINK + len(pts))
            out[rows, 4 * j] = lg - li
            out[rows, 4 * j + 1] = own - li
            out[rows, 4 * j + 2] = s - imp_mean[k]
            out[rows, 4 * j + 3] = np.log1p(nown)
    return np.clip(out, -50, 50)


def fit_placement(features, labels):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          random_state=0).fit(features, labels)


NEW_PRIOR = None   # if set (e.g. 0.311), rescale P(new) so its mean over the query set equals this (hurts)
BLEND_A, BLEND_SPOTS, BLEND_COS = 1.0, 15, 0.80   # v2.1b: P(new) <- a*P(new) + (1-a)*cluster mean


def cluster_blend(P: Photos, q, probs, a=None):
    """Blend each query's P(new) with the mean over its tight cluster of query photos (same species, linked by
    >= BLEND_SPOTS lined-up spots or cosine >= BLEND_COS); other classes rescaled to the remaining mass."""
    a = BLEND_A if a is None else a
    if a >= 1:
        return probs
    comp = np.full(len(q), -1)
    nxt = 0
    for sp in np.unique(P.species[q]):
        qi = np.flatnonzero(P.species[q] == sp)
        W = (P.C[np.ix_(q[qi], q[qi])] >= BLEND_SPOTS) | (P.Z[q[qi]] @ P.Z[q[qi]].T >= BLEND_COS)
        n, lab_ = connected_components(csr_matrix(W), directed=False)
        comp[qi] = lab_ + nxt
        nxt += n
    pn = probs[:, 0]
    mean = np.bincount(comp, pn) / np.bincount(comp)
    new = a * pn + (1 - a) * mean[comp]
    out = probs.copy()
    out[:, 1:] *= ((1 - new) / np.maximum(1 - pn, 1e-9))[:, None]
    out[:, 0] = new
    return out


def adjust_new_prior(probs, target):
    """Label-shift correction: multiply the odds of P(new) by one factor r (found by bisection) so the mean
    P(new) over all queries equals `target`; the other classes keep their ratios (Saerens et al., 2002)."""
    p = np.clip(probs[:, 0], 1e-6, 1 - 1e-6)
    lo, hi = 1e-3, 1e3
    for _ in range(60):
        r = np.sqrt(lo * hi)
        m = (r * p / (r * p + 1 - p)).mean()
        lo, hi = (r, hi) if m < target else (lo, r)
    pn = r * p / (r * p + 1 - p)
    out = probs.copy()
    out[:, 1:] *= ((1 - pn) / np.maximum(1 - p, 1e-9))[:, None]
    out[:, 0] = pn
    return out


def predict(model, names, features):
    probs = np.zeros((len(features), new_placement.N_CLASSES))
    probs[:, model.classes_.astype(int)] = model.predict_proba(features)
    if NEW_PRIOR is not None:
        probs = adjust_new_prior(probs, NEW_PRIOR)
    return new_placement.make_predictions(names, probs), probs


def run_split(P: Photos, q, g, truth=None):
    """Rank + features for one query set; labels too when truth is given."""
    names, scores, detail = rank(P, q, g)
    feats = placement_features(P, q, g, names, scores, detail)
    labels = None if truth is None else new_placement.training_labels(names, truth)
    return names, scores, feats, labels


__all__ = ["Photos", "rank", "run_split", "fit_placement", "predict", "NEW"]
