"""Run from the repository root:  python3 scripts/50_failure_breakdown.py

Who are the known queries whose right animal is outside the top 4 (v1.6 ranking)?

Compares them with known queries ranked 1st, seeds 100-102 (31/31 split).
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT / "src"))
from reid.data import NEW, SiftStore, cosine, load_global_features, load_tables, unit_length
from reid.models import v2_lda
from reid.validation import make_split, near_duplicate_groups

train, _ = load_tables()
Z = unit_length(load_global_features(train.id)); ids = train.identity.to_numpy(); sp = train.species.to_numpy()
vp = train.viewpoint.fillna("(missing)").to_numpy(); img = train.id.to_numpy()
SIDE = {"left": "L", "frontleft": "L", "backleft": "L", "right": "R", "frontright": "R", "backright": "R"}
side = np.array([SIDE.get(v, "-") for v in vp])
groups = near_duplicate_groups(ids, Z)
store = SiftStore("train")
nkp = np.array([len(store.get(i)[0]) for i in img])

rows = []
for seed in [100, 101, 102]:
    s = make_split(train, groups, seed, new_share={"hyena": .31, "leopard": .31})
    q, g = s.query, s.gallery
    proj = v2_lda.fit_projectors(Z[g], ids[g], sp[g], 512, 128)
    Pq, Pg = v2_lda.project(Z[q], sp[q], proj), v2_lda.project(Z[g], sp[g], proj)
    for k in ["hyena", "leopard"]:
        qi = np.flatnonzero((sp[q] == k) & (s.truth != NEW))
        gl = np.flatnonzero(sp[g] == k); gi = g[gl]
        S = 0.5 * cosine(Z[q[qi]], Z[gi]) + 0.5 * cosine(Pq[qi], Pg[gl])
        animals = np.unique(ids[gi]); best = np.zeros((len(qi), len(animals)))
        for c, a in enumerate(animals):
            best[:, c] = S[:, ids[gi] == a].max(1)
        order = np.argsort(-best, axis=1)
        for r, j in enumerate(qi):
            t = s.truth[j]; qr = q[j]; m = ids[gi] == t
            rank = int(np.flatnonzero(animals[order[r]] == t)[0]) + 1
            rows.append(dict(
                seed=seed, species=k, rank=rank, viewpoint=vp[qr],
                same_side=(side[qr] != "-") and bool(np.any(m & (side[gi] == side[qr]))),
                same_view=bool(np.any(m & (vp[gi] == vp[qr]))),
                n_photos=int(m.sum()), n_groups=len(np.unique(groups[gi][m])),
                keypoints=int(nkp[qr]), true_sim=float(S[r, m].max()), best_sim=float(best[r].max())))
df = pd.DataFrame(rows)
df["outside_top4"] = df["rank"] > 4
hit, miss = df[df["rank"] == 1], df[df.outside_top4]
print(f"known queries: {len(df)}; right animal 1st {len(hit)/len(df):.1%}; outside top 4 {len(miss)/len(df):.1%}\n")
def share(col, f):
    return f"{f(hit[col]):.2f} vs {f(miss[col]):.2f}"
print("                                   ranked 1st   outside top 4")
for label, fn in [
    ("hyena share", lambda d: (d.species == "hyena").mean()),
    ("catalogue has same-view photo", lambda d: d.same_view.mean()),
    ("left/right query, same side in catalogue", lambda d: d[d.viewpoint.map(lambda v: v in SIDE)].same_side.mean()),
    ("median catalogue photos of the animal", lambda d: d.n_photos.median()),
    ("animal has 1-2 catalogue photos", lambda d: (d.n_photos <= 2).mean()),
    ("animal's photos from ONE occasion (group)", lambda d: (d.n_groups == 1).mean()),
    ("query has < 50 keypoints", lambda d: (d.keypoints < 50).mean()),
    ("viewpoint missing / up / down / front / back", lambda d: d.viewpoint.isin(["(missing)", "up", "down", "front", "back"]).mean()),
    ("median similarity to the right animal", lambda d: d.true_sim.median()),
]:
    print(f"  {label:<46} {fn(hit):>10.2f}   {fn(miss):>10.2f}")
print("\noutside-top-4 cases, by main cause (first that applies):")
def cause(r):
    if not r.same_view: return "no catalogue photo with the same viewpoint"
    if r.n_photos <= 2: return "animal has only 1-2 catalogue photos"
    if r.n_groups == 1: return "all catalogue photos from one occasion"
    if r.keypoints < 50: return "few keypoints"
    return "same view available, several occasions (descriptor just misses)"
print(miss.apply(cause, axis=1).value_counts(normalize=True).map("{:.0%}".format).to_string())
print("\nby species:", miss.species.value_counts(normalize=True).map("{:.0%}".format).to_dict())
