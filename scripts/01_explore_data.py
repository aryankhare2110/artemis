"""Exploratory data analysis (EDA) for the Wildlife Re-Identification project.

Run from the repository root:

    python3 scripts/01_explore_data.py

What it does (plain language):
  * checks which data files exist and how they fit together,
  * counts species, viewpoints and identities, and finds missing values,
  * looks at the 2,152-number "global descriptor" for every image,
  * runs a quick sanity check: "is the most similar training image usually
    the same animal?" (this is NOT our model, just a check of the features),
  * roughly estimates how many test images might be new individuals,
  * summarises the SIFT keypoints (counts per image, locations).

Results are printed to the screen. The findings are written up in
notes/PROJECT.md ("Data findings"). One figure is saved:
figures/best_match_similarity.png.

Libraries used: numpy, pandas, matplotlib (all on the course's allowed list).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import SiftStore  # noqa: E402

DATA = ROOT / "reid_student_data_main"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Files the problem statement (problem-statements.pdf, p. 9) says we should have.
EXPECTED_FILES = [
    "train.csv",
    "test.csv",
    "miewid_features.npy",
    "miewid_ids.csv",
    "sift_features_train.npz",
    "sift_features_test.npz",
    "sample_submission.csv",
]
# Viewpoint values listed in the PDF (p. 10).
KNOWN_VIEWPOINTS = [
    "left", "right", "front", "back", "frontleft",
    "frontright", "backleft", "backright", "up", "down",
]

# Plot colours (first three slots of a colour-blind-checked palette).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK, "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "font.size": 10, "figure.dpi": 120,
})

def say(*parts) -> None:
    print(" ".join(str(p) for p in parts))


def header(title: str) -> None:
    say("")
    say("=" * 78)
    say(title)
    say("=" * 78)


def pct(n: float, d: float) -> str:
    return f"{n:,} ({100 * n / d:.1f}%)" if d else f"{n:,}"


# --------------------------------------------------------------------------
# 1. Files
# --------------------------------------------------------------------------
header("1. FILES")
for name in EXPECTED_FILES:
    p = DATA / name
    if p.is_dir():   # a downloaded .npz can be auto-unzipped into a folder of .npy files
        size = sum(f.stat().st_size for f in p.iterdir())
        n_files = sum(1 for _ in p.iterdir())
        say(f"  [present] {name:28s} {size / 1e6:8.1f} MB  "
            f"(unzipped folder of {n_files:,} .npy files, not a single .npz)")
    elif p.exists():
        say(f"  [present] {name:28s} {p.stat().st_size / 1e6:8.1f} MB")
    else:
        say(f"  [MISSING] {name:28s} (listed in the problem statement, not in the repo)")
extra = sorted(f.name for f in DATA.iterdir() if f.name not in EXPECTED_FILES)
say("  Other files in data folder:", extra if extra else "none")

# keep_default_na=False + explicit na_values so only truly empty cells become NaN
# (protects against an identity or viewpoint string like "NA" being read as missing).
read = dict(dtype=str, keep_default_na=False, na_values=[""])
train = pd.read_csv(DATA / "train.csv", **read)
test = pd.read_csv(DATA / "test.csv", **read)
sub = pd.read_csv(DATA / "sample_submission.csv", **read)
feat_ids = pd.read_csv(DATA / "miewid_ids.csv", **read)
X = np.load(DATA / "miewid_features.npy", allow_pickle=False)

# --------------------------------------------------------------------------
# 2. Table shapes and missing values
# --------------------------------------------------------------------------
header("2. TABLE SHAPES AND MISSING VALUES")
for name, df in [("train.csv", train), ("test.csv", test),
                 ("sample_submission.csv", sub), ("miewid_ids.csv", feat_ids)]:
    say(f"  {name:22s} rows={len(df):,}  columns={list(df.columns)}")
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            say(f"      missing in '{col}': {pct(n_missing, len(df))}")
say(f"  miewid_features.npy     shape={X.shape} dtype={X.dtype}")

# --------------------------------------------------------------------------
# 3. How the files fit together (ids)
# --------------------------------------------------------------------------
header("3. HOW THE FILES FIT TOGETHER (IDS)")
say("  train ids unique:", train.id.is_unique, "| all start with 'tr_':",
    train.id.str.startswith("tr_").all())
say("  test ids unique: ", test.id.is_unique, "| all start with 'te_':",
    test.id.str.startswith("te_").all())
say("  train/test id overlap:", len(set(train.id) & set(test.id)))
say("  feature rows == number of ids in miewid_ids.csv:", X.shape[0] == len(feat_ids))
say("  miewid_ids == train ids + test ids (as sets):",
    set(feat_ids.id) == set(train.id) | set(test.id))
same_order = list(feat_ids.id) == list(train.id) + list(test.id)
say("  miewid_ids order == train.csv order then test.csv order:", same_order)
say("  sample_submission ids == test ids (as sets):", set(sub.id) == set(test.id))
say("  sample_submission predictions values:", sub.predictions.value_counts().to_dict())

row_of = pd.Series(np.arange(len(feat_ids)), index=feat_ids.id)
Xtr = X[row_of[train.id].to_numpy()]
Xte = X[row_of[test.id].to_numpy()]

# --------------------------------------------------------------------------
# 4. Species and viewpoint
# --------------------------------------------------------------------------
header("4. SPECIES AND VIEWPOINT")
for name, df in [("train", train), ("test", test)]:
    vc = df.species.value_counts(dropna=False)
    say(f"  {name} species:", ", ".join(f"{k}={pct(v, len(df))}" for k, v in vc.items()))

prefix = train.identity.str[:3]
say("  identity prefix vs species (train):")
say("   ", pd.crosstab(train.species, prefix).to_string().replace("\n", "\n    "))

vp_tab = pd.DataFrame({
    "train": train.viewpoint.fillna("(missing)").value_counts(),
    "test": test.viewpoint.fillna("(missing)").value_counts(),
}).fillna(0).astype(int)
vp_tab["train_%"] = (100 * vp_tab.train / len(train)).round(1)
vp_tab["test_%"] = (100 * vp_tab.test / len(test)).round(1)
say("  viewpoint counts:")
say("   ", vp_tab.sort_values("train", ascending=False).to_string().replace("\n", "\n    "))
unknown_vp = set(train.viewpoint.dropna()) | set(test.viewpoint.dropna())
unknown_vp -= set(KNOWN_VIEWPOINTS)
say("  viewpoint values not in the PDF's list:", sorted(unknown_vp) or "none")
say("  viewpoint by species (train):")
say("   ", pd.crosstab(train.viewpoint.fillna("(missing)"), train.species)
    .to_string().replace("\n", "\n    "))
say("  viewpoint by species (test):")
say("   ", pd.crosstab(test.viewpoint.fillna("(missing)"), test.species)
    .to_string().replace("\n", "\n    "))

# --------------------------------------------------------------------------
# 5. Identities
# --------------------------------------------------------------------------
header("5. IDENTITIES (TRAIN ONLY)")
per_id = train.groupby("identity").size()
id_species = train.groupby("identity").species.agg(lambda s: s.unique().tolist())
say("  identities with more than one species label:",
    int((id_species.str.len() > 1).sum()))
bins = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 10**9)]
for sp in ["hyena", "leopard", None]:
    ids_sp = per_id if sp is None else per_id[train.groupby("identity").species.first() == sp]
    label = sp or "both"
    say(f"  [{label}] identities={len(ids_sp):,}  images={int(ids_sp.sum()):,}  "
        f"images/identity: median={ids_sp.median():.0f} mean={ids_sp.mean():.1f} "
        f"max={ids_sp.max()}")
    for lo, hi in bins:
        m = (ids_sp >= lo) & (ids_sp <= hi)
        name = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10**9 else f"{lo}+")
        say(f"      identities with {name:>5s} images: {pct(int(m.sum()), len(ids_sp)):>14s}"
            f"   -> holding {pct(int(ids_sp[m].sum()), int(ids_sp.sum()))} of images")
say("  10 largest identities:", per_id.sort_values(ascending=False).head(10).to_dict())

# Viewpoints per identity: matters because a left flank and a right flank of the
# same animal show different spots.
vp_per_id = train.dropna(subset=["viewpoint"]).groupby("identity").viewpoint.nunique()
multi = per_id[per_id >= 2].index
say("  among identities with >=2 images: number of distinct viewpoints:")
say("   ", vp_per_id.reindex(multi).fillna(0).astype(int).value_counts().sort_index()
    .to_dict())
has_lr = train[train.identity.isin(multi)].groupby("identity").viewpoint.agg(
    lambda s: {"left", "right"} <= set(s.dropna()))
say(f"  identities (>=2 images) that have BOTH a left and a right image: "
    f"{pct(int(has_lr.sum()), len(multi))}")

# --------------------------------------------------------------------------
# 6. Global descriptor (miewid_features.npy)
# --------------------------------------------------------------------------
header("6. GLOBAL DESCRIPTOR (2,152 NUMBERS PER IMAGE)")
finite = np.isfinite(X)
say("  non-finite values (NaN/inf):", int((~finite).sum()))
norms = np.linalg.norm(X, axis=1)
say(f"  row length (L2 norm): min={norms.min():.4f} median={np.median(norms):.4f} "
    f"max={norms.max():.4f}  -> rows already unit length: {np.allclose(norms, 1, atol=1e-3)}")
say(f"  all-zero rows: {int((norms == 0).sum())}")
say(f"  value range: min={X.min():.4f} max={X.max():.4f} mean={X.mean():.5f}")
dim_std = X.std(axis=0)
say(f"  per-dimension std: min={dim_std.min():.5f} median={np.median(dim_std):.5f} "
    f"max={dim_std.max():.5f}; dims with std < 1e-6: {int((dim_std < 1e-6).sum())}")
frac_zero = (X == 0).mean()
say(f"  fraction of exact zeros in the matrix: {frac_zero:.3%}")
# Exact duplicate rows
_, first_idx, counts = np.unique(X, axis=0, return_index=True, return_counts=True)
say(f"  exact duplicate feature rows: {int((counts > 1).sum())} groups, "
    f"{int(counts[counts > 1].sum())} rows involved")

# Normalise to unit length so a dot product equals cosine similarity
# (1 = pointing the same way, 0 = unrelated).
def unit(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(n == 0, 1, n)


def cos_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between unit-length rows of a and b.

    On macOS, numpy's Apple Accelerate backend raises false "divide by zero /
    overflow" warnings in matmul. We checked: results are finite and match a
    float64 computation to ~2e-6, so the warnings are silenced here.
    """
    with np.errstate(all="ignore"):
        return a @ b.T

Ztr, Zte = unit(Xtr.astype(np.float32)), unit(Xte.astype(np.float32))

# --------------------------------------------------------------------------
# 7. Sanity check: is the most similar training image usually the same animal?
#    "Leave-one-out": treat each training image as a query, search the OTHER
#    training images of the same species.
# --------------------------------------------------------------------------
header("7. SANITY CHECK OF THE FEATURES (LEAVE-ONE-OUT ON TRAIN)")
sp_tr = train.species.to_numpy()
sp_te = test.species.to_numpy()
ids_tr = train.identity.to_numpy()
n_imgs_of_id = train.identity.map(per_id).to_numpy()

S = cos_sim(Ztr, Ztr)
np.fill_diagonal(S, -np.inf)                    # can't match yourself
S[sp_tr[:, None] != sp_tr[None, :]] = -np.inf    # only same species

nn = S.argmax(axis=1)
max_sim_tr = S[np.arange(len(S)), nn]
known_q = n_imgs_of_id >= 2       # its identity still exists in the rest of train
top1_correct = ids_tr[nn] == ids_tr
# "What if this animal were new?": hide EVERY image of the query's own animal and
# take the best similarity to anybody else. Works for all 7,163 queries (using only
# the few true singletons would give just 3 hyenas).
same_id = ids_tr[:, None] == ids_tr[None, :]
max_sim_if_new = np.where(same_id, -np.inf, S).max(axis=1)
del same_id

# Identity-level top-5 ranking (best image per identity) to get a MAP@5 feel.
K_NEIGH = 300
part = np.argpartition(-S, K_NEIGH, axis=1)[:, :K_NEIGH]
order = np.take_along_axis(part, np.argsort(-np.take_along_axis(S, part, 1), 1), 1)
ap = np.zeros(len(S))
for i in np.where(known_q)[0]:
    seen: list[str] = []
    for j in order[i]:
        lab = ids_tr[j]
        if lab not in seen:
            seen.append(lab)
            if len(seen) == 5:
                break
    if ids_tr[i] in seen:
        ap[i] = 1 / (seen.index(ids_tr[i]) + 1)

for sp in ["hyena", "leopard", None]:
    m = known_q & ((sp_tr == sp) if sp else True)
    say(f"  [{sp or 'both'}] queries whose animal has another train image: {m.sum():,}  "
        f"top-1 same animal: {top1_correct[m].mean():.3f}  "
        f"MAP@5 (ignoring new_individual): {ap[m].mean():.3f}")
same_vp_nn = train.viewpoint.to_numpy()[nn] == train.viewpoint.to_numpy()
say(f"  top-1 neighbour has the same viewpoint as the query: {same_vp_nn[known_q].mean():.3f}")
for sp in ["hyena", "leopard", None]:
    m = (sp_tr == sp) if sp else np.ones(len(sp_tr), bool)
    say(f"  [{sp or 'both'}] median best similarity: animal seen before="
        f"{np.median(max_sim_tr[known_q & m]):.3f}, "
        f"animal hidden (acts like 'new')={np.median(max_sim_if_new[m]):.3f}")
for t in [0.5, 0.55, 0.6, 0.65]:
    kn_below = (max_sim_tr[known_q] < t).mean()
    new_above = (max_sim_if_new >= t).mean()
    say(f"  threshold {t:.2f}: known animals wrongly below it={kn_below:.1%}, "
        f"hidden animals wrongly above it={new_above:.1%}")

# --------------------------------------------------------------------------
# 8. Test vs train: how similar is each test image to its closest train image?
# --------------------------------------------------------------------------
header("8. TEST vs TRAIN SIMILARITY (ROUGH 'HOW MANY ARE NEW?' ESTIMATE)")
St = cos_sim(Zte, Ztr)
St[sp_te[:, None] != sp_tr[None, :]] = -np.inf
max_sim_te = St.max(axis=1)
for sp in ["hyena", "leopard", None]:
    m = (sp_te == sp) if sp else np.ones(len(sp_te), bool)
    v = max_sim_te[m]
    say(f"  [{sp or 'both'}] test best-match similarity: median={np.median(v):.3f} "
        f"p10={np.quantile(v, .1):.3f} p90={np.quantile(v, .9):.3f}")

say("  Rough estimate of the fraction of test images that are new individuals.")
say("  Logic: test = mix of 'known-like' and 'new-like' images. For a threshold t,")
say("  frac_test_below(t) = p*frac_new_below(t) + (1-p)*frac_known_below(t); solve for p.")
say("  ('known' = leave-one-out on train; 'new' = same but with the whole animal hidden.)")
say("  CAVEAT: assumes test 'known' images look like train leave-one-out queries,")
say("  which is only approximately true. Treat as a ballpark, not a fact.")
for sp in ["hyena", "leopard", None]:
    mt = (sp_te == sp) if sp else np.ones(len(sp_te), bool)
    mk = known_q & ((sp_tr == sp) if sp else True)
    mn = (sp_tr == sp) if sp else np.ones(len(sp_tr), bool)
    ests = []
    for t in [0.45, 0.5, 0.55, 0.6, 0.65]:
        f_te = (max_sim_te[mt] < t).mean()
        f_new = (max_sim_if_new[mn] < t).mean()
        f_kn = (max_sim_tr[mk] < t).mean()
        ests.append((f_te - f_kn) / (f_new - f_kn))
    say(f"  [{sp or 'both'}] estimated new fraction at t=0.45..0.65: "
        + ", ".join(f"{e:.2f}" for e in ests))

# Test images that look like each other (the same new animal can appear several times).
Stt = cos_sim(Zte, Zte)
np.fill_diagonal(Stt, -np.inf)
Stt[sp_te[:, None] != sp_te[None, :]] = -np.inf
max_tt = Stt.max(axis=1)
closer_to_test = max_tt > max_sim_te
say(f"  test images whose closest image overall is ANOTHER TEST image: "
    f"{pct(int(closer_to_test.sum()), len(test))}")

# --------------------------------------------------------------------------
# 9. Near-duplicates: train photos look much more like each other than test
#    photos look like train photos. Important for designing validation.
# --------------------------------------------------------------------------
header("9. NEAR-DUPLICATES AND DIFFICULTY BY IDENTITY SIZE")
for t in [0.8, 0.85, 0.9, 0.95]:
    say(f"  best similarity > {t:.2f}: train leave-one-out {np.mean(max_sim_tr > t):6.1%}"
        f"   test->train {np.mean(max_sim_te > t):6.1%}")
say("  (If test photos were like train photos, test->train would be at least")
say("   ~(1 - new fraction) x the train number. It is far lower, so test photos")
say("   probably come from different occasions than train photos of the same animal.)")
say("  leave-one-out top-1 accuracy by how many train images the animal has:")
for lo, hi in [(2, 2), (3, 5), (6, 10), (11, 50), (51, 10**9)]:
    k = (n_imgs_of_id >= lo) & (n_imgs_of_id <= hi)
    name = f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
    say(f"    {name:>6s} images: queries={k.sum():5,d}  top-1={top1_correct[k].mean():.3f}  "
        f"median best sim={np.median(max_sim_tr[k]):.3f}")

# --------------------------------------------------------------------------
# 10. SIFT keypoints
# --------------------------------------------------------------------------
header("10. SIFT KEYPOINTS")
rows = []
for split, df in [("train", train), ("test", test)]:
    store = SiftStore(split, DATA)
    expected = {f"{i}_{k}" for i in df.id for k in ("xy", "desc")}
    found = store.keys()
    say(f"  {split}: every id has _xy and _desc: {expected <= found}; "
        f"missing={len(expected - found)} extra={len(found - expected)}")
    for i, sp, vp in zip(df.id, df.species, df.viewpoint):
        xy, desc = store.get(i)
        ok = (xy.ndim == 2 and xy.shape[1] == 2 and desc.ndim == 2 and desc.shape[1] == 128
              and len(xy) == len(desc) and xy.dtype == np.float32 and desc.dtype == np.uint8)
        n = len(xy)
        rows.append(dict(split=split, species=sp, viewpoint=vp, n=n, shape_ok=ok,
                         finite=bool(np.isfinite(xy).all()),
                         xmax=xy[:, 0].max() if n else np.nan,
                         ymax=xy[:, 1].max() if n else np.nan,
                         xymin=xy.min() if n else np.nan,
                         shared_loc=n - len(np.unique(xy, axis=0)) if n else 0))
kp = pd.DataFrame(rows)
say(f"  all arrays have the PDF's shapes/dtypes (n x 2 float32, n x 128 uint8): "
    f"{kp.shape_ok.all()};  all locations finite: {kp.finite.all()}")
say(f"  keypoints per image: min={kp.n.min()} median={kp.n.median():.0f} max={kp.n.max()}  "
    f"(images with more than 500: {(kp.n > 500).sum():,})")
for (split, sp), g in kp.groupby(["split", "species"]):
    say(f"  [{split:5s} {sp:7s}] images={len(g):5,d}  mean={g.n.mean():5.1f}  "
        f"<500: {np.mean(g.n < 500):5.1%}  <50: {np.mean(g.n < 50):5.1%}  "
        f"none: {(g.n == 0).sum():3d}")
for split, g in kp.groupby("split"):
    say(f"  [{split:5s} all    ] <500: {np.mean(g.n < 500):5.1%}  <50: {np.mean(g.n < 50):5.1%}"
        f"  none: {(g.n == 0).sum()}")
say("  by viewpoint (train+test): images, mean keypoints, share with <50")
vp_kp = (kp.assign(viewpoint=kp.viewpoint.fillna("(missing)"), lt50=kp.n < 50)
         .groupby(["species", "viewpoint"]).agg(images=("n", "size"), mean_kp=("n", "mean"),
                                                 share_lt50=("lt50", "mean")).round(2))
say("   ", vp_kp.to_string().replace("\n", "\n    "))
say(f"  locations: smallest coordinate={kp.xymin.min():.1f}, largest x={kp.xmax.max():.1f}, "
    f"largest y={kp.ymax.max():.1f}  (PDF: longer side of cut-out <= 512 px)")
say(f"  keypoints sharing an (x, y) position with another keypoint of the same image: "
    f"{kp.shared_loc.sum() / kp.n.sum():.1%} (different descriptors; normal for SIFT, "
    f"one spot can get several orientations)")

# --------------------------------------------------------------------------
# Figure: best-match similarity distributions (the one figure we keep)
# --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 3.8))
b = np.linspace(min(max_sim_if_new.min(), max_sim_te.min()), 1, 60)
ax.hist(max_sim_tr[known_q], bins=b, density=True, histtype="step", lw=2, color=BLUE,
        label="train, animal seen before (leave-one-out)")
ax.hist(max_sim_if_new, bins=b, density=True, histtype="step", lw=2, color=ORANGE,
        label="train, whole animal hidden (acts like new)")
ax.hist(max_sim_te, bins=b, density=True, histtype="step", lw=2, color=AQUA,
        label="test (unknown mix)")
ax.set_xlabel("cosine similarity to the closest training image (same species)")
ax.set_ylabel("density")
ax.set_title("Test photos match train less closely than train photos match each other",
             loc="left", color=INK, fontsize=10)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "best_match_similarity.png")

say("")
say("Figure written to", (OUT / "best_match_similarity.png").relative_to(ROOT))
