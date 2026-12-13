"""Evidence for the validation split design (D-004 -> D-012 in notes/PROJECT.md).

Run from the repository root:

    python3 scripts/02_check_validation_split.py

Question (plain language): "If we hide part of the training data and pretend
it is the test set, does the hidden part look like the real test set?"

We can't compare labels (the test has none), but we can compare something that
needs no labels: for each query photo, how similar is its closest photo in the
reference set ("gallery")? A realistic split should give the same profile as
real test -> train.

Designs compared, all using the real split code (src/reid/validation.py) with
the per-species new-animal shares (40% hyena, 60% leopard):
    A. random photos          - every photo is its own group
    B. near-duplicate groups  - photos of one animal with similarity > TAU are
                                hidden together (TAU = 0.80 / 0.85 / 0.90)
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import cosine, load_global_features, load_tables, unit_length  # noqa: E402
from reid.validation import make_split, near_duplicate_groups  # noqa: E402

SEEDS = [0, 1, 2]

train, test = load_tables()
Ztr = unit_length(load_global_features(train.id))
Zte = unit_length(load_global_features(test.id))
sp_tr, sp_te = train.species.to_numpy(), test.species.to_numpy()
ids = train.identity.to_numpy()


def best_match(Zq, sp_q, Zg, sp_g):
    S = cosine(Zq, Zg)
    S[sp_q[:, None] != sp_g[None, :]] = -np.inf
    return S.max(axis=1)


def describe(v):
    return (f"p10={np.quantile(v, .1):.3f} median={np.median(v):.3f} "
            f"p90={np.quantile(v, .9):.3f} >0.8={np.mean(v > .8):5.1%} >0.9={np.mean(v > .9):4.1%}")


print("Best-match similarity of each query to the gallery (same species only)")
print(f"{'REAL TEST -> TRAIN':28s} {describe(best_match(Zte, sp_te, Ztr, sp_tr))}")
designs = [("A random photos", np.arange(len(train)))]
for tau in [0.80, 0.85, 0.90]:
    designs.append((f"B groups, TAU={tau:.2f}", near_duplicate_groups(ids, Ztr, tau)))
for name, groups in designs:
    vals = []
    for seed in SEEDS:
        s = make_split(train, groups, seed)
        vals.append(best_match(Ztr[s.query], sp_tr[s.query], Ztr[s.gallery], sp_tr[s.gallery]))
    print(f"{name:28s} {describe(np.concatenate(vals))}")
