"""Where does v2.2 lose MAP@5 points on the test-like (thinned) ruler?

Input: the per-query dump written by
    python3 ../scripts/03_validate.py --version v2.2 --thin-report 3 --thin-tune 3 --dump cache/dump_v2.2_thin3.pkl
Usage:
    python3 scripts/40_analyse_failures_v2_1.py cache/dump_v2.2_thin3.pkl
Weights: each report split's species blocks are weighted to the test's species mix, splits averaged.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

NEW = "new_individual"
MIX = {"leopard": 0.564, "hyena": 0.436}

d = pd.read_pickle(sys.argv[1])
d["new"] = d.truth == NEW
d["w"] = d.sp.map(MIX) / d.groupby(["fold", "sp"]).sp.transform("size") / d.fold.nunique()
d["loss"] = 1 - d.pts


def true_pos(r):
    return r.guesses.index(r.truth) + 1 if r.truth in r.guesses else 99


d["true_pos"] = d.apply(true_pos, axis=1)
named_rank = d.apply(lambda r: ([x for x in r.guesses if x != NEW].index(r.truth) + 1)
                     if (not r.new and r.truth in r.guesses) else 99, axis=1)
d["named_rank"] = named_rank


def bucket(r):
    if r.new:
        return "new: new_individual not 1st" if r.new_pos > 1 else "ok"
    if r.named_rank > 4:
        return "known: animal not in our 4 names"
    if r.new_pos <= r.named_rank:
        return "known: new_individual placed above it"
    return "known: named 2nd-4th" if r.named_rank > 1 else "ok"


d["bucket"] = d.apply(bucket, axis=1)
print(f"weighted MAP@5 {(d.pts * d.w).sum():.4f} over {len(d)} queries ({d.fold.nunique()} splits); "
      f"lost {(d.loss * d.w).sum():.4f}\n")
t = d.groupby(["bucket", "sp"]).apply(lambda x: pd.Series({"share of queries": x.w.sum(), "points lost": (x.loss * x.w).sum()}))
print(t.round(4), "\n")
k = d[~d.new]

print("== known, animal not in our 4 names ==")
m = k[k.named_rank > 4]
print(f"{len(m)} ({len(m) / len(k):.1%} of known) | same side in catalogue {m.same_side.mean():.2f} | <=2 catalogue photos "
      f"{(m.n_gal <= 2).mean():.2f} | true spots >=8 {(m.true_spots >= 8).mean():.2f} | median true cos {m.true_cos.median():.3f}")
print("  by species:", m.sp.value_counts().to_dict(), "| by view:", m.view.value_counts().head(5).to_dict())
for lo, hi in ((-1, .3), (.3, .4), (.4, .5), (.5, .6), (.6, 1.1)):
    mm = m[(m.true_cos > lo) & (m.true_cos <= hi)]
    print(f"  true cos ({lo},{hi}]: {len(mm):4d}  same side {mm.same_side.mean():.2f}  spots>=8 {(mm.true_spots >= 8).mean():.2f}")

print("\n== known, new_individual placed above a correct name ==")
m = k[(k.named_rank <= 4) & (k.new_pos <= k.named_rank)]
print(f"{len(m)} ({len(m) / len(k):.1%} of known) | named 1st among them {(m.named_rank == 1).mean():.2f} | "
      f"P(new) median {m.p_new.median():.2f} | top-1 spots >=8 {(m.top1_spots >= 8).mean():.2f} | "
      f"<=2 catalogue photos {(m.n_gal <= 2).mean():.2f} | same side {m.same_side.mean():.2f}")
print(f"  spots of the true animal: median {m.true_spots.median():.0f}; >=15: {(m.true_spots >= 15).mean():.2f}")
print(f"  has a query look-alike (>=10 spots to another query): {(m.qq_spots >= 10).mean():.2f} "
      f"(all known: {(k.qq_spots >= 10).mean():.2f}, new: {(d[d.new].qq_spots >= 10).mean():.2f})")

print("\n== new, new_individual not 1st ==")
m = d[d.new & (d.new_pos > 1)]
print(f"{len(m)} ({len(m) / d.new.sum():.1%} of new) | P(new) median {m.p_new.median():.2f} | top-1 spots >=8 "
      f"{(m.top1_spots >= 8).mean():.2f} | >=15 {(m.top1_spots >= 15).mean():.2f}")

print("\n== by species ==")
for sp in ("hyena", "leopard"):
    ks, ns = k[k.sp == sp], d[d.new & (d.sp == sp)]
    print(f"  {sp:8s} known named-1st {(ks.named_rank == 1).mean():.3f}  in-4 {(ks.named_rank <= 4).mean():.3f}  "
          f"known pts {ks.pts.mean():.3f} | new 1st {(ns.new_pos == 1).mean():.3f}  new pts {ns.pts.mean():.3f}")

print("\n== calibration of P(new) ==")
b = pd.cut(d.p_new, [0, .1, .3, .5, .7, .9, 1.0001])
print(d.groupby(b, observed=True).new.agg(["mean", "size"]).round(3).T)

perfect = np.where(d.new, 1.0, np.where(d.named_rank <= 4, 1 / d.named_rank.clip(upper=4), 0))
print(f"\nperfect new_individual placement with this ranking: {(perfect * d.w).sum():.4f}")
