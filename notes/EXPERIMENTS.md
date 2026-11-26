# Experiment log — v2.1 to v2.9

Continues `notes/PROJECT.md` §4 (v0–v1.8, then v2 / v2.1). Index: [experiments/README.md](../experiments/README.md).

Every number below is from the numpy / scikit-learn / LightGBM pipeline in `src/reid/` and `scripts/34_validate_v2.py`. Nothing here writes a Kaggle score locally; Kaggle public numbers are what we typed in after an upload.

**Ruler.** Unless stated otherwise: animal halves A/B, 31% new animals per species, near-duplicate groups at cosine **0.72**, placement tuned on seeds 0–9 of one half, reported on seeds 100–104 of the other. Written `A→B / B→A (mean)`. After v2.1's public score came back lower than this ruler, we **thin** the report set to at most 3 query photos per near-duplicate group (`--thin-report 3`). That is the test-like ruler used to pick v2.2 and v2.5.

---

## Starting point — v2.1 (sub-08)

v2.1 is LDA-fused ranking (v1.6) + learned `new_individual` placement (v1.4) + exhaustive same-species SIFT, plus the extras that were already kept:

1. **Exhaustive spots.** Every photo is matched to every same-species photo (`python3 -m reid.sift_allpairs`). Photo score = 0.5·cosine + 0.5·LDA cosine + 0.08·log(1+lined-up spots).
2. **Linked queries.** Test photos of the same species that share ≥10 spots or cosine ≥0.70 share ranking evidence.
3. **Pseudo-catalogue.** A query whose top animal has ≥10 lined-up spots with it becomes an extra catalogue photo of that animal; every query is re-scored against those extras (itself excluded).
4. **MLP blend + cluster/side placement inputs.**

Numpy validation (`scripts/34_validate_v2.py --version v2.1`): **0.8454 / 0.8655 (mean 0.8555)**. Public came back **≈ 0.84**, so the unthinned ruler was too easy.

---

## 1. The ruler was too self-similar

Label-free profile, real test vs the 0.72 ruler:

| | catalogue spots ≥8 | query–query spots ≥10 | query twin cosine ≥0.7 |
|---|---:|---:|---:|
| real test | 0.470 | 0.480 | 0.301 |
| ruler (0.72) | 0.434 | 0.574 | 0.453 |
| ruler thinned to ≤3 queries per group | 0.426 | 0.488 | 0.322 |

Thinning matches the test. On that ruler, with placement still trained unthinned:

| | A→B / B→A (mean) |
|---|---|
| v2 | 0.8397 / 0.8425 (**0.8411**) |
| v2.1 | 0.8482 / 0.8474 (**0.8478**) |

v2.1 thin 0.848 ↔ public ≈ 0.84. Later decisions use `--thin-report 3`.

Logs: `experiments/evidence/logs/nay_thin_v2.1_tune0.txt`, `nay_validate_v2.1.txt`.

---

## 2. Ranking, not placement, was the leftover error

Failure dump of thinned v2.2 (same picture as v2.1): score 0.866, lost 0.134 per photo.

- known animal not among our 4 names: **0.062 (46% of the loss)**
- `new_individual` placed above a correct name: 0.051 (38%)
- new animal, `new_individual` not 1st: 0.019 (14%)

Misses: 9.4% of known queries; median cosine to the true animal 0.27; 2% with ≥8 spots; 47% have a same-side catalogue photo. Perfect placement with this ranking would score **≈ 0.91**. So the next move is to re-order the candidate animals, not to tune the `new_individual` threshold again.

---

## 3. v2.2 — learned re-ranker (the actual jump)

This is not hyperparameter tuning of v2.1. It is a **second model**.

v2.1 already puts the true animal in the top 20 for most known queries (rank-1 ~82%, ranks 2–20 another ~13%). The hand-made score (fixed 0.5/0.5/0.08 mix) cannot weigh "this animal has 23 lined-up spots on one photo but a weak LDA cosine" against "this animal has a strong cosine and no spots". An earlier re-ranker (script 26) failed because it only saw summary scores. Exhaustive SIFT gives **every** candidate real spot evidence, so a listwise model has something to look at.

For each query, take v2.1's 20 best animals. Each candidate is a row of:

- v2.1 score, rank, gap to #1
- best raw cosine, best LDA cosine, mean of its 3 best photo scores
- best and 2nd-best spot counts, #photos with ≥4 / ≥8 spots
- pseudo-catalogue score, √MLP probability, linked-query mean, PLDA
- #photos, #same-side photos, species, left/right view

LightGBM `LGBMRanker` (LambdaRank, allowed gradient boosting) is trained on the 10 train splits of one animal half and applied to the other. Placement is **cross-fitted**: it is trained on lists re-ranked by a ranker that did not see those splits, so at test time it sees the same kind of list.

Known-query ranks under v2.1 vs + re-ranker:

| | rank-1 (A→B / B→A) | top-4 |
|---|---|---|
| v2.1 | 0.803 / 0.830 | 0.900 / 0.885 |
| **+ re-ranker** | **0.845 / 0.863** | **0.925 / 0.915** |

Full MAP@5, numpy, original 0.72 ruler: **0.8675 / 0.8781 (0.8728)** vs v2.1 0.8555.
Thinned: **0.8673 / 0.8678 (0.8676)** vs v2.1 0.8478. **+0.019**. That is the gain.

Frozen at 15 leaves, truncation 5, 400 trees. Nearby settings were 0.868–0.873; the idea is robust, the leaf/truncation pair is not the story.

**v2.2** = `src/reid/models/v2.py` (`fit_v22` / `predict_v22`). Submission `submissions/sub-09-v2.2-2026-11-25.csv`. Fallback upload.

Logs: `nay_validate_v2.2.txt`, `nay_thin_v2.2_tune0.txt`, `nay_make_v2.2.txt`.

---

## 4. Tries that did not beat v2.2

These are part of the journey. Each was a real change, scored on the same thinned ruler, and dropped because it did not beat v2.2. The code still runs them (`scripts/34_validate_v2.py --version v2.3` / `v2.4`, `--ranker-seeds 5`, `--new-prior`).

**v2.3 — 30 candidates instead of 20.** The true animal is sometimes ranked 21st–30th under v2.1, so a longer list might let the re-ranker rescue it. Thinned **0.8683** vs v2.2 **0.8676**. Noise. `submissions/sub-10-v2.3-2026-11-25.csv` kept as a backup; public **0.86**. Holdout: 0.88059, below v2.2's 0.88426. Log: `nay_thin_v2.3_tune0.txt`.

**Bagged re-ranker.** LightGBM samples 80% of rows and columns, so one seed is a bit noisy. Five seeds, scores averaged: **0.8664** vs single-seed 0.8676. Seed noise was already small. Log: `nay_thin_v2.2_bag5.txt`.

**P(new) prior.** Placement's mean P(new) is a bit above the 31% probe rate. Forcing it to 0.31 / 0.33 (or each split's true share): **0.863–0.865**. MAP prefers a slight "new" lean: putting `new_individual` 2nd when unsure costs little. Logs: `nay_prior_*.txt`.

**Opposite-flank evidence.** Known misses are often the other flank. Extra cross-side candidates plus a cross-side LDA score: **0.8682–0.8690**. At most +0.001; the left–right projection on these descriptors is weak.

**v2.4 — blend P(new) with the query-cluster mean.** Photos linked by strong spots or cosine should agree on new-vs-known. Blend 50/50: **0.8672** vs v2.2 0.8676. A first try looked like +0.002 and did not replicate. Log: `nay_thin_v2.4.txt`.

None of these replace v2.2. The next keep is a different idea (second catalogue pass), not another tweak of the list.

---

## 5. v2.5 — second pseudo-catalogue pass (small extra gain)

The first pseudo-catalogue (spot-based) was the only earlier change that moved the ranking *ceiling*. v2.2's placement model is a better judge of "is my top animal right?" than raw spot counts.

- **Pass 1** = v2.2 (cross-fitted on every train split).
- Photos with P(top-1 is right) ≥ 0.8: about **51%** of queries, **95%** of those actually right on the ruler. They join the catalogue labelled with pass-1's top animal.
- **Pass 2** rebuilds candidate features against that expanded catalogue and refits re-ranker + placement (still cross-fitted).

Thinned numpy (`scripts/34_validate_v2.py --version v2.5 --thin-report 3`): **0.8702 / 0.8698 (0.8700)** vs v2.2 0.8676. Better on both halves. **+0.002**.

**v2.5** = `fit_v25` / `predict_v25`. Submission `submissions/sub-12-v2.5-2026-11-25.csv`. Recommended upload; v2.2 is the fallback. Expected public ≈ 0.862 (thin − 0.008, calibrated on v2.1 and v2.3). v2.5 has not been scored on the local holdout.

Logs: `nay_thin_v2.5.txt`, `nay_make_v2.5.txt`.

---

## 6. v2.6 pairwise reranking

v2.6 learns pairwise preferences between the correct animal and strong rivals
from v2.5's second-pass shortlist. It blends those preferences with the original
LambdaRank score. The stock placement model chooses the slot for `new_individual`.

On the thinned ruler with rebuilt training SIFT, stock v2.5 scored **0.87100**
and v2.6 scored **0.87200**, a gain of **0.00100** over 9,118 query instances.
These are local validation results.
The [per-split scores](../experiments/v26_pairwise_thinned.csv) use the same rebuilt
cache for both versions.

---

## 7. v2.7 scratch novelty placement

v2.7 keeps v2.6's known-animal order and adds 52 scratch V8 features to the
cross-fitted second-pass placement model. They summarize descriptor agreement,
view and gallery support, verified keypoints, and unlabeled query neighbors.
On the ruler, the keypoint filter learns from the tuning animal half. The
submission generator fits it on the provided labeled training set.

| Variant | Weighted MAP@5 | Paired gain |
|---|---:|---:|
| Stock v2.5 rerun | 0.87117 | |
| Scratch novelty inputs | 0.87239 | +0.00122 |
| Pairwise reranking | 0.87241 | +0.00124 |
| v2.7, both changes | **0.87359** | **+0.00242** |

v2.7 improved both halves and seven of ten report splits. The combination was
selected after inspecting the individual transfers on this ruler, so the local
result is exploratory. See the [per-split results](../experiments/v27_scratch_transfer_thinned.csv).

`--sift-dir` accepts a directory containing the supplied `sift_features_train.npz`
and, for submission generation, `sift_features_test.npz`. Inlier caches for
submission generation must cover test-to-train and test-to-test pairs.

---

## 8. v2.8 placement probability blend

The pairwise-aware placement head trains on the final pairwise ordering. Each tuning
episode gets pairwise scores from rankers fitted on the opposite set of tuning
episodes. Placement sees five scores and four score gaps in addition to the
v2.7 features. Its training targets follow the pairwise candidate order.

On the cached thinned ruler, the placement-only trial scored **0.87441** against **0.87359** for v2.7
(**+0.00082**). It improved five of ten report splits, with most of the gain
from one animal half. v2.7 reached **0.86809** on the public leaderboard.
The placement-only trial scored **0.86587** publicly. [Per-split results](../experiments/v28_pairwise_placement_thinned.csv).

The released v2.8 averages the placement probabilities from v2.7 (80%) and the
pairwise-aware head (20%). The resulting probabilities select the slot for
new_individual by expected MAP@5. The four known-animal guesses keep their v2.7
order. The blend moved new_individual on 17 of 2,791 test rows and scored **0.87052**
publicly. Local weighted MAP@5 was **0.87383** versus **0.87359**, with seven split
wins, two losses, and one tie. [Blend results](../experiments/v28_placement_blend_thinned.csv).

---

## 9. v2.9 reverse-neighbour inputs for the re-ranker (final upload)

v2.9 = v2.8 plus five inputs for every candidate animal in the LambdaRank re-ranker (both passes). They are all
computed from the photo-score matrix v2.1 already builds. Nothing else changes. The aim is the largest
remaining loss: the true animal outside our 4 names, often pushed out by a "hub" animal that looks a bit
like everything.

| Input | Meaning |
|---|---|
| `csls` | best CSLS score 2·s − (query's mean of its 10 best catalogue scores) − (photo's mean of its best 1% of query scores). v2.0 used this for placement only |
| `rrank` | best reverse rank: where this query sits among all queries for the animal's photos, as a fraction (0 = closest) |
| `mutual` | log(1 + # of the animal's photos that are k-reciprocal neighbours of the query) |
| `claim` | log(1 + other queries whose current #1 is this animal, relative to an even share) |
| `sameside` | best photo score using only the animal's photos of the query's flank (−1 if none) |

The columns are appended after the existing 20, so the pairwise model and every index stay as they were.
Checked only on synthetic data with a stand-in ranker: it runs end to end and has 25 candidate columns
instead of 20.

**Result** (2026-11-26; thinned ruler, run on the same Mac for both versions: `experiments/evidence/logs/mac_thin_v2.8.txt`, `mac_thin_v2.9.txt`):

| | A→B | B→A | Mean | Known (A→B / B→A) | New (A→B / B→A) |
|---|---:|---:|---:|---:|---:|
| v2.8 | 0.8742 | 0.8752 | 0.8747 | 0.841 / 0.832 | 0.950 / 0.960 |
| v2.9 | 0.8751 | 0.8767 | 0.8759 | 0.844 / 0.833 | 0.948 / 0.963 |
| Change | +0.0009 | +0.0015 | **+0.0012** | +0.003 / +0.001 | −0.002 / +0.003 |

Better on both halves, and known animals improve as intended, but the gain is below the +0.002 bar on both,
the same size as the v2.6–v2.8 steps. It was uploaded anyway as a check (`submissions/sub-17-v2.9-2026-11-26.csv`,
built on the Mac, log `mac_make_v2.9.txt`; 99 of 2,791 first guesses differ from v2.8, `new_individual` first for
38.2%). **Public: 0.87308**, against v2.8's 0.87052 (+0.0026). Local and public agree in direction, so **v2.9 is the
final upload; v2.8 is the fallback** (D-046). (v2.8 here scores 0.8747 vs 0.87383 on the teammates' machines: library versions differ,
which is why both versions were rerun side by side.)

```bash
python3 scripts/34_validate_v2.py --version v2.9 --thin-report 3 --sift-dir /path/to/raw-sift
```

`python3 scripts/20_make_submission.py v2.9` writes `submissions/sub-17-v2.9-2026-11-26.csv`.

---

## Local train holdout

A second check, carved from **train** (`tr_` ids only) by `scripts/41_make_local_holdout.py`: 1,493 queries, 4,529 gallery photos, 31% new, species mix matched to test. Models fit on gallery labels only; query labels are used after prediction.

| Version | nay | server |
|---|---:|---:|
| v2.1 | 0.86427 | 0.86499 |
| v2.2 | **0.88426** | **0.88362** |
| v2.3 | 0.88059 | 0.88072 |

Same ordering as the thinned ruler (v2.2 > v2.3 > v2.1). Details: [H001–H004](../experiments/README.md).

---

## What to upload

**v2.9 / sub-17** (0.87308 public) as the last upload before the deadline; fallback **v2.8 / sub-16** (0.87052).
Only the final submission counts, so nothing is uploaded after it.
