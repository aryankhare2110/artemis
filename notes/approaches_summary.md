# Wildlife Re-ID: everything we tried (22–24 Nov 2026)

A summary of every approach the team has tried, what each one is, and what it scored. Detailed numbers, scripts and decisions are in `notes/PROJECT.md`.

**How to read the scores**
- **MAP@5** is the competition score (1.0 = perfect).
- **Local** scores come from our own validation: hold out part of the training set as a pretend test. From v1.4 on, we tune on one half of the animals and score on the other, then swap. These are the two numbers written "A→B / B→A" (decision D-021).
- **Kaggle** scores are the public leaderboard, which uses 30% of the test set.
- Local scores run about **0.05 above Kaggle**. Our validation is a little easier than the real test.
- "Change" is always measured against the model the idea was added to, on the same validation splits.

---

## 1. Kaggle submissions so far

| # | Version | Idea | Local | Kaggle |
|---|---|---|---|---|
| 1 | v0 (probe) | Guess `new_individual` for every photo. The score then equals the share of new animals. | — | **0.311** |
| 2 | v1 | kNN: each animal is scored by its single closest training photo (cosine similarity). `new_individual` goes first if the best score is below 0.525, otherwise second. | 0.809 / 0.830 | **0.768** |
| 3 | v1.4 | Same ranking. A logistic regression decides where `new_individual` goes (1st to 5th). | 0.816 / 0.840 | **0.784** |
| 4 | v1.5 | v1.4 plus SIFT "lined-up spot" counts as extra clues for that decision. | 0.830 / 0.854 | **0.787** |
| 5 | v1.6 | The ranking mixes cosine 50/50 with cosine after an LDA projection. | 0.844 / 0.866 | **0.803** |
| 6 | v1.7 | v1.6 plus an MLP blend, a SIFT bonus, test twins and boosted-tree placement. | 0.871 / 0.889 | **0.828** |
| 7 | v1.8 | v1.7 plus two new clues for the new-animal decision (PLDA scores, spot counts after a learned keypoint filter), trained on 10 splits. | 0.874 / 0.891 | **0.835** |

The probe showed that **about 31% of test photos are new animals**. We had guessed about 50%.

---

## 2. Groundwork

| What | What we found |
|---|---|
| Data exploration | Train contains bursts of near-identical photos; test doesn't (15% vs 1% have a twin above 0.9 similarity). Test has more hyenas (44% vs 27%). Many leopards have only 1–2 photos. |
| Validation design | A random hold-out of photos was far too easy. Instead we hide whole animals as "new", and whole groups of near-identical photos as "known" queries (grouping threshold 0.85, chosen to match the test's profile). |
| v1.2: different new-animal shares and per-species thresholds | Scores move by about 0.01 depending on the assumed share. Separate thresholds per species give no reliable gain. |
| v1.3: tune and score on different halves of the animals | No change to v1, but this became our standard validation (D-021). |

---

## 3. Ideas that helped (all included in v1.7)

| Idea | What it does | Gain |
|---|---|---|
| Learned placement (v1.4) | Instead of one threshold, a model predicts how likely the photo is new, or one of the top 4 animals, and puts `new_individual` where it maximises the expected score. | +0.007 to +0.010 |
| SIFT spot counts in placement (v1.5) | Counts keypoints that match *and* line up (ratio test plus a small RANSAC) against the top animals' closest photos. A strong "it's really this animal" clue. | +0.014 |
| LDA projection (v1.6) | Learns a projection of the descriptor that pulls photos of the same animal together, then mixes that similarity 50/50 with plain cosine. LDA alone is worse; the mix is better. | +0.014 |
| MLP blend (v1.7) | An MLP classifier, trained from scratch on catalogue photos, learns each animal from all its photos. 10% of its (square-rooted) probability is blended into the score. | +0.006 to +0.010 |
| SIFT bonus on ranking (v1.7) | Adds 0.04 × log(1 + spot count) to each of the top 8 animals before re-sorting. | +0.002 to +0.004 |
| Test twins (v1.7, D-028) | The placement model also sees how similar the photo is to *other test photos*. A new animal has all its photos in test, so they look like each other but not like the catalogue. Overstated locally (16% of validation photos have a twin vs 8.5% of test). | +0.009 |
| Boosted-tree placement (v1.7) | Gradient-boosted trees replace logistic regression for placing `new_individual`. | +0.003 to +0.004 |

---

## 4. Ideas that did not help

### Changing how animals are ranked

| Idea | What it does | Result |
|---|---|---|
| Re-rank by SIFT spots alone | Order the top animals purely by matching spots (homemade matcher and OpenCV RootSIFT with an affine check) | −0.04 to −0.06 |
| Whole-catalogue keypoint voting (LNBNN) | Every test keypoint votes for the animals whose keypoints it matches, across the whole catalogue | Much weaker than cosine: right animal 1st 50% vs 77% (hyena), 76% vs 93% (leopard) |
| Background correction | Subtract how similar an animal usually is to *other* animals, so big animals stop winning by accident | −0.03 to −0.05 |
| Photo-count prior | Favour animals with many photos | −0.002 to −0.02 |
| Same-side viewpoint bonus or penalty | Prefer catalogue photos showing the same side | −0.003 to −0.018 |
| Query expansion (plain, reciprocal, k-reciprocal) | Average the query with its nearest neighbours, or compare neighbour lists | −0.003 to −0.11 |
| Reciprocal-rank fusion | Combine the cosine and LDA rankings by rank instead of by score | −0.02 to −0.04 |
| Boosted-tree re-ranker | Learn to re-order the top animals from summary clues | −0.004 to −0.017 |
| LDA variants | Mean prototype, shrinkage or whitened LDA, capping photos per animal | 0 to −0.014 |
| Descriptor transforms | Mean removal, whitening, per-number scaling, signed square root | −0.002 to +0.004 |
| RBF kernel sum per animal | Sum a kernel over all of an animal's photos instead of taking the best one | Equal to v1 at best (large γ); worse otherwise |

### Different model families

| Idea | Result (local MAP@5; kNN ≈ 0.82–0.83 on the same splits) |
|---|---|
| Triplet metric learning (linear map) | −0.006 to −0.009 |
| Pairwise "same animal?" model (logistic or MLP on descriptor pairs) | −0.02 to −0.12 |
| One average descriptor per animal | 0.725 |
| Softmax (logistic) classifier | 0.78–0.79 |
| Linear SVM, one per animal | 0.80–0.81 |
| RBF-kernel SVM (8 settings) | 0.74 at best |
| MLP classifier alone | 0.81–0.82 |
| MLP hidden layer as a new descriptor, then kNN | About equal to v1 alone; +0.002 on top of v1.6 |

**Why classifiers lose:** they name the animal about as well as kNN (about 80% right at rank 1), but they are worse at spotting *new* animals. A classifier always points confidently at some known animal, while kNN's "nothing in the catalogue is close" is the more honest signal.

### Using the test set as a whole

| Idea | Result |
|---|---|
| Shared ranking for mutual test pairs | 0.000 |
| Temporary names for unmatched photos ("pseudo-IDs") | 0 to −0.015 |
| Passing identities along chains of similar test photos | Would change only 0.2% of test photos |
| Graph clustering of test photos with a cluster-level vote (from an open-set re-ID paper) | +0.000 to +0.001 |

Only the test-twin *clues for placement* helped (section 3).

### Placement variants

| Idea | Result |
|---|---|
| MLP for placement | 0 |
| Wider SIFT check (15 animals × 5 photos) | 0 |
| Harder hold-outs, a "same view available" flag | About 0 |

---

## 5. Diagnostics: what limits the score

| Check | Finding |
|---|---|
| Perfect new-vs-known decision | With v1's ranking it would score only about 0.89 locally. Some known animals are never ranked highly. |
| Fitting our model to the four Kaggle scores | On the real test: about 52% of photos have the right animal ranked 1st, 31% are new, 6% have it 2nd–4th, and **11% have it outside our top 4**. Those score zero whatever we do. With v1's ranking, placement alone was maxed out at 0.787. |
| Hidden information in id or row order | None |
| Descriptor length as a "new animal" clue | None (AUC 0.51) |
| Test-twin signal | Real (new-vs-known AUC 0.87 → 0.90), but weaker in the real test than in validation |
| Published methods (whale-competition winners, WildFusion, open-set re-ID papers) | Their big gains come from training networks on images, pretrained keypoint matchers or extra data. All three are banned by our rules. |

**Bottom line**
- We have tried about 45 approaches. Seven helped, and all seven are in v1.7: the 0.768 → 0.828 path on Kaggle; v1.8 adds PLDA and filtered-spot clues for 0.835.
- Every model trained on the given descriptor re-learns roughly the same information, so they all land around 0.83–0.85 locally.
- SIFT is the only independent source of information, and classical SIFT is much weaker than the descriptor.
- A jump to about 0.9 would need new information about the ~11% of test photos we can't place, and the rules exclude every such source.

---

## 6. Where the code is

| Part | File |
|---|---|
| Data loading, scorer, validation split | `src/reid/data.py`, `src/reid/metrics.py`, `src/reid/validation.py` |
| Models | `src/reid/models/v1_knn.py`, `v1_4_new_rank.py`, `v1_5.py`, `v2_lda.py` (v1.6), `v1_7.py` |
| Validation and experiments | `scripts/10`–`19`, `21`–`32` (see the table at the top of PROJECT.md) |
| Submission files | `scripts/20_make_submission.py` → `submissions/` |

The experiments from 23–24 Nov on classifiers, RBF kernels, pairwise models, keypoint voting, graph clustering, MLP embeddings and descriptor checks were run as one-off scratch scripts. They are not yet in the repo or in PROJECT.md.
