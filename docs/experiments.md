# Experiments: how we got from 0.769 to 0.882

We built the model in small steps. Each step targeted the biggest source of lost points in the previous version's errors. This page lists every version that went to Kaggle or changed the model, and the ideas that didn't make it.

Version numbers follow our working record: v2.13 is step 13 of the v2 line, not a decimal. Every submitted file is in [`archive/submissions/`](../archive/submissions/), and the scripts behind each experiment are in [`archive/scripts/`](../archive/scripts/). The working notes, with the full decision log, are in [`archive/notes/project_log.md`](../archive/notes/project_log.md) and [`archive/notes/experiment_log.md`](../archive/notes/experiment_log.md).

## The path in three stages

### Stage 1: a baseline and the new-animal problem (0.769 → 0.787)

| Version | Change | Why we tried it | Public |
|---|---|---|---:|
| v0 | `new_individual` for every photo | A probe. Its score *is* the share of new animals, about 31%. | 0.31113 |
| v1 | Cosine nearest neighbour, `new_individual` first below 0.525 | The simplest sensible baseline | 0.76892 |
| v1.4 | Logistic regression decides where `new_individual` goes, by expected MAP@5 | 90% of v1's lost points were new-versus-known mistakes | 0.78436 |
| v1.5 | + matched SIFT spot counts as placement inputs | Many spots lining up is strong evidence of the same animal | 0.78742 |

The local gains were larger than Kaggle's. That was the first sign our validation was too easy.

### Stage 2: better similarity (0.787 → 0.838)

| Version | Change | Why we tried it | Public |
|---|---|---|---:|
| v1.6 | Ranking by 0.5 × cosine + 0.5 × PCA→LDA cosine | LDA keeps the directions that separate animals. The two scores make different mistakes. | 0.80290 |
| v1.7 | + MLP blend, SIFT bonus, similar test photos share evidence, boosted-tree placement | Four independent fixes, each tested alone first | 0.82790 |
| v1.8 | + PLDA and filtered-keypoint inputs for placement | PLDA ranks badly but separates new from known differently from cosine | 0.83486 |
| v1.9 | Placement trained on the measured 40% / 24% new shares | **Dropped.** Worse on Kaggle. The local check had used the same shares it trained on. | 0.82998 |
| v2.0 | + hubness inputs; placement trained on mixed splits | "Hub" animals resemble everything and steal first place | 0.83815 |

Here we rebuilt validation as the **thinned ruler** (see [method.md](method.md#how-we-validate-the-thinned-ruler)). Old local scores were about 0.05 too high. The new ruler matched Kaggle within a few thousandths.

### Stage 3: exhaustive evidence and learned ranking (0.838 → 0.882)

| Version | Change | Why we tried it | Thinned local | Public |
|---|---|---|---:|---:|
| v2.1 | SIFT matched against *every* same-species photo, plus a pseudo-catalogue of confident test photos | Spot evidence was our strongest signal, but we'd only used it on a few candidates | 0.8478 | 0.84707 |
| v2.2 | **LightGBM LambdaRank re-ranks the top 20** | In 46% of lost points the right animal was in the top 20 but not the top 4 | 0.8676 | — |
| v2.5 | Second pass: confident answers join the catalogue | Easy matches from pass 1 help the hard ones | 0.8700 | 0.86495 |
| v2.6 | + pairwise "right animal versus strongest rival" model | Close rivals were the remaining ranking errors | 0.8720 | — |
| v2.7 | + 52 extra new-versus-known placement inputs | Placement was the other remaining error | 0.8736 | 0.86809 |
| v2.8 | Placement probabilities blended 80/20 with a pairwise-aware model | Averaging two placement models reduces noise | 0.8738 | 0.87052 |
| v2.9 | + reverse-neighbour inputs (CSLS, reverse rank, k-reciprocal, same flank) | The right animal was often pushed out by hub animals | 0.8759 | 0.87308 |
| v2.12 | + spot distinctiveness (rare matches count more) | Common spot patterns carry little proof | 0.8763 | — |
| **v2.13** | **+ within-class whitening** | **Turn down directions in which photos of the same animal vary** | **0.8776** | **0.88238** |

The re-ranker (v2.2) was the largest single step, +0.019 locally. After it, gains were small and close to the ±0.002 run-to-run noise. We kept a change only when it improved both validation halves.

v2.13 was first uploaded as one run scoring 0.87717. The final run, [`submissions/v2.13.csv`](../submissions/v2.13.csv), scored 0.88238. The two files differ in 24 of 2,791 rows, and never in the first guess.

## What didn't work

| Idea | Version or script | Result |
|---|---|---|
| A longer shortlist (30 animals instead of 20) | v2.3 | No gain locally; lower on our train holdout (0.881 vs 0.884). The animals outside the top 20 have no evidence to find. |
| Averaging P(new) across linked test photos | v2.4 | An early +0.002 didn't replicate |
| The v2.8 placement model on its own | v2.8 trial | Better locally, worse on Kaggle (0.866 vs 0.868). The 80/20 blend worked instead. |
| A bag of augmented MLPs | v2.10 | No gain; a near-copy of the existing MLP input |
| Open-set density (kernel density) placement inputs | v2.11 | Within noise |
| Filtering SIFT matches with near-zero rotation | v2.14 | Also removed genuine matches; the public score fell |
| Forcing P(new) to the measured 31% | v2.2 variant | Worse: a slight lean towards "new" suits MAP@5 |
| Opposite-flank matching | v2.2 variant | At most +0.001 |
| Triplet-loss embedding | `archive/scripts/22_try_triplet.py` | Worse than cosine |
| Query expansion | `archive/scripts/18_try_query_expansion.py` | No gain |
| VLAD descriptor built from SIFT | `archive/scripts/32_try_vlad.py` | Alone 0.48 MAP@5; no gain when mixed in |
| Per-animal classifiers (SVM, softmax, class means) | one-off scripts | Tied with or below the baseline |

## Lessons

- **Build validation that looks like the test.** Our early local scores were 0.05 optimistic. Hiding whole animals and thinning near-duplicates fixed that, and every later decision relied on it.
- **Fix the biggest error first.** Breaking lost points down by error type (new versus known, rank 2–4, outside the shortlist) chose every major step.
- **Let a model combine the evidence.** A hand-weighted score can't trade one clue off against another per case. The learned re-ranker can.
- **Small gains need two confirmations.** Several +0.001–0.002 improvements vanished on a rerun or on Kaggle.
