# Experiments: how we got from 0.769 to 0.882

We built the model in small steps. Each step targeted the biggest source of lost points in the previous version's errors. This page lists every version, what it changed, why we tried it and whether it helped.

**How versions are numbered.** v1, v2 and v3 are the three models: the baseline, evidence fusion and the final model. The steps between them are numbered from .1: v1.1 to v1.6 lead from v1 to v2, and v2.1 to v2.7 lead from v2 to v3. A letter marks a side branch that we tried and didn't carry forward, attached to the step it branched from. For example, v2.1a was tried on top of v2.1.

Every submitted file is in [`archive/submissions/`](../archive/submissions/). The scripts behind each experiment are in [`archive/scripts/`](../archive/scripts/). The working notes with the full decision log are in [`archive/notes/`](../archive/notes/); they use the version numbers from during the project, and [archive/README.md](../archive/README.md) maps them to these.

Before v1 we made two probe submissions. Probe 1 answered `new_individual` for every photo; its score of 0.31113 *is* the share of new animals, about 31%. Probe 2 answered it for hyenas only (0.17554), which split that share into about 40% for hyenas and 24% for leopards.

## v1 → v2: better similarity, then spot evidence everywhere (0.769 → 0.847)

| Version | Change | Why we tried it | Public |
|---|---|---|---:|
| **v1** | **Cosine nearest neighbour; `new_individual` first when the best match is below 0.525** | **The simplest sensible baseline** | **0.76892** |
| v1.1 | Logistic regression decides where `new_individual` goes, by expected MAP@5 | 90% of v1's lost points were new-versus-known mistakes | 0.78436 |
| v1.2 | + matched SIFT spot counts as placement inputs | Many spots lining up is strong evidence of the same animal | 0.78742 |
| v1.3 | Ranking by 0.5 × cosine + 0.5 × PCA→LDA cosine | LDA keeps the directions that separate animals. The two scores make different mistakes. | 0.80290 |
| v1.4 | + MLP blend, SIFT bonus, similar test photos share evidence, boosted-tree placement | Four independent fixes, each tested alone first | 0.82790 |
| v1.5 | + PLDA and filtered-keypoint inputs for placement | PLDA ranks badly but separates new from known differently from cosine | 0.83486 |
| ↳ v1.5a | Placement trained on the measured 40% / 24% new shares | Side branch. Worse on Kaggle: the local check had used the same shares it trained on. | 0.82998 |
| ↳ v1.5b | + hubness inputs; placement trained on mixed splits | Side branch. Better than v1.5, but superseded by v2. | 0.83815 |
| v1.6 | Every photo's SIFT spots matched against every same-species photo; linked test photos share evidence | Spot evidence was our strongest signal, but we'd only used it on a few candidates | not uploaded |
| **v2** | **+ pseudo-catalogue of confident test photos, MLP blend, cluster and flank placement inputs** | **Evidence fusion: the second report model** | **0.84707** |

Up to v1.4, local scores ran about 0.05 above Kaggle: our validation was too easy. From v1.5 we validated on looser near-duplicate groups that looked more like the test. When v2's public score still came in below that, we also thinned near-duplicates, giving the **thinned ruler** (see [method.md](method.md#how-we-validate-the-thinned-ruler)). From then on, local scores matched Kaggle within a few thousandths.

## v2 → v3: learned ranking (0.847 → 0.882)

| Version | Change | Why we tried it | Thinned local | Public |
|---|---|---|---:|---:|
| **v2** | **Evidence fusion (above)** | | **0.8478** | **0.84707** |
| v2.1 | **LightGBM LambdaRank re-ranks the top 20** | In 46% of lost points the right animal was in the top 20 but not the top 4 | 0.8676 | not uploaded |
| ↳ v2.1a | 30 candidates instead of 20 | Side branch. No gain locally, and lower on our train holdout (0.881 vs 0.884). | 0.8683 | ≈ 0.86 |
| ↳ v2.1b | Average P(new) across linked test photos | Side branch. An early +0.002 didn't replicate. | 0.8672 | — |
| v2.2 | Second pass: confident answers join the catalogue | Easy matches from pass 1 help the hard ones | 0.8700 | 0.86495 |
| v2.3 | + pairwise "right animal versus strongest rival" model | Close rivals were the remaining ranking errors | 0.8720 | — |
| v2.4 | + 52 extra new-versus-known placement inputs | Placement was the other remaining error | 0.8736 | 0.86809 |
| v2.5 | Placement probabilities blended 80/20 with a pairwise-aware model | Averaging two placement models reduces noise | 0.8738 | 0.87052 |
| v2.6 | + reverse-neighbour inputs (CSLS, reverse rank, k-reciprocal, same flank) | The right animal was often pushed out by hub animals | 0.8759 | 0.87308 |
| ↳ v2.6a | + a bag of noise-augmented MLPs | Side branch. No gain; a near-copy of the existing MLP input. | 0.8748 (A→B) | — |
| ↳ v2.6b | + open-set (kernel density) placement inputs | Side branch. Within run-to-run noise. | 0.8746 | — |
| v2.7 | + spot distinctiveness (rare matches count more) | Common spot patterns carry little proof | 0.8763 | not uploaded |
| **v3** | **+ within-class whitening** | **Turn down directions in which photos of the same animal vary. The final model.** | **0.8776** | **0.88238** |
| ↳ v3a | Filter out SIFT matches with near-zero rotation | Side branch. Also removed genuine matches; the public score fell. | — | lower |

The re-ranker (v2.1) was the largest single step, +0.019 locally. After it, gains were small and close to the ±0.002 run-to-run noise. We kept a step only when it improved both validation halves.

v3 was first uploaded as a run scoring 0.87717 ([`archive/submissions/19_v3_first_run.csv`](../archive/submissions/19_v3_first_run.csv)). The final run, [`submissions/v3.csv`](../submissions/v3.csv), scored 0.88238 on the public leaderboard and 0.89407 on the private one, which decided the final ranking. The two files differ in 24 of 2,791 rows, and never in the first guess.

## Other ideas that didn't work

| Idea | Tried on | Result |
|---|---|---|
| The v2.5 pairwise-aware placement model on its own | v2.5 | Better locally, worse on Kaggle (0.866 vs 0.868). Blending it 80/20 worked instead. |
| Forcing P(new) to the measured 31% | v2.1 | Worse: a slight lean towards "new" suits MAP@5 |
| Opposite-flank matching | v2.1 | At most +0.001 |
| Triplet-loss embedding | v1.3 (`archive/scripts/22_try_triplet.py`) | Worse than cosine |
| Query expansion | v1.3 (`archive/scripts/18_try_query_expansion.py`) | No gain |
| VLAD descriptor built from SIFT | v1.4 (`archive/scripts/32_try_vlad.py`) | Alone 0.48 MAP@5; no gain when mixed in |
| Per-animal classifiers (SVM, softmax, class means) | v1.4 (one-off scripts) | Tied with or below the baseline |

## Lessons

- **Build validation that looks like the test.** Our early local scores were 0.05 optimistic. Hiding whole animals and thinning near-duplicates fixed that, and every later decision relied on it.
- **Fix the biggest error first.** Breaking lost points down by error type (new versus known, rank 2–4, outside the shortlist) chose every major step.
- **Let a model combine the evidence.** A hand-weighted score can't trade one clue off against another per case. The learned re-ranker can.
- **Small gains need two confirmations.** Several +0.001–0.002 improvements vanished on a rerun or on Kaggle.
