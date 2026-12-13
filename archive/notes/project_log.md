> Written during the project, with the version numbers we used then (v1.4, v2.13 …). The repository now uses cleaner numbers; [archive/README.md](../README.md) maps old to new.

# Wildlife Re-Identification: project document

This is the team's single project document. Findings, results and decisions go into the right section below rather than into new files. Decisions are numbered **D-0XX** (see §5) and open questions **Q-XX** (see §6).

**Where numbers come from:** every number is printed by one of these scripts, run from the repository root:

| Script | What it does |
|---|---|
| `scripts/01_explore_data.py` | data exploration |
| `scripts/02_check_validation_split.py` | evidence for the validation design |
| `scripts/03_validate_v1.py` | v1 tuning, scores and mistakes |
| `scripts/04_check_threshold_shares.py` | v1.2: how v1's score and threshold depend on the new-animal share |
| `scripts/05_check_threshold_split.py` | v1.3: threshold check with tuning and reporting on different animals |
| `scripts/06_validate_v1_1.py` | v1.4: learned `new_individual` placement vs v1 |
| `scripts/07_try_unlabelled_test.py` | dropped: group unlabelled queries, or remove a typical photo |
| `scripts/08_try_pseudo_ids.py` | dropped: temporary names for unmatched photos |
| `scripts/09_try_sift.py` | SIFT spot matching as a re-rank or a bonus on v1 |
| `scripts/10_try_background.py` | dropped: subtract how well an animal matches strangers |
| `scripts/11_try_viewpoint.py` | dropped: bonus or penalty for the same viewpoint |
| `scripts/12_validate_v1_2.py` | v1.4 plus lined-up spot counts, on the two animal folds |
| `scripts/13_make_submission.py` | writes and checks the submission CSVs (probe, v1, v1.4, v1.5, v1.6) |
| `scripts/14_try_lda.py` | PCA→LDA fusion sweep (v1 threshold) |
| `scripts/15_try_lda_v1_1.py` | LDA fusion plus v1.4 placement |
| `scripts/16_try_lda_boosts.py` | dropped: mean-prototype, shrinkage LDA, reciprocal-rank fusion |
| `scripts/17_try_lda_sift_bonus.py` | dropped: SIFT inlier bonus on fused scores |
| `scripts/18_try_query_expansion.py` | dropped: query expansion / average query expansion |
| `scripts/19_try_reranker.py` | dropped: HistGradientBoosting shortlist re-rank |
| `scripts/20_validate_v1_3.py` | v1.6: LDA ranking plus v1.5 SIFT placement |
| `scripts/21_try_opencv_sift.py` | dropped: OpenCV RootSIFT affine re-rank |
| `scripts/22_try_triplet.py` | dropped: identity-balanced triplet embedding |
| `scripts/23_try_more_ideas.py` | dropped: whitening, capped LDA, reciprocal QE, same-side, k-reciprocal |
| `scripts/24_validate_v1_4.py` | v1.7 against v1.6 on the D-021 folds, plus placement and SIFT variants |
| `scripts/33_validate_v1_5.py` | v1.8 against v1.7 on the D-021 folds, on both rulers (0.85 and 0.72) |
| `scripts/35_try_neighbor_rerank.py` | experiment: same-species query-neighbor vote on the saved v1.8 ranking |
| `scripts/36_check_neighbor_rerank.py` | one-seed full-MAP check on 0.72 with v1.7 placement features |
| `../scripts/03_validate.py` | v2-series validation on the 0.72 ruler, including the thinned v2.6 and v2.7 runs |
| `scripts/34_tune_v1_5.py` | v1.8 settings sweep: placement trees, filter keep fraction, PLDA size |
| `scripts/38_validate_v1_5a.py` | v1.8 placement trained on 40% / 24% new (probe 2) vs 31% / 31% (D-034) |
| `scripts/39_validate_v1_5b.py` | hubness (CSLS) inputs, mixed 0.85/0.72 placement training, filtered-spot re-rank (D-035) |
| `scripts/37_check_test_like_ruler.py` | test-like validation (bursts at 0.72 / 0.75): profiles, and v1.6 / v1.7 re-scored (D-030) |
| `scripts/25_analyse_failures.py` | which known queries fall outside the top 4, and why |
| `scripts/26_try_keypoint_filter.py` | learned keypoint filter: exhaustive SIFT matching with and without it |
| `scripts/27_tune_v1_4.py` | v1.7 tweaks (cluster clues, bagging, hyena weighting, thinned training, signed sqrt, 10 splits) |
| `scripts/28_try_opposite_side.py` | projection learned from opposite-side pairs, on hard cross-side queries |
| `scripts/29_try_per_species.py` | per-species ranking settings, with the opposite-side projection for hyenas |
| `scripts/30_try_mlp_embedding.py` | MLP hidden layer as a descriptor, then kNN |
| `scripts/31_try_plda.py` | PLDA as a ranker and as a new-vs-known score, on both rulers |
| `scripts/32_try_vlad.py` | VLAD descriptor built from SIFT, alone and mixed into v1.6 |
| `scripts/44_try_multishot.py` | multi-shot scoring: pooling evidence over each query's occasion |

Shared code lives in `src/reid/`.

**PDF references:** [PS p.N] means page N of `classroom-docs/problem-statements.pdf` (our problem is pp. 9–12). [INSTR] means `classroom-docs/project-instructions.pdf`.

---

## 1. Task and rules

**Task.** For each of the 2,791 test photos of a spotted hyena or leopard, we guess which known animal it is (e.g. `LEO0317`), or `new_individual` if it isn't in the training catalogue. We never see the photos. We only get numbers computed from them:
- a 2,152-number *global descriptor* per photo,
- *SIFT keypoints*: up to about 500 spots per photo, each with an (x, y) position and a 128-number description,
- the species and (usually) the viewpoint.

**Score: MAP@5.** We give up to 5 guesses per photo, best first. A photo earns 1, ½, ⅓, ¼ or ⅕ if the right answer is guess 1, 2, 3, 4 or 5, and 0 otherwise. The score is the average over photos. Only the first correct guess counts, so wrong extra guesses cost nothing. The public leaderboard uses a random 30% of test photos; the final ranking uses the other 70% [PS p.10–11].

**Submission.** A CSV with columns `id,predictions`, one row per test id. Each row has 1–5 space-separated labels with no repeats. Each label is a train identity of the photo's species, or `new_individual` [PS p.10].

**Rules that shape our code** [PS p.11–12]. "These rules are enforced. Breaking them is treated as academic misconduct."
- "The provided features are the only representation of the images you may use."
- Not allowed:
  - "Computing new features from images, and any pre-trained model"
  - other data, including "trying to identify or download an original source"
  - "Deep-learning frameworks (PyTorch, TensorFlow, Keras, JAX), and convolutional, recurrent or attention layers"
  - AutoML
  - "Using large language models to generate predictions or labels"
  - hand-labelling, or sharing between teams
- Allowed methods:
  - linear and logistic models, LDA (also as a projection), k-nearest neighbours and distance-based retrieval
  - kernel methods and SVMs, metric learning with linear projections
  - clustering (including graph clustering), PCA
  - trees and boosting, MLPs trained from scratch
  - "Classical keypoint matching on the provided SIFT descriptors… ratio test, RANSAC"
- Allowed libraries: numpy, pandas, scipy, scikit-learn, statsmodels, imbalanced-learn, xgboost, lightgbm, catboost, networkx, opencv-python (keypoint matching only), faiss-cpu, matplotlib, seaborn. "Ask the TA team before using anything else."
- Installed and used so far: Python 3.13.7, numpy 2.1.1, pandas 2.3.3, scipy 1.17.1, matplotlib 3.10.7, scikit-learn 1.9.1 (from v1.4, for logistic regression and LDA), opencv-python-headless 5.1.0 (from script 28, keypoint matching only).

**Course admin** [INSTR]
- Kaggle deadline: **27 Nov 2026**. "Only the final submission made before the deadline will be considered."
- Kaggle allows **3 submissions per day** (shown on the competition page). That's at most 18 from 22 to 27 Nov, depending on when the daily count resets and the deadline time (Q-09). Keep at least one slot free on the last day for the final, best model.
- Presentation: 10 Dec 2026.
- Every Kaggle submission gets a git tag "with a uniquely identifiable submission / version number… along with the submission date" (D-010).
- Each member commits their own work; there is a team penalty if contributions aren't recorded in GitHub.
- The final notebook "must contain only":
  - code generating CSVs for the three models,
  - an analysis of improvements over the baseline,
  - markdown recording intermediate results.
- Grading covers five factors with undisclosed weights: leaderboard rank, gains across three versions, data and error analysis, individual contributions, and everyone being able to explain everything.

---

## 2. Data findings

**Files and how they join**

| File | Contents |
|---|---|
| `train.csv` | 7,163 photos: `id, species, viewpoint, identity` |
| `test.csv` | 2,791 photos: `id, species, viewpoint` |
| `miewid_features.npy` | 9,954 × 2,152 float32, one row per photo |
| `miewid_ids.csv` | the id for each feature row: train ids in order, then test ids |
| `sift_features_train.npz`, `sift_features_test.npz` | per photo, `<id>_xy` (n × 2 float32) and `<id>_desc` (n × 128 uint8), exactly as the PDF describes; every train and test id is covered, with nothing missing or extra |
| `sample_submission.csv` | `new_individual` for every test id; ids match `test.csv` |

- All ids are unique, train and test share none, and the descriptors have no NaN or infinite values.
- The SIFT data arrived as **unzipped folders** of `.npy` files with the `.npz` names, about 600 MB in total, not as single `.npz` files. The loader handles both forms (D-016).

**Species.** Train is 73.3% leopard (5,251) and 26.7% hyena (1,912). **Test is 56.4% leopard and 43.6% hyena**, so it has proportionally more hyenas. Identity prefixes always match species (HYE = hyena, LEO = leopard).

**Identities (animals).** There are 550 in total: 205 hyenas and 345 leopards.

| | Hyena | Leopard |
|---|---|---|
| Median photos per animal | 6 | 3 |
| Animals with only 1 photo | 3 (1.5%) | 99 (28.7%) |
| Animals with 2 photos | 6 | 51 |
| Animals with 51+ photos | 3 | 18 (62% of all leopard photos) |

The largest animal is LEO0639 with 391 photos.

**Viewpoint**
- Missing for 136 train and 42 test photos, all leopards.
- Only hyenas use the diagonal labels (frontleft and so on) and `up`. Leopards use left, right, front, back and down.
- Test has more left and right views than train (79% vs 69%).
- 80.1% of animals with 2 or more photos have both a left and a right photo. These show different sides of the coat.

**Global descriptor**
- Rows are not unit length (lengths range from 48 to 239), so we scale them to length 1 and compare with cosine similarity (D-003).
- There is one exact duplicate: two photos of LEO0032.
- **Sanity check:** treating each train photo as a query, the most similar other train photo is the same animal 86.0% of the time. That falls to 26.3% for animals with only 2 photos and rises to 93.1% for animals with 51 or more.

**SIFT keypoints**

| | Mean per photo | Fewer than 500 | Fewer than 50 | None |
|---|---|---|---|---|
| Train hyena | 395 | 32.7% | 10.9% | 37 |
| Train leopard | 469 | 12.4% | 2.0% | 24 |
| Test hyena | 391 | 35.2% | 10.1% | 22 |
| Test leopard | 463 | 13.6% | 3.4% | 13 |
| **All train / all test** | — | 17.8% / 23.0% | 4.4% / 6.3% | 61 / 35 |

- This matches the PDF: "about a fifth" have fewer than 500, "about 5%" have fewer than 50, and "a few" have none.
- **Hyena photos have far fewer keypoints than leopard photos.**
- Leopard photos with a missing viewpoint are weak: 21% have fewer than 50 keypoints (mean 329). Other leopard viewpoints have only 0–3% below 50.
- All locations fall between 2.3 and 509.2 pixels, consistent with the PDF's maximum of 512.
- 1,867 photos have 501–504 keypoints, slightly more than the PDF's "up to 500". This is harmless (Q-11).
- 25.5% of keypoints share their (x, y) position with another keypoint of the same photo, with a different descriptor. That's normal SIFT behaviour when one spot gets several orientations. It will matter when we do geometric matching.

**Surprises that shape everything else**
1. **Train contains bursts of near-identical photos; test doesn't.**
   - 15.3% of train photos have a near-identical twin in train (similarity above 0.9).
   - Only 1.0% of test photos have one in train.
   - So test photos seem to come from different occasions than train photos of the same animal. A random hold-out of train photos would be too easy (§3).
2. **Only about 31% of test photos are new animals.** The probe submission (D-018) scored **0.31113** on the public leaderboard. With `new_individual` as the only guess, that score *is* the share of new animals among the public 30% of test photos (likely range 0.28–0.34).
   - Our earlier estimate from similarities was 40–60%, which was too high.
   - The likely reason is surprise 1: known animals in the test have no burst-twins in train, so their best matches are weaker and they *look* new.
   - A second probe (D-033) split this by species: **about 40% of hyena photos and about 24% of leopard photos are new** (each ±0.04).
3. **53% of test photos are closest to another test photo,** so test photos often come in groups of the same animal. Models still predict each test photo on its own (D-008).

![Best-match similarity](../figures/best_match_similarity.png)

*How close each photo's best match in train is. Blue: known animals, from the leave-one-out check. Orange: the same photos with their own animal hidden, so they act like new animals. Green: test photos. Test sits between the two, and its "known" bump is lower than train's because test has no burst-twins.*

**The training photos (`train_images_*/`).** These come with the Kaggle competition download: 1,912 hyena and 5,251 leopard `.jpg` files, matching train exactly. There are **no test photos**. The PDF says "You do not get the images" and allows only the provided features [PS p.9, p.11]. **We do not open or use them.** They also couldn't help prediction: nothing computed from a photo exists for the test set. They are excluded from git (D-017, Q-10).

---

## 3. Validation setup

**Why we need it.** There is no validation file [PS p.10], and the public leaderboard sees only 30% of test. So we score ourselves on a pretend test cut out of train.

**How the split works (D-012)**, in `src/reid/validation.py`:
1. **Hide whole animals as "new".** For each species, hide 20% of the animals completely. Their photos become queries whose answer is `new_individual`.
2. **Hide groups of near-duplicates as "known" queries.** For each remaining animal, link its near-identical photos (cosine similarity above 0.85) into groups, and hide 30% of the groups. Hiding whole groups stops a photo being matched to its own burst-twin. Every animal keeps at least one group in the gallery.
3. **Set the new-animal share per species.** For each species, keep a random subset of queries so that new animals make up **40% of hyena queries and 60% of leopard queries**. Unused photos go nowhere, so nothing leaks. **The probe measured about 31% overall**, so D-020 proposes switching to 31% for both species. v1's numbers use 40% / 60%; v1.2–v1.4 already use 31% / 31%.
4. **Separate seeds for tuning and reporting.** Thresholds and other settings are tuned on seeds 0–4. Scores are reported on seeds 100–104 as mean ± standard deviation.
   - **Stricter version, from v1.3 (D-021):** split the animals of each species into two fixed halves, A and B. Tune on queries from A and report on queries from B, then swap. The other half stays in the gallery as extra animals to confuse with. This way the reported score never comes from an animal the settings were tuned on.
5. **Breakdowns.** Every report is broken down by species, by known vs new, and by how many gallery photos the true animal has. We also give a **weighted score** that re-weights the species to the test's mix (56.4% leopard, 43.6% hyena). That is our headline number.

A typical split has about 2,500 queries: about 770 hyena and 1,735 leopard, of which about 1,160 are known and 1,350 new.

**Why it resembles the real test.** We can't compare labels, but we can compare how close each query's best gallery match is, which needs no labels:

| Split design (seeds 0–2) | Median | 90th percentile | Share above 0.8 | Share above 0.9 |
|---|---|---|---|---|
| **Real test → train** | **0.528** | **0.778** | **7.4%** | **1.0%** |
| Random photo hold-out | 0.514 | 0.837 | 13.0% | 5.3% ❌ too easy |
| Groups at 0.80 | 0.493 | 0.737 | 0.3% | 0.0% ❌ too hard |
| **Groups at 0.85 (chosen)** | **0.504** | **0.784** | **7.9%** | **0.3%** ✅ |
| Groups at 0.90 | 0.508 | 0.816 | 11.8% | 0.1% |

**Known limitations**
- **Single-photo animals can't be "known" queries.** Hiding their only photo leaves nothing to match, so they only ever appear as new animals. The 102 single-photo animals (99 of them leopards) are therefore never tested as known.
- **The new-animal share by species is unknown.** The probe says about 31% overall on the public slice, not the separate hyena and leopard rates. Different plausible splits around 31% move v1's local score between 0.818 and 0.831 (§4, v1.2).
- **Validation may still be easier than the test for known animals.** Even at the threshold that fits 31% new animals, v1 puts `new_individual` first for about 43% of test photos. Some known test animals must therefore look less familiar than our validation's known queries do.
- **Big leopards dominate the known queries.** Two-thirds of known queries (about 770 of 1,160) are animals with 11 or more gallery photos. If the test's known animals are mostly small ones, validation will be optimistic.
- **The grouping threshold of 0.85 was picked so the validation best-match histogram is close to the test's** (table above). That was done under the 40/60 new share, before the probe. See the next part for what changes at 31%.

### Test-like validation (2026-11-24, D-030)

**The problem.** Our local scores have sat about 0.05 above Kaggle for every model (v1.6: 0.855 local, 0.803 public). The 0.85 grouping was matched to the test when we assumed about half the test photos were new. With the real share of about 31%, there are more known queries, so to give the test's profile they have to look *less* familiar than ours do. In plain words: in the test, known animals were photographed on a different occasion from their catalogue photos. Our validation's known queries still often have a photo from the same occasion in the catalogue.

**The fix.** Link photos of one animal into groups at a lower similarity (0.72 or 0.75 instead of 0.85). Groups then cover a whole occasion rather than only near-copies, so hiding a group hides the occasion. Everything else in the split is unchanged (31/31, D-021 halves).

**Profiles** (`scripts/37_check_test_like_ruler.py`, part 1; report halves, seeds 100–104). No labels needed.

| Set | Median best match | 90th percentile | Share > 0.8 | Share < 0.525 | Has a query twin > 0.85 | Nearest photo is a query |
|---|---:|---:|---:|---:|---:|---:|
| **Real test** | **0.528** | **0.778** | **7.4%** | **49.4%** | **10.0%** | **53.0%** |
| Groups at 0.85 (used so far) | 0.569 | 0.796 | 9.9% | 42.0% | 19.9% | 51.4% |
| Groups at 0.75 | 0.552 | 0.720 | 1.9% | 44.9% | 22.4% | 62.9% |
| Groups at 0.72 | 0.540 | 0.688 | 1.5% | 46.5% | 19.8% | 64.2% |

**Does it predict Kaggle?** (`scripts/37_check_test_like_ruler.py`, part 2). v1.6 and v1.7 exactly as submitted (`src/reid/models/v1_7.py`), placement trained on 0.85 splits as in the submissions. Weighted MAP@5, D-021 folds, report seeds 100–104.

| Ruler | v1.6 | v1.7 | Gain v1.6 → v1.7 |
|---|---:|---:|---:|
| Groups at 0.85 (§4) | 0.855 | 0.880 | +0.025 |
| Groups at 0.75 | 0.827 | 0.848 | +0.021 |
| **Groups at 0.72** | **0.792** | **0.813** | **+0.021** |
| **Kaggle public** | **0.803** | **0.828** | **+0.025** |

- **Groups at 0.72 land within about 0.01–0.015 of Kaggle** (slightly pessimistic) and keep the size of the gain. The old ruler was 0.05 optimistic. The gap was the ruler, not a hidden bug or bad luck.
- **Training the placement model on matching splits** (0.72 for 0.72, 0.75 for 0.75) instead of 0.85: v1.6 +0.003 / +0.002, v1.7 +0.007 / +0.004, but per fold it is inconsistent (v1.7 at 0.72: +0.019 on A→B, −0.005 on B→A). It trades new-animal points for known-animal points (v1.7 at 0.72: known 0.745 → 0.778, new 0.953 → 0.904). Too noisy to adopt on its own.
- **Remaining mismatch.** All the splits have about twice the test's share of query twins (20% against 10%), and the looser groups make "nearest photo is a query" too common (64% against 53%). Features about test twins (v1.7, D-028) therefore look more useful locally than they are on Kaggle. The test also has a small tail of near-copies (7.4% above 0.8) that looser groups remove. A mixed split could fix both: hide whole occasions, keep a few near-copies, and thin out photos per hidden occasion.

---

## 4. Models and results

### Submissions

Validation scores depend on the split, so each one names its setup. "40/60" is the original split (D-012). "31/31" is the post-probe split (D-020). "A→B / B→A" are the two folds that tune and report on different animals (D-021).

| # | File | Model | Validation MAP@5 (weighted) | Public leaderboard | Tag |
|---|---|---|---|---|---|
| 1 | `submissions/01_probe1.csv` | probe: `new_individual` for every photo (copy of `sample_submission.csv`) | 0.513 (40/60); equals the assumed new share | **0.31113** | to do |
| 2 | `submissions/03_v1.csv` | v1 baseline | 0.841 ± 0.020 (40/60); 0.831 ± 0.012 (31/31); 0.809 / 0.830 (A→B / B→A) | **0.768** | to do |
| 3 | `submissions/04_v1.1.csv` | v1.4: learned `new_individual` placement | 0.816 / 0.840 (A→B / B→A) | **0.78436** | to do |
| 4 | `submissions/05_v1.2.csv` | v1.5: v1.4 plus lined-up spot counts | 0.830 / 0.854 (A→B / B→A) | **0.78742** | to do |
| 5 | `submissions/06_v1.3.csv` | v1.6: LDA-fused ranking + sift placement | 0.844 / 0.866 (A→B / B→A) | **0.80290** | to do |
| 6 | `submissions/07_v1.4.csv` | v1.7: + MLP blend, SIFT bonus, test twins, boosted placement | 0.871 / 0.889 (A→B / B→A) | **0.82790** | to do |
| 7 | `submissions/08_v1.5.csv` | v1.8: + PLDA and filtered-spot placement inputs, 10 training splits | 0.874 / 0.891 (0.85 ruler); 0.803 / 0.842 (0.72 ruler) | **0.83486** | to do |
| 8 | `submissions/02_probe2.csv` | probe 2: `new_individual` for hyena photos, placeholder `probe_none` (never scores) for leopard photos | — | **0.17554** | to do |
| 9 | `submissions/09_v1.5a.csv` | v1.9: v1.8 with placement trained on 40% / 24% new (D-034) | 0.881 / 0.895 (0.85 ruler); 0.825 / 0.834 (0.72 ruler), on 40/24 splits | **0.82998** | to do |
| 10 | `submissions/10_v1.5b.csv` | v2.0: v1.8 + hubness inputs + filtered-spot re-rank, placement trained on 0.85 and 0.72 splits (D-035) | 0.873 / 0.887 (0.85 ruler); 0.823 / 0.842 (0.72 ruler) | **0.83815** | to do |
| — | `submissions/11_v2.csv` | v2.1: exhaustive SIFT + first pseudo-catalogue | 0.8478 thinned | ≈ 0.84 | to do |
| — | `submissions/12_v2.1.csv` | v2.2: + LightGBM LambdaRank | **0.8676** thinned | unrecorded | to do |
| — | `submissions/13_v2.1a.csv` | v2.3: 30 candidates (dropped) | 0.8683 thinned | 0.86 | to do |
| — | `submissions/14_v2.2.csv` | v2.5: second pseudo-catalogue pass | **0.8700** thinned | ≈ 0.862 expected | to do |
| — | `submissions/15_v2.4.csv` | v2.7: pairwise reranking + scratch novelty placement | **0.87359** thinned | **0.86809** | to do |
| — | (not kept) | v2.8 trial: pairwise-aware placement only (D-044) | 0.87441 thinned | 0.86587 | to do |
| — | `submissions/16_v2.5.csv` | v2.8: 80/20 placement blend (D-045) | **0.87383** thinned | **0.87052** | to do |
| — | `submissions/17_v2.6.csv` | v2.9: v2.8 + reverse-neighbour re-ranker inputs (D-046) | **0.8759** thinned (v2.8 0.8747, same machine) | **0.87308** | to do |
| — | `submissions/18_v2.7.csv` | v2.12: v2.9 + spot distinctiveness (not uploaded) | 0.8763 thinned | — | — |
| — | `submissions/19_v3_first_run.csv` | v2.13: v2.12 + within-class covariance whitening (D-047) | **0.8776** thinned | **0.87717** | to do |

v2.6 and v2.7 have local validation results in the next section. Their submission CSVs can be generated with the full SIFT cache, including test-image pairs.

Submission CSVs are written by `scripts/13_make_submission.py` and checked with `python3 scripts/13_make_submission.py check <file>`. The probe gets one warning, "fewer than 5 labels", which is expected for a probe.

**How to tag a submission** (D-010). After uploading, tag the commit that holds the code and the CSV, put the public score in the message, and push the tag:

```bash
git tag -a sub-NN-vX-YYYY-MM-DD -m "Kaggle submission #NN, YYYY-MM-DD: <model>. Public MAP@5: <score>"
git push origin sub-NN-vX-YYYY-MM-DD
```

If you upload on a different day from the one in the file name, rename the file so both use the upload date. **Still to do:** tag #1 (`sub-01-v0-2026-11-22`), #2 (`sub-02-v1-2026-11-22`), #3 (`sub-03-v1.4-2026-11-22`), #4 (`sub-04-v1.5-2026-11-23`), #5 (`sub-05-v1.6-2026-11-23`), #6 (`sub-06-v1.7-2026-11-24`) and #7 (`sub-07-v1.8-2026-11-24`).

**What the probe tells us.** With `new_individual` first everywhere, a photo scores 1 if its animal is new and 0 otherwise. So the public score *is* the share of new animals among the public 30% of test photos (about 840 photos, ±0.035 at 95% confidence). It's one combined number for both species (see Q-12). **Result: 0.31113, so about 31% of test photos are new animals** (§2).

### v1: nearest-neighbour ranking + one threshold

**How it works** (`src/reid/models/v1_knn.py`, D-007):
1. Scale each photo's descriptor to length 1.
2. Give every animal of the same species a score: the similarity of its single closest gallery photo.
3. Rank animals by that score.
4. If the best score is below **0.525**, put `new_individual` first; otherwise put it second. Fill the remaining slots with the next-best animals, so there are always 5 guesses.

The threshold is the only setting learned from data (D-019).

**Choosing the threshold** (validation seeds 0–4, weighted MAP@5)

| Threshold | 0.45 | 0.50 | **0.525** | 0.55 | 0.60 | 0.65 |
|---|---|---|---|---|---|---|
| MAP@5 | 0.810 | 0.850 | **0.855** | 0.853 | 0.842 | 0.825 |

- **Each species prefers a different threshold.** Hyena's best is 0.495 and leopard's is 0.580. Using separate thresholds would add about 0.007 for hyenas and 0.010 for leopards.
- **The best threshold depends on the assumed share of new animals:**

| Assumed new share (hyena / leopard) | Best threshold | MAP@5 at best | MAP@5 at v1's 0.525 |
|---|---|---|---|
| 25% / 45% | 0.495 | 0.813 | 0.811 |
| **31% / 31% (probe result)** | **0.495** | **0.817** | **0.815** |
| 40% / 60% (used for v1) | 0.525 | 0.855 | 0.855 |
| 55% / 75% | 0.595 | 0.869 | 0.857 |

  If the share is wrong, v1 loses at most about 0.012, so it is fairly robust.
- **After the probe:** the threshold stays at 0.525. Retuning for a 31% share gains at most about 0.005 (v1.2 below).

**Validation results** (threshold 0.525, 40/60 split, report seeds 100–104)

| Group | MAP@5 (mean ± std, 5 seeds) | Queries per seed |
|---|---|---|
| **Weighted to the test's species mix (headline)** | **0.841 ± 0.020** | 2,507 |
| All validation queries (unweighted) | 0.836 ± 0.024 | 2,507 |
| Hyena | 0.853 ± 0.012 | 772 |
| Leopard | 0.832 ± 0.037 | 1,735 |
| Known animals | 0.780 ± 0.029 | 1,157 |
| New animals | 0.885 ± 0.042 | 1,350 |
| Known, 1–2 photos of the animal in the gallery | **0.328 ± 0.036** | 76 |
| Known, 3–10 photos in the gallery | 0.708 ± 0.030 | 311 |
| Known, 11+ photos in the gallery | 0.854 ± 0.033 | 770 |
| *Reference: probe (all `new_individual`), weighted* | *0.513* | 2,507 |

"Photos in the gallery" means photos of the query's own animal that the model could match against. Single-photo animals can't be known queries (see §3).

**In plain words**
- v1 is far better than guessing "new" for everyone (0.84 vs 0.51).
- It recognises animals well when it has many photos of them (0.85).
- It does poorly when it has only one or two (0.33).

**On the real test**, v1 puts `new_individual` first for 49.4% of photos (hyena 51.9%, leopard 47.5%). On validation (40/60) the figures are 56.2% for hyenas and 52.1% for leopards.

**Public leaderboard (2026-11-22): 0.768**, against 0.31113 for the probe. That's below the local estimate of about 0.82–0.83 for a 31% new share (v1.2). The public score covers only 30% of test [PS p.10–11], but the gap suggests that known test animals are harder to recognise than our validation's known queries (§3, limitations). Treat it as a reason to make validation more realistic, not to tune against the leaderboard.

**The three biggest kinds of mistakes** (all lost points over the 5 report seeds)

| Kind of mistake | Share of lost points | Queries affected (5 seeds) |
|---|---|---|
| **A. Known animal judged "new":** its best match is below the threshold, so `new_individual` comes first and the right animal is at best 2nd | **51%** | 1,513 |
| **B. New animal judged "known":** some other animal matches above the threshold, so `new_individual` is only 2nd (½ point) | **39%** | 1,643 |
| **C. Known animal beaten by a different animal:** the right animal is 3rd–5th or missing | **10%** | 265 |

Examples (validation query ids are train photos):

| Kind | Photo | Species, view | Truth | Best similarity | Truth's gallery photos | Our guesses |
|---|---|---|---|---|---|---|
| A | tr_02388 | hyena, up | HYE0013 | 0.332 | 40 | new_individual HYE0236 HYE0126 HYE0207 HYE0275 |
| A | tr_07134 | hyena, right | HYE0521 | 0.305 | 3 | new_individual HYE0550 HYE0372 **HYE0521** HYE0622 |
| A | tr_01105 | leopard, left | LEO0477 | 0.360 | 2 | new_individual LEO0200 LEO0017 LEO0462 LEO0409 |
| B | tr_00462 | leopard, left | new | 0.654 | 0 | LEO0343 **new_individual** LEO0409 LEO0131 LEO0380 |
| B | tr_03009 | leopard, right | new | 0.568 | 0 | LEO0409 **new_individual** LEO0117 LEO0343 LEO0644 |
| C | tr_01249 | leopard, back | LEO0409 | 0.762 | 268 | LEO0659 new_individual LEO0343 **LEO0409** LEO0501 |
| C | tr_01204 | leopard, front | LEO0003 | 0.579 | 139 | LEO0639 new_individual **LEO0003** LEO0494 LEO0015 |

**What else the mistakes show**
- **Viewpoint matters a lot.** If the gallery has no photo of the true animal from the same viewpoint, known-animal MAP@5 drops from 0.825 to **0.315**. That affects 9.3% of known queries, e.g. tr_02388, an `up` view. Known queries with a missing viewpoint score 0.492.
- **Wrong top guesses favour big animals.** When the top-ranked animal is wrong (for new animals the top-ranked animal is always wrong), it is one of the 21 animals with 51+ photos 47.0% of the time. Those animals are only 3.8% of all animals but 47.7% of gallery photos. Scoring an animal by its single best photo gives big animals many chances of an accidental close match. The B and C examples are full of LEO0409, LEO0343, LEO0659 and LEO0639.
- **Few SIFT keypoints doesn't hurt v1.** Known queries with fewer than 50 keypoints score 0.847, against 0.774 for the rest. The global descriptor copes with them.

**Suggestions for v2, based on these mistakes** (status in brackets)
1. **Place `new_individual` more cleverly** (targets A + B, 90% of lost points). [Per-species thresholds tested in v1.2/v1.3: no reliable gain. The probability idea was built as v1.4.]
   - Use a separate threshold per species. Tuning already shows 0.495 for hyena and 0.580 for leopard.
   - Better, estimate a probability that the photo shows a new animal and put `new_individual` at whichever rank (1–5) gives the highest expected score. Inputs could be the best similarity, the gap between the 1st and 2nd animal, the top animal's photo count, species and viewpoint, combined with logistic regression trained on validation splits. This also delivers the D-007 note (flexible placement).
2. **Stop rewarding photo count** (targets B and C). [Tried as a background subtraction, 2026-11-22: it cut the big-animal mistakes and lost 0.029 overall. Dropped. See the checks after v1.4.]
   - Score each animal by, for example, the average of its top-3 similarities instead of the single best.
   - Or correct for how similar that animal tends to be to *everything*.
3. **Match better across viewpoints and for few-photo animals** (targets A). [A fixed same-side bonus or penalty was tried, 2026-11-22: no gain. SIFT spot counts as extra inputs to v1.4 gained about +0.014 and are v1.5. The learned projection is v1.6 (PCA→LDA fused cosine, +0.014 over v1.5). OpenCV SIFT re-rank of the top 30, identity-balanced triplets, and the later ranking tricks were tried and dropped; see checks after v1.6.]
   - Learn a projection of the descriptors that pulls photos of the same animal together, using LDA or metric learning with linear projections (both allowed). Done as v1.6.
   - Re-rank the top candidates with SIFT keypoint matching and RANSAC. Run as script 28: replacing the cosine order lost 0.038; a small fused bonus gained about +0.005. Not submitted.

### v1.2 and v1.3: checks on v1's threshold (v1 unchanged)

These two checks keep v1's ranking and only ask whether a different threshold, or one per species, would do better now that we know about 31% of test photos are new.

**v1.2: does the per-species share matter?** (`scripts/04_check_threshold_shares.py`) The probe gives one overall share, not one per species. So v1.2 tries five plausible splits. For each, it tunes one shared threshold and a separate threshold per species on seeds 0–4, then reports on seeds 100–104 (weighted MAP@5). The splits are what-ifs, not estimates.

| New share (hyena / leopard) | Overall new | v1 as is (0.525) | Hyena | Leopard | Tuned shared threshold | Tuned per-species thresholds H / L |
|---|---:|---:|---:|---:|---:|---:|
| 28% / 28% | 28.0% | 0.810 ± 0.012 | 0.830 ± 0.013 | 0.794 ± 0.021 | 0.485 → 0.815 ± 0.012 | 0.485 / 0.505 → 0.816 ± 0.013 |
| 20% / 40% | 31.3% | 0.818 ± 0.007 | 0.815 ± 0.013 | 0.820 ± 0.010 | 0.495 → 0.822 ± 0.007 | 0.475 / 0.540 → 0.828 ± 0.007 |
| **31% / 31%** | 31.0% | **0.831 ± 0.012** | 0.837 ± 0.013 | 0.826 ± 0.015 | 0.495 → 0.836 ± 0.013 | 0.485 / 0.520 → 0.836 ± 0.014 |
| 40% / 24% | 31.0% | 0.826 ± 0.019 | 0.853 ± 0.012 | 0.805 ± 0.032 | 0.495 → 0.829 ± 0.017 | 0.495 / 0.500 → 0.829 ± 0.017 |
| 35% / 35% | 35.0% | 0.840 ± 0.018 | 0.843 ± 0.013 | 0.838 ± 0.026 | 0.495 → 0.840 ± 0.017 | 0.485 / 0.520 → 0.844 ± 0.017 |

**v1.3: tune and report on different animals** (`scripts/05_check_threshold_split.py`, D-021), with the 31/31 split.

| Fold | v1 as is (0.525) | Tuned shared threshold | Tuned per-species thresholds H / L |
|---|---:|---:|---:|
| A tune / B report | 0.809 ± 0.027 | 0.505 → 0.810 ± 0.025 | 0.490 / 0.555 → 0.810 ± 0.028 |
| B tune / A report | 0.830 ± 0.021 | 0.520 → 0.831 ± 0.021 | 0.475 / 0.520 → 0.834 ± 0.021 |

**What they show**
- With about 31% new animals, v1's local score is **0.81–0.83**, depending on the species split and on which animals are tested. That's lower than the 0.841 measured on the 40/60 split.
- Retuning one threshold gains at most 0.005. Per-species thresholds gain 0.000–0.006 more, and the two folds pick different values, so the gain isn't reliable. **v1 stays as it is** (D-019).

### v1.4: learned `new_individual` placement

**How it works** (`src/reid/models/v1_4_new_rank.py`, D-022). v1's animal ranking is unchanged; only the position of `new_individual` changes.
1. For each query, v1 gives the top 5 animals and their similarities.
2. A **logistic regression** estimates the chance of each outcome: the answer is `new_individual`, or it's v1's 1st, 2nd, 3rd or 4th animal, or it's someone else. Its inputs are:
   - the top 5 similarities and the gaps between them,
   - how many gallery photos each of the top 4 animals has,
   - species and viewpoint.
3. It puts `new_individual` at the rank (1–5) with the highest **expected MAP@5** under those chances, and fills the rest with v1's top 4.

It is trained on validation queries from the 31/31 split (seeds 0–4). For the submission it uses all of train. For the scores below, it learns from one half of the animals and is scored on the other (D-021).

| Fold | v1 | v1.4 | Change (paired, per seed) |
|---|---:|---:|---:|
| A tune / B report | 0.809 ± 0.027 | 0.816 ± 0.012 | +0.007 ± 0.017 |
| B tune / A report | 0.830 ± 0.021 | 0.840 ± 0.020 | +0.010 ± 0.003 |

**On the real test**
- `new_individual` is placed 1st for 50.7% of photos, 2nd for 47.9%, 3rd for 0.5% and 4th for 0.9%.
- Compared with v1, **10.5% of rows change**:
  - 5.2% move from known-first to new-first,
  - 3.9% move the other way,
  - the rest only reorder lower ranks.
- New-first goes down for hyenas (51.9% → 48.0%) and up for leopards (47.5% → 52.7%).
- Regenerating the file on another computer can flip `new_individual` between 1st and 2nd for a couple of near-tie rows (2 of 2,791 on one laptop). This comes from tiny floating-point differences. Upload the committed file.

**What it shows**
- v1.4 gains about **+0.01** locally. One fold is consistent (± 0.003); the other is within noise (± 0.017).
- **Public leaderboard (2026-11-22): 0.78436**, which is **+0.016** over v1's 0.768. That's in line with the local gain, so the placement model carries over to the test. The gap to the local score (about 0.83) remains.
- Mistakes A + B (deciding new vs known) were 90% of v1's lost points, yet placing `new_individual` smartly recovers only about 0.01. **The similarity scores themselves don't separate new animals from known ones well.** So the next real gain has to come from better scores (suggestions 2 and 3 above), not from more work on placement.

### Checks after v1.4 (2026-11-22)

These keep v1's animal ranking unless a check says otherwise. Scores are weighted MAP@5. "31/31, seeds 100–104" is the post-probe split with the threshold chosen on seeds 0–4. "A→B / B→A" is D-021. The five checks that did not gain were not submitted. The spot-count model is submission #4 (D-024).

**Unlabelled queries** (`scripts/07_try_unlabelled_test.py`). Two uses of the pretend-test photos' numbers, without their names. This stayed local and was not submitted.

1. If two photos of the same species are each other's nearest photo, give them one shared ranking: each animal's score is the better of the two. Cutoffs from 0.55 to 0.90, and also groups of up to 12. A second rule copies that ranking only onto photos whose own score is below the cutoff.
2. Per species, subtract the average descriptor and scale back to length 1. A second version also whitens, keeping 256 directions. Each is fit on the catalogue alone, and again on the catalogue plus the unlabelled queries.

| Model | MAP@5 (31/31, seeds 100–104) | Against retuned v1 (0.836) |
|---|---:|---:|
| v1, cutoff 0.525 | 0.831 ± 0.012 | — |
| v1, cutoff retuned to 0.495 | 0.836 ± 0.013 | — |
| Best shared ranking (mutual pair, similarity ≥ 0.85) | 0.835 | 0.000 ± 0.000 |
| Average removed, catalogue only | 0.834 ± 0.013 | −0.002 ± 0.001 |
| Average removed, catalogue + queries | 0.835 ± 0.013 | −0.001 ± 0.001 |
| Whitening, catalogue only | 0.834 ± 0.011 | −0.002 ± 0.003 |
| Whitening, catalogue + queries | 0.840 ± 0.013 | +0.005 ± 0.006 |

The pairs really are the same animal (about 99% at a cutoff of 0.85, and 98.5% at 0.55). Their best catalogue scores already agree: the gap averages 0.02 to 0.04, and only about 3% of pairs have one photo above 0.525 and the other below. Validation is the friendlier set: 16.3% of its queries have a mutual partner at 0.85, against 8.5% of real test photos. On the real test the chosen rule makes 118 pairs and would change 131 of 2,791 rows at the same cutoff. There is no score for that. **Dropped.** The whitening gain is inside the noise.

**Temporary names** (`scripts/08_try_pseudo_ids.py`). A photo that misses the catalogue is stored as `unlab001`, `unlab002`, and so on. Later photos are compared with the catalogue and with those temporary animals. Photos are walked most-confident first. A temporary name is written as `new_individual`, because that is the only legal label outside the catalogue. "Grow" means a photo assigned to a real animal is stored with that animal, so a later photo can match the new view.

| Rule | MAP@5 | Against v1 at the same cutoff | Rows changed | Groups that are one animal |
|---|---:|---:|---:|---:|
| Catalogue wins, no grow | 0.836 ± 0.013 | 0.000 ± 0.000 | 0% | 95% |
| Closest score wins, no grow | 0.836 ± 0.013 | 0.000 ± 0.000 | 0% | 95% |
| Catalogue wins, grow | 0.816 ± 0.020 | −0.015 ± 0.009 | 8.6% | 98% |
| Closest score wins, grow | 0.819 ± 0.020 | −0.012 ± 0.008 | 7.7% | 98% |

Without growing the catalogue, both photos in a group were already going to be `new_individual`, so the submitted row does not change. Growing the catalogue lets strangers stick to the wrong animal. **Dropped.**

**Background correction** (`scripts/10_try_background.py`). v1 scores an animal by its closest catalogue photo, so an animal with hundreds of photos gets many chances at an accidental match. Here the score is that closeness minus how close the animal usually is to catalogue photos of *other* animals. The background is the mean, the median, the 75th percentile, or the 90th percentile of those stranger matches. A z-score was tried as well.

| Background | MAP@5 | Against retuned v1 (0.835) | Wrong top name is a 51+ photo animal |
|---|---:|---:|---:|
| v1 at 0.525 | 0.831 ± 0.012 | — | 36.7% |
| Mean | 0.807 ± 0.012 | −0.029 ± 0.009 | 8.9% |
| Median | 0.809 ± 0.011 | −0.026 ± 0.009 | 9.4% |
| 75th percentile | 0.801 ± 0.014 | −0.034 ± 0.010 | 8.5% |
| 90th percentile | 0.786 ± 0.015 | −0.049 ± 0.011 | 7.9% |

The correction does what it was meant to do: big animals stop winning by accident, and known animals with 1–2 catalogue photos go from 0.305 to 0.358. Animals with 11 or more photos fall from 0.854 to 0.789. Those animals are often the right answer, because they really do account for a large share of the photos. **Dropped.**

**Same side versus other side** (`scripts/11_try_viewpoint.py`). Each animal gets two scores: its closest catalogue photo, and its closest catalogue photo of the query's viewpoint. A penalty discounts the other-side score. A bonus adds a fixed amount when the winning photo is the same side. The amount and the cutoff are both tuned.

On this split, 91.8% of known queries have the query's viewpoint somewhere in the catalogue. v1 scores those 0.828, and the other 8.2% score 0.302. That repeats the gap in §4, v1 (0.825 against 0.315).

Every amount from 0.01 to 0.15 is flat or worse. The best on the tuning seeds is a penalty of 0.03, which scores **0.833 ± 0.013** on the report seeds, **−0.003 ± 0.002** against retuned v1 (0.835). Discounting the other side hurts the photos that have no same-side catalogue photo, and it does not lift the same-side photos enough to pay for that. **Dropped.** A learned projection is still open (suggestion 3).

**SIFT spots as a re-rank or a flat bonus** (`scripts/09_try_sift.py`). For each of v1's top 8 animals, match the query's SIFT spots to that animal's single closest catalogue photo. A spot pair counts only if it passes Lowe's ratio test (0.75) and lines up under a shift, rotation and scale (40 RANSAC draws, 12 pixels). This is allowed: nearest-neighbour matching, the ratio test, and geometric verification of the provided keypoints [PS p.11]. No new feature is computed from an image.

| Use of the spot count | MAP@5 | Change |
|---|---:|---:|
| v1 at 0.525 | 0.831 ± 0.012 | — |
| Re-order the 8 animals by lined-up spots; keep v1's new-vs-known decision | 0.771 ± 0.012 | −0.060 ± 0.002 |
| Add a tuned bonus onto the cosine, then retune the cutoff | 0.846 ± 0.012 | +0.011 ± 0.002 against retuned v1 (0.835) |

When the right animal is in the top 8 (92.2% of known queries), it has a median of 9 lined-up spots and the best wrong animal has 2. The right animal has strictly more lined-up spots 63.6% of the time. Replacing the cosine order throws that signal away and loses 0.06. A flat bonus keeps the cosine order and gains about 0.01. The next check asks v1.4 to use the count instead of a hand-set bonus.

**v1.5: v1.4 plus lined-up spot counts** (`scripts/12_validate_v1_2.py`, `src/reid/models/v1_5.py`). v1's ranking is unchanged. For each of its top 4 animals, match the query against that animal's 3 closest catalogue photos and keep the best lined-up count. v1.4's logistic regression gets `log(1 + count)` for those four animals, and the gap between the first and the second, on top of the inputs in D-022. Trained on one half of the animals and scored on the other (D-021).

| Fold | v1 | v1.4 | v1.4 + spots | Spots against v1.4 |
|---|---:|---:|---:|---:|
| A tune / B report | 0.809 ± 0.027 | 0.816 ± 0.012 | **0.830 ± 0.012** | +0.015 ± 0.005 |
| B tune / A report | 0.830 ± 0.021 | 0.840 ± 0.020 | **0.854 ± 0.014** | +0.014 ± 0.006 |

On the report half the known-animal scores are 0.776 ± 0.017 and 0.815 ± 0.022, and the new-animal scores are 0.953 ± 0.011 and 0.948 ± 0.008. Both folds move the same way. This is about twice v1.4's own gain over v1. It is the only check in this section that gained. Submission #4 is this model, named v1.5, trained the same way as submission #3 (seeds 0–4, 31% new) and written by `python3 scripts/13_make_submission.py v1.5`. **Public leaderboard (2026-11-23): 0.78742**, which is **+0.003** over v1.4's 0.78436. The local gain of about +0.014 mostly did not carry over. The animal ranking is still v1's. The learned projection is v1.6. The screenshot-style re-rank of the top 20–50 animals with RootSIFT and an OpenCV affine is script 28 (§4, v1.6).

### v1.6: PCA→LDA fused ranking + v1.5 placement

**How it works** (`src/reid/models/v2_lda.py`, scripts/21–27). Per species, fit PCA then LDA on gallery photos (animals with ≥2 photos), project query and gallery, L2-normalise, and score each animal by
`(1−α)·cosine_orig + α·cosine_LDA` (max over that animal's photos). α=0.5, PCA 512, LDA 128. `new_individual` is placed with the v1.4 logistic model; lined-up SIFT counts are extra inputs as in v1.5.

**Choosing the projection** (`scripts/14_try_lda.py`). Same D-021 folds, 31/31, three report seeds, v1's threshold (not v1.4). Δ is against 128/32/α=0 on the same seeds. Pure LDA (α=1) is worse than cosine. Fusing at α=0.5 helps once the projection is wide enough; 512/128/0.5 is the best of this sweep.

| config (pca/lda/α) | A→B | B→A | Δ vs 128/32/α=0 |
|---|---:|---:|---|
| 128/32/0.0 (cosine) | 0.807 ± 0.017 | 0.841 ± 0.021 | — |
| 128/32/0.5 | 0.801 ± 0.016 | 0.836 ± 0.021 | −0.006 / −0.004 |
| 128/32/1.0 | 0.753 ± 0.011 | 0.787 ± 0.021 | **−0.054 / −0.053** |
| 256/64/0.5 | 0.816 ± 0.014 | 0.851 ± 0.021 | +0.010 / +0.010 |
| 256/64/1.0 | 0.801 ± 0.013 | 0.835 ± 0.019 | −0.005 / −0.006 |
| 256/128/0.5 | 0.824 ± 0.017 | 0.857 ± 0.021 | +0.017 / +0.016 |
| **512/128/0.5** | **0.826 ± 0.016** | **0.863 ± 0.021** | **+0.020 / +0.023** |

**LDA ranking + v1.4 placement** (`scripts/15_try_lda_v1_1.py`). Five report seeds. Nearby α and dims do not beat 512/128/α=0.5 once v1.4 places `new_individual`.

| config | A→B v1-place / v1.4-place | B→A v1-place / v1.4-place |
|---|---:|---:|
| v1 cosine | 0.809 ± 0.027 / 0.816 ± 0.012 | 0.830 ± 0.021 / 0.840 ± 0.020 |
| lda 512/128/α=0.35 | 0.817 ± 0.023 / 0.834 ± 0.019 | 0.847 ± 0.018 / 0.856 ± 0.018 |
| **lda 512/128/α=0.50** | **0.819 ± 0.022 / 0.834 ± 0.020** | **0.848 ± 0.016 / 0.858 ± 0.015** |
| lda 512/128/α=0.65 | 0.817 ± 0.019 / 0.830 ± 0.019 | 0.847 ± 0.017 / 0.858 ± 0.013 |
| lda 768/128/α=0.50 | 0.815 ± 0.020 / 0.830 ± 0.019 | 0.846 ± 0.017 / 0.859 ± 0.017 |
| lda 512/200/α=0.50 | 0.813 ± 0.020 / 0.835 ± 0.016 | 0.842 ± 0.017 / 0.858 ± 0.018 |

**Kept model** (`scripts/20_validate_v1_3.py`). Five report seeds. Adding v1.5's lined-up SIFT counts into the placement model is the extra +0.010 / +0.008 on top of LDA+v1.4.

| Fold (D-021, 31/31) | v1 | v1.4 | v1.5 | LDA ranking+v1.4 | **v1.6 (LDA + sift placement)** |
|---|---:|---:|---:|---:|---:|
| A tune / B report | 0.809 | 0.816 | 0.830 | 0.834 ± 0.020 | **0.844 ± 0.012** |
| B tune / A report | 0.830 | 0.840 | 0.854 | 0.858 ± 0.015 | **0.866 ± 0.012** |

Known / new on the report half for v1.6: 0.797 / 0.945 (A→B) and 0.832 / 0.947 (B→A). About **+0.014** over v1.5 on both folds. Submission #5: `python3 scripts/13_make_submission.py v1.6` → `submissions/06_v1.3.csv`.

**Honesty about 0.85.** Public LB for v1.5 is 0.787 against a local ~0.84 (gap ≈ 0.05). If that gap holds, v1.6's local ~0.85 implies public ≈ **0.80**, not 0.85.

### Checks after v1.6 (2026-11-23)

These keep the 512/128/α=0.5 ranking unless a check says otherwise. Scores are weighted MAP@5 on D-021, 31/31. Three report seeds unless noted. None of these were submitted. The SIFT inlier *bonus* (script 24) and the OpenCV fuse (script 28) gain a little on ranking; v1.6 already uses SIFT as a *placement* feature instead, which is the larger gain (script 27).

**Mean-prototype, shrinkage LDA, reciprocal-rank fusion** (`scripts/16_try_lda_boosts.py`). v1.4 placement. Baseline is the same fused ranking as script 22.

| variant | A→B | B→A | vs fused |
|---|---:|---:|---|
| svd_fused (baseline) | 0.830 ± 0.010 | 0.867 ± 0.016 | — |
| fused + 0.05 · mean prototype | 0.832 ± 0.011 | 0.866 ± 0.016 | +0.002 / −0.001 |
| fused + 0.15 · mean prototype | 0.832 ± 0.011 | 0.867 ± 0.017 | +0.002 / 0.000 |
| shrinkage + whitened LDA | 0.829 ± 0.011 | 0.863 ± 0.020 | −0.001 / −0.004 |
| RRF of original and projected ranks | 0.809 ± 0.005 | 0.825 ± 0.022 | **−0.021 / −0.042** |

Mean-prototype is inside the noise. Shrinkage LDA is flat. Reciprocal-rank fusion hurts new-animal score (0.814 and 0.769 vs 0.923 and 0.941). **Dropped.**

**SIFT inlier bonus on fused scores** (`scripts/17_try_lda_sift_bonus.py`). Top 8 animals, 3 closest photos, homemade matcher. Add γ · log(1+inliers) and re-sort, then v1.5-style placement (so γ=0 is already close to v1.6).

| γ | A→B | B→A | vs γ=0 |
|---:|---:|---:|---|
| 0.00 | 0.842 ± 0.001 | 0.868 ± 0.013 | — |
| 0.02 | 0.846 ± 0.002 | 0.874 ± 0.013 | **+0.004 / +0.006** |
| 0.05 | 0.846 ± 0.002 | 0.873 ± 0.014 | +0.004 / +0.005 |
| 0.08 | 0.845 ± 0.004 | 0.871 ± 0.013 | +0.003 / +0.003 |
| 0.12 | 0.841 ± 0.004 | 0.869 ± 0.014 | −0.001 / +0.001 |

About **+0.005**. Not submitted: the placement-feature version (v1.6) already uses the same counts, and script 28's OpenCV fuse is the same size of gain. **Dropped as a ranking change.**

**Query expansion** (`scripts/18_try_query_expansion.py`). Average the query with top-m gallery photos (QE) or only photos of its top-1 animal (AQE), then v1.4 placement.

| config | A→B | B→A | vs baseline |
|---|---:|---:|---|
| baseline (fused + v1.4) | 0.830 ± 0.010 | 0.867 ± 0.015 | — |
| QE m=1 | 0.827 ± 0.009 | 0.864 ± 0.015 | −0.003 / −0.003 |
| QE m=3 | 0.777 ± 0.007 | 0.817 ± 0.019 | **−0.053 / −0.050** |
| QE m=5 | 0.762 ± 0.005 | 0.807 ± 0.022 | **−0.068 / −0.060** |
| AQE m=1 | 0.827 ± 0.009 | 0.864 ± 0.015 | −0.003 / −0.003 |
| AQE m=3 | 0.734 ± 0.003 | 0.785 ± 0.023 | **−0.096 / −0.082** |
| AQE m=5 | 0.723 ± 0.005 | 0.777 ± 0.024 | **−0.107 / −0.090** |

m=1 is flat. Expanding further poisons new animals (AQE m=5 new-animal score 0.654 / 0.673). **Dropped.**

**HistGradientBoosting shortlist re-rank** (`scripts/19_try_reranker.py`). Top fused animals become (query, animal) rows; a boosting classifier predicts P(match); v1.4 places `new_individual`. Five report seeds. First run died on a gallery-index bug (`IndexError`); numbers below are after that fix.

| fold | LDA+v1.4 | re-rank+v1.4 | known | new | Δ |
|---|---:|---:|---:|---:|---:|
| A→B | 0.834 ± 0.020 | 0.817 ± 0.008 | 0.768 | 0.898 | **−0.017** |
| B→A | 0.858 ± 0.015 | 0.854 ± 0.022 | 0.829 | 0.895 | −0.004 |

Re-ordering by the classifier throws the cosine order away. **Dropped.**

**OpenCV SIFT re-rank** (`scripts/21_try_opencv_sift.py`, `src/reid/sift_match.py`). Top 30 fused animals, 2 closest photos each, RootSIFT, mutual nearest-neighbour + Lowe 0.75, then `cv2.estimateAffinePartial2D` (8 px). Queries with fewer than 50 keypoints keep the global ranking. Three report seeds, v1.4 placement.

| Variant | A→B | B→A | vs fused ranking |
|---|---:|---:|---|
| fused ranking + v1.4, no reorder | 0.830 ± 0.010 | 0.867 ± 0.016 | — |
| Re-order by affine inliers | 0.792 | 0.828 | **−0.038 / −0.039** |
| Only promote if inliers ≥ 8 and ≥ 2× cosine-#1 | 0.830 | 0.865 | 0.000 / −0.002 |
| Fuse cosine + 0.04·log(1+inliers) | **0.837** | **0.870** | **+0.007 / +0.003** |

The right animal is in the top 30 for 96% of known queries. Median inliers: 9 (right) vs 2 (best wrong); the right animal has strictly more inliers only 63–65% of the time — the same split as the homemade matcher on v1's top 8. Replacing the cosine order still throws the better signal away. A small fused bonus is the only use that gains, and it is in line with script 24, not a jump. **Not submitted.** opencv-python-headless 5.1.0 is installed for this matching only.

**Identity-balanced triplet embedding** (`scripts/22_try_triplet.py`). PCA 256 → linear map 64, cosine triplet loss, every animal with ≥2 photos sampled equally (4,000 steps). Fuse with original cosine at α=0.5, then v1.4. Aimed at few-photo / cross-view animals that LDA overfits.

| model | A→B | B→A | vs v1+v1.4 |
|---|---:|---:|---|
| v1 + v1.4 | 0.815 ± 0.005 | 0.851 ± 0.020 | — |
| triplet + v1.4 | 0.809 ± 0.007 | 0.842 ± 0.019 | **−0.006 / −0.009** |

**Dropped.**

**Whitening, capped LDA, reciprocal QE, same-side, k-reciprocal** (`scripts/23_try_more_ideas.py`). v1.4 placement. Baseline here is fused ranking without SIFT placement (0.830 / 0.867).

| variant | A→B | B→A | vs fused |
|---|---:|---:|---|
| fused (baseline) | 0.830 ± 0.010 | 0.867 ± 0.016 | — |
| PCA whitening then LDA | 0.830 ± 0.010 | 0.867 ± 0.015 | 0.000 / 0.000 |
| cap 8 photos/animal + equal LDA priors | 0.816 ± 0.004 | 0.857 ± 0.023 | **−0.014 / −0.010** |
| whitening + cap + equal priors | 0.816 ± 0.004 | 0.857 ± 0.023 | **−0.014 / −0.010** |
| reciprocal query expansion | 0.745 ± 0.013 | 0.780 ± 0.023 | **−0.085 / −0.087** |
| additive same-side bonus 0.15 | 0.817 ± 0.005 | 0.849 ± 0.017 | **−0.013 / −0.018** |
| k-reciprocal Jaccard | 0.805 ± 0.002 | 0.840 ± 0.018 | **−0.025 / −0.027** |

Placement-only extras on A→B (same fused ranking): harder hold-outs at tune_frac 0.5 scored 0.829 ± 0.009; 0.7 scored 0.832 ± 0.010; a same-view-available flag scored 0.834 ± 0.008. All ~0 against 0.833 ± 0.007. **Dropped.**

### v1.7: MLP blend + SIFT bonus + test twins + boosted placement

**How it works** (`src/reid/models/v1_7.py`, D-029). Four additions to v1.6, each measured on its own before being combined:
1. **MLP blend (ranking).** Per species, an MLP classifier (PCA 256 → one hidden layer of 1,024 units, trained from scratch on catalogue photos) gives a probability for every animal. Each animal's score becomes 0.9 × v1.6's score + 0.1 × √(MLP probability). The MLP learns each animal from *all* its photos, while v1.6 trusts the single closest photo, so the two make different mistakes.
2. **SIFT bonus (ranking).** For the top 8 animals, count lined-up SIFT spots against each animal's 3 closest photos and add 0.04 × log(1 + count), then re-sort.
3. **Test twins (placement, D-028).** The placement model also sees how similar the photo is to the *other* query photos: its three closest, how many are above 0.6 and 0.7, and whether its closest twin agrees on the top animal.
4. **Boosted placement.** `new_individual` is placed by a gradient-boosted tree model (`HistGradientBoostingClassifier`) instead of logistic regression, with the same expected-MAP@5 rule as v1.4.

**Tuning the MLP blend** (one-off sweep, seeds 0–2 to choose and 100–102 to report; plain threshold placement). On top of v1.6, every MLP setting tried (512 or 1,024 hidden units, regularisation 1e-4 to 1e-2, PCA 256 or 512 or LDA input, an average of 3 MLPs) landed between 0.845 and 0.850 against v1.6's 0.843, so the setting hardly matters. Weights of 0.10–0.20 and square-root probabilities were best. On plain v1 the same blend gains more (about +0.014), because much of what it adds overlaps with LDA.

**Validation** (`scripts/24_validate_v1_4.py`). D-021 folds, 31/31, five training and five report seeds, every row on the same splits; change is paired per seed.

| Model | A→B | B→A | Change vs v1.6 (A→B / B→A) |
|---|---:|---:|---:|
| v1.6 | 0.844 ± 0.012 | 0.866 ± 0.012 | — |
| v1.7 with logistic placement | 0.868 ± 0.006 | 0.884 ± 0.011 | +0.024 ± 0.010 / +0.018 ± 0.006 |
| **v1.7 (boosted placement)** | **0.871 ± 0.005** | **0.889 ± 0.013** | **+0.027 ± 0.009 / +0.022 ± 0.008** |
| v1.7 with MLP placement | 0.868 ± 0.005 | 0.882 ± 0.012 | +0.024 ± 0.009 / +0.016 ± 0.008 |
| v1.7 with SIFT on 15 animals × 5 photos | 0.867 ± 0.005 | 0.883 ± 0.011 | +0.024 ± 0.012 / +0.017 ± 0.007 |

How the gain builds up (from an earlier run of the same pieces, logistic placement):

| Step | A→B | B→A |
|---|---:|---:|
| + MLP blend | +0.010 | +0.006 |
| + SIFT bonus | +0.014 | +0.008 |
| + test twins | +0.023 | +0.017 |

- The gain comes from known animals: "known animal ranked 1st" goes from 82.0% / 84.9% to 84.5% / 86.6%, while new animals hold steady.
- MLP placement and a wider SIFT check (15 animals × 5 photos) add nothing, so they are not used.
- **Expect less on Kaggle.** The test-twin part is overstated locally: 16% of validation queries have a near-identical query twin, against 8.5% of test photos. The local-to-Kaggle gap has been about 0.05 (v1.6: 0.855 local, 0.803 public), so v1.7 should land around 0.815–0.825.
- **Public leaderboard (2026-11-24): 0.82790**, which is **+0.025** over v1.6's 0.80290: the same size as the local gain. Compared with v1.6, the first guess changes on 9.7% of test rows, mostly `new_individual` first → an animal first (6.8%). `new_individual` goes first for 41.9% of rows (v1.6: about 46%).
- Not tested in this run: the signed square root of the descriptor (about +0.003 on plain kNN) and 10 training splits instead of 5.

### Checks after v1.7 (2026-11-23 and 24)

**Where the remaining points are** (`scripts/25_analyse_failures.py`; v1.6 ranking, 0.85 split, seeds 100–102). 9.0% of known queries have the right animal outside the top 4; they score zero whatever the placement does. Compared with known queries ranked 1st:

| | Ranked 1st | Outside top 4 |
|---|---:|---:|
| Catalogue has a photo with the same viewpoint | 96% | 54% |
| Left/right query, same side in catalogue | 99% | 49% |
| Median catalogue photos of the animal | 34 | 4 |
| Animal has 1–2 catalogue photos | 3% | 41% |
| Median similarity to the right animal | 0.67 | 0.24 |
| Leopards | 71% | 76% |

By main cause: **no catalogue photo with the same viewpoint 46%** (mostly leopards, whose two sides have different rosettes), **same view available but the descriptor sees no resemblance 40%**, only 1–2 catalogue photos 11%, few keypoints 3%. Keypoint count barely matters.

**Upper bounds from the Kaggle scores.** Fitting v1.4's class probabilities to the four public scores of submissions #1–#4 (same top-4 animals, different `new_individual` positions) gives, on the real test: right animal 1st about 52%, new 31%, right animal 2nd–4th 6%, right animal outside the top 4 about 11%. With v1's ranking, the best possible placement scores about 0.787, and a perfect new-vs-known decision about 0.85. Large gains therefore have to come from the photos outside the top 4, which the failure breakdown shows are mostly unseen sides or no resemblance.

**Ideas tested** (weighted MAP@5; "change" is against the model each idea was added to, on the same splits):

| Idea | Script | Result |
|---|---|---|
| Keypoint filter as the basis of a SIFT-first system: logistic or boosted model on RootSIFT + position, learned from same-animal inliers | `26_try_keypoint_filter.py` | Keypoint AUC 0.60–0.64. Exhaustive matching on hard queries gets worse (right animal 1st 17% → 14% → 6% keeping 50% / 30%), but new animals' false matches drop sharply (10+ spots with a wrong animal: 63% → 9%). **Not a ranker; used as a placement input in v1.8.** |
| Cluster clues, bagged placement, hyena-weighted placement, placement trained on twin-thinned splits, signed square root, 10 training splits | `27_tune_v1_4.py` | All within ±0.004 of v1.7 on normal and twin-thinned splits. Only 10 training splits is positive on every split (+0.001 to +0.002); used in v1.8. |
| Opposite-side projection (LDA from same-animal left–right pairs only) | `28_try_opposite_side.py` | Hard hyena queries (animal has only opposite-side photos): right animal 1st 19–26% → 35–41%. Leopards: no gain. Too few such queries to matter overall. |
| Per-species settings, with the opposite-side projection for hyenas | `29_try_per_species.py` | v1.7's shared settings are best for both species (opposite-side for hyenas −0.001). |
| MLP hidden layer as a learned descriptor, then kNN | `30_try_mlp_embedding.py` | Alone about equal to v1; +0.002 on top of v1.6. |
| PLDA (probabilistic LDA, two-covariance model) as a ranker | `31_try_plda.py` | Worse than v1.6 as a ranker on both rulers. Its "known animal?" score separates new from known better on one test-like seed (AUC 0.801 → 0.859). **Used as a placement input in v1.8.** |
| VLAD descriptor from SIFT (64-word vocabulary), alone and mixed into v1.6 | `32_try_vlad.py` | Alone 0.48 MAP@5. Mixed in: +0.000 to +0.002. Dropped. |
| Classifiers (one mean per animal, softmax, linear and RBF SVM, MLP alone), RBF kernel sum per animal, pairwise "same animal?" models, whole-catalogue keypoint voting (LNBNN), cluster-level vote over test photos, descriptor length, photo-count prior, MLP blend tuning | one-off scripts, not kept | All tied with or below v1 / v1.6, except the MLP blend (in v1.7). |

### v1.8: PLDA and filtered spot counts as placement inputs

**How it works** (`src/reid/models/v1_8.py`, `src/reid/plda.py`, `src/reid/keypoint_filter.py`, D-031). The ranking is exactly v1.7's. Only the placement model (boosted trees, as in v1.7) gets more inputs, and it learns from 10 validation splits instead of 5:
1. **PLDA scores.** Probabilistic LDA models each animal as an identity point with photos scattered around it, and gives a likelihood ratio "this photo belongs to this animal" against "it is a new animal". Each animal is enrolled once per side (left / right / other). The inputs are the scores of the top 5 animals, the best score over all animals and its margin over the second best. As a ranker PLDA is worse than v1.6, but its new-vs-known signal is different from cosine's (§4, checks after v1.7).
2. **Filtered spot counts.** A keypoint filter, learned from catalogue photos only, keeps the half of each photo's keypoints that look most like coat spots. Lined-up spots are then counted against the top 4 animals' 3 closest photos. With the filter, a new animal reaches 10+ spots with a wrong animal 9% of the time instead of 63%, so a high filtered count is strong evidence for a known animal.

**Validation** (`scripts/33_validate_v1_5.py`). D-021 folds, five report seeds, paired against v1.7 on identical splits, on both rulers (D-030). The keypoint filter for fold X→Y is trained only on catalogue photos of half X.

| Model | 0.85 A→B | 0.85 B→A | Change (0.85) | 0.72 A→B | 0.72 B→A | **Change (0.72, ≈ Kaggle)** |
|---|---:|---:|---:|---:|---:|---:|
| v1.7 | 0.871 ± 0.005 | 0.889 ± 0.013 | — | 0.796 ± 0.023 | 0.833 ± 0.019 | — |
| **v1.8** | **0.874 ± 0.006** | **0.891 ± 0.013** | **+0.003 ± 0.003 / +0.002 ± 0.001** | **0.803 ± 0.028** | **0.842 ± 0.016** | **+0.008 ± 0.005 / +0.010 ± 0.004** |

How the pieces add up (same splits; from the run that chose them, change on the 0.72 ruler, A→B / B→A): 10 training splits +0.003 / +0.001; + PLDA inputs +0.004 / +0.008; + filtered spots +0.007 / +0.003; + both **+0.008 / +0.010**. PLDA and the filtered spots help on different halves, and together they gain on both.

- The gain is larger on the test-like ruler than on the old one, as expected: both inputs help with known animals photographed on a different occasion, which the test has more of.
- **Expected Kaggle score: about 0.833–0.838** (v1.7 0.828 + the 0.72-ruler gain of about +0.009), within Kaggle's ±0.01 noise.
- **Public leaderboard (2026-11-24): 0.83486**, which is **+0.007** over v1.7's 0.82790, in line with the test-like ruler's prediction. Compared with v1.7, the first guess changes on 3.9% of test rows; `new_individual` goes first for 41.5% of rows (v1.7: 41.9%). **v1.8 is our best model.**

**Settings sweep** (`scripts/34_tune_v1_5.py`, paired against v1.8). Learning rate and number of trees, tree size (7 or 31 leaves), leaf size with stronger L2, keeping 30% of keypoints instead of 50%, and PLDA with 100 or 250 dimensions all land within ±0.003 of v1.8 on both rulers, and none gains on both halves. v1.8's settings stay.

### v1.9: placement trained on the measured per-species new shares

**What changes** (D-034). Probe 2 (D-033) measured about **40% new hyenas and 24% new leopards** on the test, where every model since v1.4 learned from splits with 31% of each. v1.9 is v1.8 with its placement model trained on 40% / 24% splits. Nothing else changes.

**Validation** (`scripts/38_validate_v1_5a.py`). Report splits use the measured 40% / 24% mix; D-021 folds; paired.

| Placement trained on | 0.85 A→B | 0.85 B→A | 0.72 A→B | 0.72 B→A | Change 0.85 | **Change 0.72 (≈ Kaggle)** |
|---|---:|---:|---:|---:|---:|---:|
| 31% / 31% (v1.8) | 0.881 | 0.894 | 0.815 | 0.833 | — | — |
| **40% / 24% (v1.9)** | 0.881 | 0.895 | **0.825** | **0.834** | +0.000 / +0.001 | **+0.010 / +0.001** |

- Never negative, on either ruler or half. The gain is mostly leopards (A→B, 0.72 ruler: 0.797 → 0.816): v1.8 expected 31% new leopards and so called too many of them new.
- The size differs between the halves (+0.010 vs +0.001), so expect about +0.003 to +0.006 on Kaggle, roughly **0.838–0.841**.
- It uses two base rates measured on the public slice. The public and private slices are random parts of the same test set, so the shares carry over to the private 70% (within about ±0.04).
- **Public leaderboard (2026-11-25): 0.82998**, which is **−0.005** against v1.8's 0.83486. v1.9 changes the first guess on only 3.2% of test rows (about 27 public rows), so the drop comes from those rows alone and is more telling than the usual ±0.01 between unrelated models. Likely reasons: the local check scored v1.9 on splits built with the same 40/24 mix it was trained on, which favours it by construction, and the probe's shares are only good to ±0.04. The local gain was also uneven (+0.010 / +0.001). **v1.9 is not adopted; v1.8 stays the best model.**

### v2.0: hubness inputs, filtered-spot re-rank, placement trained on mixed splits

**Ideas tested** (`scripts/39_validate_v1_5b.py`, paired against v1.8, 31/31 splits, both rulers):

| Row | Change 0.85 (A→B / B→A) | Change 0.72, ≈ Kaggle (A→B / B→A) |
|---|---:|---:|
| + hubness inputs (CSLS, Lample et al. 2018: how similar a photo is to everything) | +0.002 / +0.001 | +0.002 / −0.002 |
| + placement trained on 0.85 and 0.72 splits (different-occasion known animals too) | −0.003 / −0.006 | **+0.016 / −0.005** |
| + top 4 re-sorted with a filtered-spot bonus | +0.003 / +0.001 | +0.004 / −0.001 |
| **all three (v2.0)** | −0.001 / −0.003 | **+0.020 / −0.001** |

The local evidence is split: a large gain on one half of the animals on the test-like ruler, and a small loss on the other half and on the old ruler. The mixed training is the main driver, and the other chat saw the same pattern earlier (§3). Because the rulers disagree and the test-like one tracks Kaggle, v2.0 was uploaded as a Kaggle check (D-035).

**Multi-shot scoring** (`scripts/44_try_multishot.py`). Group query photos into occasions (query-query similarity above 0.75 or 0.85) and pool each animal's score over the occasion (mean or max). On the test-like ruler, known photos in multi-photo occasions are ranked 1st about 1 point more often and new-vs-known AUC rises slightly, but MAP@5 moves by −0.001 to +0.004. Photos of one occasion mostly show the same view, so pooling adds little. Not adopted.

**Public leaderboard (2026-11-25): 0.83815**, our best: **+0.003** over v1.8's 0.83486. v2.0 changes the first guess on 5.1% of test rows (an animal first → `new_individual` first 1.9%; the reverse 2.5%; a different animal 0.8%). Kaggle and the test-like ruler (+0.010 on average) both favour v2.0; the old ruler (−0.002) does not.

---

### v2 and v2.1: exhaustive spot matching, shared test evidence (2026-11-24, D-039 to D-041)

Run-by-run detail from v2.1 onward is in `notes/EXPERIMENTS.md`. Summary on the **0.72 ruler** (D-030):

| Model | What changes | A→B | B→A | Mean | Public / expected |
|---|---|---:|---:|---:|---:|
| v1.8 | (reference) | 0.803 | 0.842 | 0.823 | 0.835 (actual) |
| v2 | every photo matched against every same-species photo; 0.08·log(1+spots) on every photo score; linked test photos share evidence; placement + spots, twins, PLDA | 0.830 | 0.852 | 0.841 | ≈ 0.853 |
| v2.1 | v2 + first pseudo-catalogue, MLP blend 0.1, cluster and side placement inputs | 0.845 | 0.866 | 0.856 | ≈ 0.84 (actual) |
| v2.2 | v2.1 + LightGBM LambdaRank over the top 20 animals; cross-fitted placement | 0.868 | 0.878 | 0.873 | ≈ 0.86 expected |
| v2.5 | v2.2 + second pseudo-catalogue pass (thinned ruler) | — | — | **0.870 thin** | ≈ 0.862 expected |

v2.1 numpy validation: 0.8454 / 0.8655 (mean 0.8555). The unthinned ruler over-rated it; public ≈ 0.84. Later models are compared on the thinned ruler. See EXPERIMENTS.md for the re-ranker and the second pass.

**Why exhaustive SIFT works.** v1.5–v1.8 only matched the top 8 animals × 3 photos. A ≥8-spot match between different animals is extremely rare, so when it fires it is near-certain.

**Where the rest is lost.** About 12% of known queries have their animal outside the top 4. Half have no catalogue photo of the same flank. Perfect placement with v2.1's ranking would score ≈ 0.90, so the leftover work is ranking (v2.2), not another placement tweak.

Code: `src/reid/sift_allpairs.py`, `src/reid/models/v2.py`, `../scripts/03_validate.py`.

---

### v2.6 and v2.7 on the thinned 0.72 ruler

| Version | Change | Stock v2.5 in the paired run | Weighted MAP@5 | Gain |
|---|---|---:|---:|---:|
| v2.6 | Pairwise known-animal reranking in pass two | 0.87100 | **0.87200** | +0.00100 |
| v2.7 | v2.6 reranking plus scratch V8 features for novelty placement | 0.87117 | **0.87359** | +0.00242 |

Each run covers 9,118 query instances across ten held-out splits. The v2.7
combination improved both animal halves and seven of ten splits. The combination
was selected after inspecting the individual transfers on this ruler, so its
score is exploratory. The [v2.6 results](../experiments/v26_pairwise_thinned.csv)
and [v2.7 results](../experiments/v27_scratch_transfer_thinned.csv) record the paired scores.

```bash
python3 ../scripts/03_validate.py --version v2.6 --thin-report 3
python3 ../scripts/03_validate.py --version v2.7 --thin-report 3 --sift-dir /path/to/raw-sift
```

For a submission CSV, run `scripts/13_make_submission.py` with `v2.6` or
`v2.7` and the full inlier cache. v2.7 also reads the supplied raw training
and test SIFT descriptors from `--sift-dir`.

---

### v2.8 placement probability blend

The placement-only trial adds nine pairwise score and gap features to placement and trains its
targets against the cross-fitted pairwise candidate order. It scored **0.87441**
against v2.7's **0.87359** on the cached thinned ruler (**+0.00082**, five of
ten splits improved). Its public score was **0.86587**. [Per-split results](../experiments/v28_pairwise_placement_thinned.csv).

The released v2.8 blends v2.7's placement probabilities (80%) with the
pairwise-aware probabilities (20%). It scored **0.87383** locally and **0.87052**
publicly. [Blend results](../experiments/v28_placement_blend_thinned.csv).
The submission generator accepts `v2.8` with the same full SIFT cache and raw
descriptors as v2.7.

---

## 5. Decision log

Rules for this log:
- Never delete an entry. When a decision changes, set its status to `replaced by D-0XX` and add a new entry.
- Status is `proposed`, `accepted`, or `replaced by D-0XX`.
- Evidence points to a PDF page, a section of this document, or a script.

**D-001 · 2026-11-22 · The course PDFs are the source of truth**
- **Decision:** When anything disagrees, the PDFs in `classroom-docs/` win. `notes/OVERVIEW.md` is a secondary summary.
- **Why:** This is the team's instruction. The overview also leaves out some allowed methods and claims AI coding assistants are allowed, which our section doesn't state (Q-07).
- **Alternatives:** Work from the overview. Rejected because it's second-hand.
- **Status:** accepted

**D-002 · 2026-11-22 · Read raw data as-is and match descriptors to photos by id**
- **Decision:**
  - Never edit `reid_student_data_main/`.
  - Read CSVs as text, with only empty cells treated as missing.
  - Look up each descriptor through `miewid_ids.csv`, not by row position.
- **Why:**
  - Ids must match exactly [PS p.9].
  - `viewpoint` has empty cells (§2).
  - A lookup by id keeps working even if the file order changes.
- **Alternatives:** Rely on row position. Simpler, but it would break silently.
- **Status:** proposed

**D-003 · 2026-11-22 · Compare photos with cosine similarity on unit-length descriptors**
- **Decision:** Scale each descriptor to length 1 and use the dot product.
- **Why:** Raw lengths vary from 48 to 239 (§2). With cosine similarity, the nearest photo is the same animal 86% of the time.
- **Alternatives:**
  - Euclidean distance on raw values: distorted by the length differences.
  - Standardising each number: left for a later experiment.
- **Status:** proposed

**D-004 · 2026-11-22 · Validation: hide whole animals plus whole near-duplicate groups, about 50% new**
- **Decision:** The split described in §3, but with one flat 50% new-animal share.
- **Why:** A random hold-out is too easy (§3 table).
- **Alternatives:** Random photos, groups at 0.80 or 0.90, whole animals only (§3).
- **Status:** accepted 2026-11-22, then **replaced by D-012** the same day

**D-005 · 2026-11-22 · Our own MAP@5 scorer and a submission checker**
- **Decision:** Implemented in `src/reid/metrics.py`. The checker looks at:
  - ids,
  - 1–5 labels with no repeats,
  - labels being a known identity or `new_individual`,
  - species matching.
  It also warns about rows with fewer than 5 labels or no `new_individual`.
- **Why:** The scoring formula and rejection rules are in [PS p.10]. A bad upload wastes a submission.
- **Alternatives:** Rely on Kaggle feedback. Too slow, and it covers only 30% of test.
- **Status:** proposed

**D-006 · 2026-11-22 · Every prediction: same species only, always 5 labels, always including `new_individual`**
- **Why:** "A test image always belongs to the species shown" [PS p.10], and wrong extra guesses cost nothing.
- **Alternatives:** Give fewer labels when confident. That can never score higher.
- **Status:** proposed (v1 follows it)

**D-007 · 2026-11-22 · v1 = nearest-neighbour ranking plus one threshold for `new_individual`**
- **Decision:** The model described in §4, v1.
- **Why:**
  - It's allowed [PS p.11].
  - The nearest photo is the right animal 86% of the time (§2).
  - New and known animals have clearly different best-match similarities (§2 figure).
  - It's easy for everyone to explain [INSTR 2e].
- **Alternatives:**
  - Average descriptor per animal: blurs left and right flanks.
  - A 550-class logistic regression or LDA classifier: weak with 1–2 photos per animal and has no "new" answer.
  - SIFT matching: kept for later.
- **Note (2026-11-22):** v1 places `new_individual` at rank 1 or 2 only. A later version should place it more flexibly (§4, v2 suggestion 1). This is done in v1.4 (D-022).
- **Status:** accepted

**D-008 · 2026-11-22 · Models don't use test photos together**
- **Decision:** Models predict each test photo on its own. No clustering of test photos and no learning from test features.
- **Why:** Keep the submitted ranking a function of that photo and the training catalogue only.
- **Alternatives:** Group test photos so the same new animal gets a consistent answer. Not used.
- **Status:** accepted, then **replaced by D-028** (2026-11-24)

**D-009 · 2026-11-22 · Repository structure (first version)**
- **Decision:** `src/`, `scripts/`, `notebooks/`, `reports/` (EDA outputs and `experiments.csv`), `submissions/`, and `notes/` holding several documents.
- **Status:** accepted 2026-11-22, then **replaced by D-014** the same day (simplified for the one-document rule, D-013)

**D-010 · 2026-11-22 · A git tag for every Kaggle submission**
- **Decision:**
  - Tag the commit that produced each upload as `sub-NN-vX-YYYY-MM-DD`: submission number, model version (v0 = probe) and upload date.
  - Put the public score in the tag message.
  - Save the CSV as `submissions/sub-NN-vX-YYYY-MM-DD.csv`.
- **Why:** "For every submission on Kaggle, the corresponding notebook must be tagged with a uniquely identifiable submission / version number on the Git repository along with the submission date" [INSTR 1c].
- **Alternatives:** Tag only model versions. Rejected: the rule says *every* submission.
- **Status:** accepted

**D-011 · 2026-11-22 · Only allowed libraries; install nothing without asking**
- **Decision:** The baseline uses numpy, pandas, scipy and matplotlib, which are already installed. Other allowed libraries are installed only after the team agrees.
- **Why:** The library list in [PS p.11] and the team's ground rules.
- **Alternatives:** Install everything now. Not needed yet.
- **Note (2026-11-22):** The earlier plan for a `requirements.txt` is dropped under D-014. Versions are listed in §1 instead.
- **Note (2026-11-22):** From v1.4, scikit-learn is also used. It was already installed and is on the allowed list.
- **Status:** proposed

**D-012 · 2026-11-22 · Validation: new-animal share set per species**
- **Decision:** The split in §3, with new-animal shares of **40% for hyena and 60% for leopard**. We'll revise these after the probe submission (D-018).
- **Why:**
  - The rough estimates in §2 differ by species: about 40% for hyenas and 60% for leopards.
  - With per-species shares, the split's best-match profile matches the test better than before: 90th percentile 0.784 vs 0.778, and 7.9% vs 7.4% above 0.8 (§3).
- **Known limitation:** single-photo animals can't be "known" queries (§3).
- **Alternatives:** A flat 50% share (D-004).
- **Status:** accepted (team decision 2026-11-22). D-020 proposes replacing it after the probe result.

**D-013 · 2026-11-22 · One project document**
- **Decision:**
  - All findings, results and decisions go into `notes/PROJECT.md`, in the right section, written tidily rather than as a diary.
  - No separate reports or experiment logs.
  - Figures only when needed, kept in `figures/` and linked from here.
  - The only other new files are code we run and submission CSVs.
- **Why:** Team instruction.
- **Alternatives:** Separate report and decision files (the earlier setup).
- **Status:** accepted

**D-014 · 2026-11-22 · Repository structure (simplified)**
- **Decision:**
  ```
  classroom-docs/           course PDFs (don't edit)
  reid_student_data_main/   competition data (don't edit); SIFT folders are git-ignored
  src/reid/                 shared code: data.py, metrics.py, validation.py, models/v1_knn.py
  scripts/                  code we run: 01 explore, 02 split check, 10 validate v1, 20 submissions
  notebooks/                (later) the final, self-contained notebook (D-015)
  submissions/              every CSV we upload, named like its tag (D-010)
  figures/                  only figures this document needs
  notes/PROJECT.md          this document
  .gitignore
  ```
  `.DS_Store` is already tracked by git. Run `git rm --cached .DS_Store` once in the next commit so the `.gitignore` entry takes effect.
- **Note (2026-11-22):**
  - The `.DS_Store` step is done.
  - `scripts/` now also holds 11–13, the v1.2–v1.4 checks.
  - `src/reid/models/` now also holds `v1_4_new_rank.py`. From v1.5 it also holds `v1_5.py`.
  - Numbering: 0x = data, 1x = validation of a model, 20 = submissions.
- **Note (2026-11-23):** `scripts/` also holds 14–19 and 21–31. `src/reid/models/` also holds `v1_4_new_rank.py`, `v1_5.py`, `v2_lda.py` (v1.6). The kept CSVs are submissions #1–#5.
- **Note (2026-11-28, cleanup):** Removed files with no further use: `site/` (run tracker for the lab servers), `notes/approaches_summary.md` (24 Nov summary, superseded by this document and `notes/EXPERIMENTS.md`), and `experiments/BACKLOG.md`, `registry.json`, `TEMPLATE.md`, `I001_multi_machine_handoff.md` (stale; the inlier checksum is in `experiments/PROTOCOLS.md`). Renamed for unique, consistent names: scripts 34 `tune_v1_8` → `34_tune_v1_5.py`, 35 `validate_species_share` → `38_validate_v1_5a.py`, `52_v1_7_tweak_sweep.py` → `27_tune_v1_4.py`, `42_score_local_holdout.py` → `42_score_holdout_csv.py` (it scores a CSV; 43 runs a model), `experiments/neighbor-rerank-2026-11-24.csv` → `experiments/v1_8_neighbor_rerank.csv`, `notes/overview.md` → `notes/OVERVIEW.md`. `src/reid/` module names and submission CSV names are unchanged: the notebooks and saved-model checks depend on the module names, and the CSV names are what Kaggle shows.
- **Why:**
  - Plain `.py` files give clean per-person diffs [INSTR 3].
  - The one-document rule (D-013).
- **Alternatives:**
  - The D-009 layout: too many documents.
  - Notebook-only development: merge conflicts and poor per-person history.
- **Status:** accepted (team accepted D-009 and asked for this simplification)

**D-015 · 2026-11-22 · The final notebook runs on its own**
- **Decision:**
  - The final notebook must not import from `src/`. All code it needs is inside the notebook, in case Kaggle has to run it.
  - We keep developing in `src/` for now, and keep those modules small and self-contained so they're easy to copy in.
- **Why:**
  - Team decision.
  - It's unclear whether Kaggle runs our code or only receives CSVs (Q-03).
- **Alternatives:** Have the notebook import `src/`. That breaks if the notebook has to run on Kaggle.
- **Status:** accepted

**D-016 · 2026-11-22 · SIFT files: location, loading and git**
- **Decision:**
  - The two SIFT folders were moved from the repository root into `reid_student_data_main/`, which is where the team meant to put them.
  - `src/reid/data.py::SiftStore` loads one photo's keypoints at a time, from either a real `.npz` file or an unzipped folder.
  - Both are git-ignored, at about 600 MB.
  - SIFT is not used in any model yet.
- **Why:**
  - The PDF's format and loading instructions [PS p.10].
  - The files arrived unzipped (§2).
  - The size is too big for GitHub.
- **Alternatives:**
  - Load all keypoints into memory at once: about 600 MB, not needed yet.
  - Commit the files: too large.
- **Status:** accepted (team instruction). The folder move is mine; please confirm.

**D-017 · 2026-11-22 · Never read the training photos (`train_images_*/`)**
- **Decision:** No code opens these folders, and they are git-ignored.
- **Why:**
  - "The provided features are the only representation of the images you may use."
  - "Not allowed: Computing new features from images" [PS p.11].
- **Alternatives:** None that the rules permit.
- **Status:** proposed (already followed). See Q-10.

**D-018 · 2026-11-22 · Submission #1 is a probe: `new_individual` for every photo**
- **Decision:** Upload `sample_submission.csv` unchanged as submission #1. Its public score equals the share of new animals among the public 30% of test photos.
- **Why:** That share sets the validation mix (D-012) and the v1 threshold (D-019).
- **Alternatives:** Rely on our rough estimate (§2) without measuring.
- **Result (2026-11-22):** public score 0.31113, so about 31% of test photos are new, against our estimate of about 51% (§2). This led to D-020.
- **Status:** accepted (team decision). Uploaded 2026-11-22.

**D-019 · 2026-11-22 · v1 threshold = 0.525, tuned on validation seeds 0–4**
- **Decision:**
  - Choose the threshold that maximises MAP@5 weighted to the test's species mix, averaged over validation seeds 0–4.
  - Report on different seeds (100–104).
  - Use one threshold for both species.
- **Why:**
  - It's the best on the tuning seeds (0.855; §4, v1).
  - Separate report seeds keep the reported score honest.
  - It stays within about 0.012 of the best for any plausible new-animal share.
- **Alternatives:**
  - Per-species thresholds: worth about +0.009. Saved for v2 so the improvement is shown and explained there.
  - Tuning on the public leaderboard: it only sees 30% of test and invites overfitting.
- **Note (2026-11-22):** v1.2 and v1.3 rechecked this under the 31/31 split (§4). Retuning gains at most 0.005, and per-species thresholds add no reliable gain. The threshold stays at 0.525, and per-species thresholds are dropped.
- **Status:** proposed

**D-020 · 2026-11-22 · Validation: 31% new animals for both species**
- **Decision:** Set the validation split's new-animal share to 31% for hyena and for leopard, replacing the 40% / 60% in D-012. Everything else in the split stays the same. Use it for all tuning from v2 onwards. v1 keeps its threshold (D-019) so it stays the documented baseline.
- **Why:** The probe measured about 31% new animals among the public test photos (D-018, public score 0.31113).
- **Alternatives:**
  - Keep 40% / 60%: now known to be too high.
  - Scale the old per-species gap down, e.g. 22% / 38%: that gap came from the estimate that just proved wrong, so it isn't trustworthy.
  - A second probe for the per-species shares (Q-12): costs a submission.
- **Note (2026-11-22):** v1.2–v1.4 and the v1.4 submission already use 31% / 31%, so in practice the team is following this. Please accept it formally or say otherwise.
- **Status:** proposed. If accepted, D-012 becomes "replaced by D-020".

**D-021 · 2026-11-22 · Validation: tune and report on different animals**
- **Decision:**
  - Split the animals of each species into two fixed halves, A and B (seed 2026).
  - Tune on queries from one half and report on queries from the other, then swap. The other half stays in the gallery.
  - Report both folds separately.
  - Used from v1.3 onwards (§3, step 4).
- **Why:**
  - With only separate seeds, the same animals can appear in both tuning and reporting.
  - A model that learns from query features, like v1.4, could learn things about specific animals. Different animals make the reported score honest.
- **Alternatives:**
  - Separate seeds only (D-019): weaker separation.
  - More than two halves: more stable numbers, but slower. Worth doing if fold differences matter.
- **Status:** proposed (introduced by the team in v1.3; team to accept)

**D-022 · 2026-11-22 · v1.4 = v1 ranking plus a learned position for `new_individual`**
- **Decision:** The model described in §4, v1.4: logistic regression from scikit-learn, with `new_individual` placed at the rank with the highest expected MAP@5.
- **Why:**
  - It delivers the flexible placement noted in D-007.
  - It gains about +0.01 on both D-021 folds.
  - It's allowed: logistic models, scikit-learn [PS p.11].
- **Alternatives:**
  - Per-species thresholds: no reliable gain (v1.2, v1.3).
  - Keep v1's rank 1-or-2 rule: simpler, about 0.01 lower.
- **Result (2026-11-22):** submission #3, public score 0.78436 (v1: 0.768).
- **Status:** proposed (built by the team; team to accept). Whether it counts as one of the three versions is Q-14.

**D-023 · 2026-11-23 · Checks after v1.4 stay local; the spot-count model is the one that gained**
- **Decision:** Record the six checks in §4, "Checks after v1.4". Do not submit any of them yet. The only one that gained is v1.4 plus lined-up SIFT spot counts (`scripts/12_validate_v1_2.py`): about +0.014 on both D-021 folds, on top of v1.4. Grouping unlabelled queries, temporary names, background subtraction, and a fixed same-side bonus or penalty are dropped.
- **Why:**
  - The dropped checks were flat or worse on the 31/31 report seeds (§4).
  - The spot count is a match of the provided SIFT keypoints (ratio test and a geometric check), which is allowed [PS p.11]. It is not a feature computed from an image.
- **Alternatives:**
  - Submit the spot-count model now. Left to the team. There is no public score yet.
  - Re-rank the top 20–50 animals with RootSIFT and an OpenCV affine. Not run.
- **Status:** replaced by D-024

**D-024 · 2026-11-23 · Submit the spot-count model as submission #4**
- **Decision:** Call the spot-count model v1.5, not v2, and upload it as submission #4. The file is `submissions/05_v1.2.csv`, written by `python3 scripts/13_make_submission.py v1.5`, in the same way as submissions #1–#3. Training uses the same five splits as submission #3 (seeds 0–4, 31% new). The five checks that did not gain stay dropped and are not submitted.
- **Why:** It is the only check after v1.4 that gained, about +0.014 on both D-021 folds (§4). The animal order is still v1's, same as v1.4, so the v1.x series fits. v2 stays free for a model that changes the similarity scores (Q-14).
- **Alternatives:**
  - Name it v2 now. That would use up the next full version on a placement change.
  - Re-rank the top 20–50 animals with RootSIFT and an OpenCV affine. Not run.
- **Result (2026-11-23):** submission #4, public score 0.78742 (v1.4: 0.78436).
- **Status:** proposed (team to accept)

**D-025 · 2026-11-23 · v2 = PCA→LDA fused ranking + sift-aware placement**
- **Decision:** Submission #5 is `submissions/sub-05-v2-2026-11-23.csv` (`python3 scripts/13_make_submission.py v2`). Ranking uses per-species PCA(512)→LDA(128) fused with the original cosine at α=0.5. Placement is the v1.4 logistic model with v1.5's lined-up SIFT counts as extra inputs.
- **Status:** replaced by D-027 (renamed v1.6)

**D-027 · 2026-11-23 · Call the LDA model v1.6, keep it as submission #5**
- **Decision:** The PCA→LDA fused ranking is **v1.6**, not v2. The file is `submissions/06_v1.3.csv`, written by `python3 scripts/13_make_submission.py v1.6`. Local MAP@5 0.844 / 0.866 on the D-021 folds. Shared code still lives in `src/reid/models/v2_lda.py`.
- **Why:** Keep the v1.x series. This is the ranking change with a real local gain.
- **Result (2026-11-23):** submission #5, public score 0.80290 (v1.5: 0.78742).
- **Status:** proposed

**D-028 · 2026-11-24 · The new-animal decision may use similarities between test photos ("test twins")**
- **Decision:** From v1.7, the placement model also gets, for each test photo, how similar it is to the *other test photos* (its closest three, how many are above 0.6 / 0.7, and whether its closest one agrees on the top animal). No labels, no hand-labelling, no clustering into names; the catalogue ranking itself is unchanged. Replaces D-008.
- **Why:**
  - A new animal has all its photos in the test set, so its photos look like each other but not like the catalogue. That is a clue the catalogue alone cannot give.
  - The rules allow it: the "Not allowed" list (other data, new features from images, pre-trained models, deep-learning frameworks, AutoML, LLM predictions, hand-labelling, sharing between teams) does not include it, the provided features "may be transformed, combined, reduced and matched … in any way the allowed models permit", and graph clustering is an allowed model [PS p.11–12]. The problem statement itself notes that "the same new individual can appear in several test images" [PS p.9].
  - We could not ask the TA (Q-04), so this is a team judgement, recorded here.
- **Caution:** validation overstates the gain. 16% of validation queries have a near-identical query twin against 8.5% of real test photos (§4, checks after v1.4), so expect less on Kaggle than locally.
- **Alternatives:** Keep D-008 (each photo on its own): safer if a strict reading applies, about 0.01 lower locally.
- **Status:** accepted by Aryan on 2026-11-24; the rest of the team to confirm

**D-029 · 2026-11-24 · v1.7 = v1.6 + MLP blend + SIFT bonus + test twins + boosted placement; submission #6**
- **Decision:** Submission #6 is `submissions/07_v1.4.csv`, written by `python3 scripts/13_make_submission.py v1.7`. All model code is in `src/reid/models/v1_7.py`, the same module `scripts/24_validate_v1_4.py` validates, so the validated code is the submitted code.
- **Why:** +0.027 / +0.022 over v1.6 on the D-021 folds, gaining on every seed in both directions (§4, v1.7). Each addition was measured on its own first.
- **Alternatives:**
  - logistic or MLP placement: 0.003–0.006 lower
  - SIFT on 15 animals × 5 photos: no gain, slower
  - v1.7 without test twins: about 0.009 lower locally, but does not depend on D-028
- **Result (2026-11-24):** submission #6, public score 0.82790 (v1.6: 0.80290).
- **Status:** proposed (team to accept)

**D-030 · 2026-11-24 · Judge new models on a test-like split (groups at 0.72) as well as the old one**
- **Decision:** From now on, report every new model's score on the split with near-duplicate groups at **0.72** (`scripts/37_check_test_like_ruler.py`) next to the 0.85 split (D-012, D-020, D-021). Prefer a change only if it gains on the 0.72 split too. Keep 0.85 for continuity with earlier rows.
- **Why:**
  - The 0.85 threshold was chosen under the 40/60 share, before the probe (§3).
  - At 0.72, v1.6 and v1.7 score 0.792 and 0.813 locally against 0.803 and 0.828 on Kaggle, and the gain between them (+0.021) matches Kaggle's (+0.025). The 0.85 split is about 0.05 optimistic for both (§3, test-like validation).
  - A ruler that predicts Kaggle lets us test ideas without spending submissions.
- **Alternatives:**
  - Groups at 0.75: still about 0.02 optimistic.
  - A mixed split that also matches the test's share of query twins: better in principle, not built yet.
  - Train placement on 0.72 splits as well: +0.004 to +0.007 on average but inconsistent across folds; not adopted yet.
- **Status:** proposed (team to accept)

**D-031 · 2026-11-24 · v1.8 = v1.7 + PLDA and filtered-spot placement inputs, 10 training splits; submission #7**
- **Decision:** Submission #7 is `submissions/08_v1.5.csv`, written by `python3 scripts/13_make_submission.py v1.8` from `src/reid/models/v1_8.py`, the module `scripts/33_validate_v1_5.py` validates. The ranking is unchanged from v1.7. For the submission, the keypoint filter learns from all training photos, never test photos.
- **Why:** It beats v1.7 on both folds and both rulers: +0.003 / +0.002 on the 0.85 split, +0.008 / +0.010 on the 0.72 split, which tracks Kaggle (§4, v1.8).
- **Alternatives:**
  - only PLDA inputs or only filtered spots: each gains on one fold only
  - keypoint filter as a ranker (SIFT-first): loses on hard queries
  - keep v1.7: about 0.009 lower on the 0.72 ruler
- **Result (2026-11-24):** submission #7, public score 0.83486 (v1.7: 0.82790). It meets the rule below, so v1.8 is the model to upload last unless something better appears.
- **Rule for the final upload (27 Nov):** upload v1.8 last if its public score is not clearly below v1.7's (no lower than about 0.822); otherwise keep v1.7. Kaggle's public slice is only about 840 photos, so the validation on both rulers carries more weight than a small public difference.
- **Status:** proposed (team to accept)

**D-032 · 2026-11-24 · Try same-species query-neighbor votes for identity ranking**
- Add a small vote from the five closest same-species queries to the top-four identity scores; keep the v1.8 `new_individual` positions. The method uses only provided descriptors and model predictions.
- On the 0.72 ruler, one-seed full MAP with v1.7 placement features changed A→B 0.79506→0.79448 and B→A 0.81931→0.81935. A known-identity-only check was mixed (−0.00183 / +0.00346). The full-MAP result is flat-to-slightly-worse, not an established v1.8 improvement.
- Keep the generated CSV in `experiments/v1_8_neighbor_rerank.csv`, outside upload-ready submissions. Do not adopt this reranker.
- Discard the first placement comparison: it fitted and scored on the same query labels.
- **Status:** dropped

**D-033 · 2026-11-24 · Probe 2: measure the new-animal share per species**
- **Decision:** Submission #8 (`submissions/02_probe2.csv`, `python3 scripts/13_make_submission.py probe-hyena`) gives `new_individual` to every hyena photo and a placeholder label to every leopard photo. A label that is not a training identity "simply never counts as correct" [PS p.10], so leopard rows score 0 and the public score equals (new hyenas) ÷ (all public photos).
- **Result:** public score 0.17554. Hyena new share ≈ 0.17554 ÷ 0.436 ≈ **40%**; leopard new share ≈ (0.31113 − 0.17554) ÷ 0.564 ≈ **24%**. Each is about ±0.04, because the public slice is a random 30% of test.
- **Why:** since D-020 every model learned to place `new_individual` as if both species were 31% new. If the true shares differ, the decision is miscalibrated per species. This is estimating a base rate (prior or label-shift correction) from one aggregate number, like probe #1 (D-018). It reveals nothing about individual photos.
- **Alternatives:** keep 31% for both (now known to be off by about ±8 points per species); guess the split from validation (the v1.2 check showed several splits fit 31% overall).
- **Next:** retrain the placement model on 40% / 24% splits and validate on 40% / 24% report splits against v1.8 as is (`scripts/38_validate_v1_5a.py`).
- **Status:** proposed (team to accept)

**D-034 · 2026-11-24 · v1.9 = v1.8 with placement trained on 40% new hyenas / 24% new leopards; submission #9**
- **Decision:** `submissions/09_v1.5a.csv`, written by `python3 scripts/13_make_submission.py v1.9` (the v1.8 code with `MEASURED_NEW_SHARE`). Upload on 25 Nov; 24 Nov's three slots are used.
- **Why:** Probe 2 (D-033) measured the shares. On 40/24 report splits, retraining gains +0.010 / +0.001 on the test-like ruler and +0.000 / +0.001 on the old one, never negative (§4, v1.9).
- **Alternatives:** keep v1.8's 31% / 31% (calibrated to a share now known to be off); per-species thresholds (no reliable gain in v1.2, but those were tuned on assumed shares).
- **Final-upload rule:** as D-031. Take whichever of v1.8 and v1.9 is better on validation, unless its public score is clearly lower (more than about 0.01).
- **Result (2026-11-25):** public 0.82998 against v1.8's 0.83486. Because the two files differ on only about 3% of rows, a 0.005 drop is meaningful. **Replaced: v1.8 stays the final model** (D-031).
- **Status:** proposed, then rejected by its own result (v1.8 kept)

**D-035 · 2026-11-25 · v2.0 = v1.8 + hubness inputs + filtered-spot re-rank, placement trained on 0.85 and 0.72 splits; submission #10**
- **Decision:** `submissions/10_v1.5b.csv`, written by `python3 scripts/13_make_submission.py v2.0` from `src/reid/models/v2_0.py`. Final upload on 27 Nov: v2.0, with v1.8 as the fallback. *Superseded by D-046.*
- **Why:** Locally, the test-like ruler (which tracks Kaggle) gains +0.020 / −0.001 and the old ruler −0.001 / −0.003 (`scripts/39_validate_v1_5b.py`). Since the rulers disagreed, Kaggle decided: 0.83815 against v1.8's 0.83486. The two files differ on only about 5% of rows, so the +0.003 is suggestive rather than proof, but Kaggle and the test-like ruler point the same way.
- **Alternatives:** keep v1.8 (consistent on both rulers, 0.003 lower on Kaggle); keep only the filtered re-rank (+0.004 / −0.001 on the test-like ruler, not uploaded).
- **Status:** proposed (team to accept)

---

**D-039 · 2026-11-24 · v2 pipeline uses only allowed libraries**
- **Decision:** The v2 line lives in `src/reid/` with numpy, scipy, scikit-learn, LightGBM, and opencv for
  keypoint matching only. Submissions are written by `scripts/13_make_submission.py` and validated by
  `../scripts/03_validate.py`.
- **Why:** course rules ban deep-learning frameworks in the method.
- **Status:** accepted

**D-040 · 2026-11-24 · v2: exhaustive SIFT fused into the ranking**
- **Decision:** Match every photo against every same-species photo once (`python3 -m reid.sift_allpairs`), store
  the inlier counts, add 0.08·log(1+spots) to every photo score; linked test photos share evidence; placement gets
  spot, twin and PLDA inputs. Validated by `../scripts/03_validate.py`.
- **Why:** +0.018 over v1.8 on the 0.72 ruler (0.841 vs 0.823), both folds.
- **Alternatives:** looser matcher, whitened RootSIFT (no recall gain); learned pair fusion (worse);
  metric learning (ties LDA).
- **Status:** proposed (team to accept)

**D-041 · 2026-11-24 · v2.1 = v2 + pseudo-catalogue, MLP blend, cluster/side placement inputs**
- **Decision:** `submissions/11_v2.csv` from `python3 scripts/13_make_submission.py
  v2.1`, using the inlier table from `python3 -m reid.sift_allpairs`. Fitted models are saved to
  `models/v2.1/`. Slot #8 on Kaggle was already probe 2 (`sub-08-v0.1`).
- **Why:** 0.845 / 0.866 (mean 0.856) vs v2 0.841, gains on both folds; first change that raises top-4
  recall (0.877 → 0.892).
- **Alternatives:** strong-spot step bonus (+0.001, noise); per-species γ and side inputs alone (noise).
- **Status:** accepted. Numpy validation 0.8555. Public ≈ 0.84.

**D-036 · 2026-11-24 · v2.2 = v2.1 + learned candidate re-ranker (`sub-09-v2.2`)**
- **Decision:** `submissions/12_v2.1.csv` from `python3 scripts/13_make_submission.py v2.2`. The 20 best
  animals of v2.1 are re-ordered by a LightGBM `LGBMRanker` (15 leaves, truncation 5, 400 trees) trained on 10
  splits of train; placement is trained on splits re-ranked out-of-fold. Models in `models/v2.2/`.
- **Why:** numpy validation 0.8675 / 0.8781 (mean 0.8728) vs v2.1 0.8555; thinned 0.8676 vs 0.8478. Known rank-1
  0.80–0.83 → 0.84–0.86. This is a second model (listwise re-ranker), not a threshold tweak.
- **Alternatives:** v2.1 (0.856); 30 candidates / bagging / P(new) prior — all within noise.
- **Status:** accepted as fallback. Upload v2.5 last; keep v2.2 if v2.5 is clearly worse.

---

**D-037 · 2026-11-25 · Local train holdout**

- **Decision:** `scripts/41_make_local_holdout.py` carves a labeled, test-like holdout from
  **train.csv** (seed 100, tau 0.72, 31% new per species, subsampled to the real test's species mix)
  → 1,493 `tr_` queries (463 new), 4,529 gallery photos, answers in `local_holdout/holdout_answers.csv`.
  `scripts/42_score_holdout_csv.py` / `scripts/43_score_local_holdout.py` score it with gallery-only
  fitting. This is a second local ruler cut from train.csv.
- **Why:** a frozen split that matches the test's new-animal share and species mix, independent of
  the A/B halves used for development.
- **Status:** done. Empty sample scores MAP@5 0.3101 (known 0.0000 / new 1.0000). v2.2 leads v2.1
  and v2.3 on this split (H001–H004).

**D-038 · 2026-11-25 · v2.5 = v2.2 + second pseudo-catalogue pass; submission #12 recommended**
- **Registry correction:** this decision was previously also labeled D-037; the local-set decision keeps D-037.
- **Decision:** `submissions/14_v2.2.csv` from `python3 scripts/13_make_submission.py v2.5`. Pass 1 is
  v2.2; photos whose placement P(top-1 right) ≥ 0.8 become extra catalogue photos of their top animal; pass 2 refits
  the re-ranker and placement on the new evidence. All pass-1 sets for training splits are cross-fitted.
- **Why:** thinned ruler: 0.8702 / 0.8698 (0.8700) vs v2.2 0.8673 / 0.8678 (0.8676), better on both halves.
  Expected public ≈ 0.862.
- **Alternatives tried and dropped:** bagged re-rankers, prior correction of P(new), cluster-consistent
  calls, opposite-flank evidence, 30 candidates: all within noise of v2.2.
- **Status:** proposed (team to accept). Fallback: v2.2 (`sub-09`).

---

**D-042 · 2026-11-26 · v2.6 adds pairwise second-pass reranking**
- **Decision:** Blend pairwise preferences with stock LambdaRank scores for the
  known candidates. Stock v2.5 placement selects the slot for `new_individual`.
- **Result:** 0.87200 against 0.87100 on the paired thinned ruler.

**D-043 · 2026-11-26 · v2.7 adds scratch novelty evidence**
- **Decision:** Add 52 scratch V8 features to the cross-fitted second-pass
  placement model. The features summarize descriptor agreement, view and gallery
  support, SIFT evidence, and unlabeled query neighbors. The keypoint filter is
  fitted on the tuning animal half during validation.
- **Result:** 0.87359 against 0.87117 on the paired thinned ruler. This is an
  exploratory local result. A public score is pending.

---

**D-044 · 2026-11-26 · Trial of placement calibrated on pairwise ranks**
- **Decision:** Use out-of-fold pairwise candidate positions as placement targets
  and include pairwise scores and gaps at fit and prediction time.
- **Result:** 0.87441 versus 0.87359 on the cached thinned ruler. Public MAP@5 was 0.86587.

**D-045 · 2026-11-26 · Release v2.8 with an 80/20 placement blend**
- **Decision:** Combine the v2.7 and pairwise-aware placement probabilities with
  weights 0.80 and 0.20. Use the blended probabilities for the novelty slot.
- **Result:** 0.87383 local MAP@5 and 0.87052 public MAP@5.

**D-046 · 2026-11-26 · v2.9 = v2.8 + reverse-neighbour re-ranker inputs; final upload**
- **Decision:** `submissions/17_v2.6.csv` from `python3 scripts/13_make_submission.py v2.9`. Five inputs
  per candidate animal for the LambdaRank re-ranker, from the photo scores v2.1 already builds: CSLS-corrected score
  (v2.0's hubness idea, now in the ranking), reverse rank, k-reciprocal photo count, claim count, same-flank best score.
  **Final upload on 27 Nov: v2.9**, fallback v2.8 (`sub-16`). Replaces D-035's choice.
- **Why:** thinned ruler, both versions on the same machine: 0.8751 / 0.8767 vs v2.8's 0.8742 / 0.8752 (+0.0012,
  better on both halves, known-animal accuracy up). Below the usual +0.002 bar, so it was uploaded as a check:
  public 0.87308 vs 0.87052 (+0.0026). Local and public agree. Details: `notes/EXPERIMENTS.md` §9.
- **Status:** proposed (team to accept). *Superseded by D-047.*

**D-047 · 2026-11-27 · v2.13 is the final upload; the report shows v1 → v2.1 → v2.13**
- **Decision:** final Kaggle upload `submissions/19_v3_first_run.csv` (v2.12's spot distinctiveness + within-class
  covariance whitening). The report notebook regenerates three models: Model 1 baseline (v1), Model 2 evidence fusion
  (v2.1), Model 3 learned re-ranking (v2.13), via the trimmed runner `../scripts/02_build_model.py`.
- **Why:** thinned ruler 0.8776 vs v2.9's 0.8747–0.8759; public 0.87717 vs 0.87308. v2.13 builds directly on v2.1's code,
  so the three models form one line; each step fixes the previous model's main error (`notes/EXPERIMENTS.md` §12).
- **Status:** proposed (team to accept)

---

## 6. Open questions

**Open**

| # | Question | Why it matters | Who |
|---|---|---|---|
| Q-02 | The PDF asks for "three model versions in the final submission", but also says "only the final submission… will be considered". We assume the last Kaggle upload should be our best model and the notebook regenerates all three CSVs. Correct? | Which file we upload last | TA |
| Q-03 | Kaggle accepts both a **file upload** and a **notebook** submission (checked on the submit page, 2026-11-22). But the instructions talk about "the notebook submitted on Kaggle" [INSTR 1a, 1c]. Must each submission come from a Kaggle notebook, or is a CSV upload with the code tagged in Git enough? | How we package and submit every model (D-015) | TA |
| Q-06 | Is `aryankhare2110/ml-project-implementation` the group representative's repo, and has the TA been added as a collaborator? | Rule [INSTR 1a–b] | Team |
| Q-07 | Our section only bans LLMs "to generate predictions or labels". It doesn't explicitly allow AI coding assistants. Is that confirmed? | We use one | TA (asked) |
| Q-09 | What time and time zone is the 27 Nov deadline? | Planning the last upload | TA |
| Q-10 | The Kaggle competition includes `train_images_hyena/` and `train_images_leopard/` (train photos only, no test photos), but the PDF says "You do not get the images" and that the provided features are "the only representation of the images you may use". Is any use allowed, for example *looking* at a few train photos during error analysis to explain mistakes? Until the TA says yes, nobody opens them (D-017). | Academic-misconduct risk vs. clearer error analysis for the report | TA |
| Q-11 | 1,867 photos have 501–504 SIFT keypoints, but the PDF says "up to 500". Low priority. | Harmless for us; just a mismatch | — |
| Q-13 | The tagging rule says "the corresponding **notebook** must be tagged". For the probe and v1 we tag the commit holding the code and CSV, but there's no notebook yet. Is that enough, or does each submission need its own notebook? | Compliance with [INSTR 1c] | TA |
| Q-14 | The course asks for three model versions, each better than the last. Do v1.2–v1.5 count as versions, or only the ranking changes (v1, v1.6)? We named the LDA model v1.6 rather than v2 (D-027). | What goes in the final notebook and how we present the gains | Team |

**Resolved**
- **Q-01 (SIFT files missing):** the team added them on 2026-11-22. They arrived as unzipped folders (§2, D-016).
- **Q-04 (use test features without labels):** the TA could not be asked; the team decided to allow test-photo similarities in the new-animal decision (D-028, 2026-11-24).
- **Q-05 (tag format):** D-010 accepted.
- **Q-08 (spend a submission on the probe):** yes, D-018.
- **Q-12 (second probe for per-species shares):** done 2026-11-24, D-033: hyena about 40% new, leopard about 24%.
