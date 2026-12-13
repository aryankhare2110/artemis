# Artemis

**Open-set re-identification of spotted hyenas and leopards.**

Given a new photo of a hyena or a leopard, Artemis names the individual animal it shows, or says it is an animal nobody has catalogued yet (`new_individual`). Every animal's coat pattern is unique, like a fingerprint. Artemis compares a photo with a catalogue of 7,163 labelled photos of 550 animals and returns five ranked guesses.

It started as a university machine-learning course project run as a Kaggle competition. The rules allowed only classical machine learning: no deep-learning frameworks, no pretrained models and no new features computed from the images. Each photo came only as precomputed numbers:

- a **global descriptor** of 2,152 numbers summarising the whole photo;
- up to 500 **SIFT keypoints**: small points on the coat, each with a position and a 128-number description.

## Results

Scored with MAP@5: 1 point if the right answer is the first guess, 1/2 if second, down to 1/5 if fifth, and 0 if it is not among the five guesses.

| | Model | Idea | Kaggle public MAP@5 |
|---|---|---|---:|
| | v1, baseline | Cosine nearest neighbour; `new_individual` first when the best match is below a fixed threshold | 0.76892 |
| | v2, evidence fusion | PCA→LDA similarity, SIFT matches against every photo, an MLP, a pseudo-catalogue, and a learned decision on where `new_individual` goes | 0.84707 |
| **★** | **v3, final** | **A LightGBM LambdaRank model re-orders the 20 best candidates using per-animal evidence; refined new/known placement** | **0.88238** |

**Version numbers:** v1, v2 and v3 are the three models. The steps between them are numbered v1.1, v1.2 … and v2.1, v2.2 …, and a letter (v2.1a) marks a side branch we tried and didn't carry forward.

The final model adds 0.113 over the baseline. On our local validation it puts `new_individual` first for 91.5% of new animals and the right animal first for 85.5% of known ones.

## How the final model works

```
query photo
   │
   ▼
1. Score every catalogue photo     0.5 × cosine + 0.5 × LDA cosine + 0.08 × log(1 + matched SIFT spots)
   │                               an MLP, similar test photos and confident test photos add evidence
   ▼
2. Shortlist the 20 best animals
   │
   ▼
3. Re-rank them                    LightGBM LambdaRank on ~30 clues per animal: spot counts and how
   │                               distinctive they are, reverse-neighbour signals, whitened similarity …
   ▼
4. Place new_individual            boosted trees estimate P(new) and put it where the expected score is highest
   │
   ▼
five ranked guesses
```

The whole pipeline runs twice. After the first pass, test photos the model is confident about join the catalogue as extra reference photos.

The full explanation, including how we validated without fooling ourselves, is in [docs/method.md](docs/method.md). Every version we tried, and why each one helped or didn't, is in [docs/experiments.md](docs/experiments.md).

## Running it

You need the competition data, which this repository does not include. Put it in `reid_student_data_main/` (`train.csv`, `test.csv`, `miewid_features.npy`, `miewid_ids.csv`, and the SIFT files).

```bash
pip install -r requirements.txt

python3 scripts/01_match_sift.py        # 1. match SIFT spots between all same-species photo pairs
                                        #    (slow: about an hour on 64 cores; cached in cache/)
python3 scripts/02_build_model.py v3    # 2. train the final model and write outputs/v3.csv
python3 scripts/03_validate.py          # 3. score v3 locally on the thinned ruler

python3 scripts/02_build_model.py v1    # the baselines, for comparison
python3 scripts/02_build_model.py v2
python3 scripts/02_build_model.py check submissions/v3.csv   # check a submission file's format
```

Fitted models are saved to `models/<version>/models.pkl` and reused while the code, data and library versions match. `--mode train` only fits; `--mode infer` only predicts.

On macOS, LightGBM may need `DYLD_FALLBACK_LIBRARY_PATH` pointed at scikit-learn's bundled `.dylibs` folder.

## Repository layout

```
scripts/
  01_match_sift.py          all-pairs SIFT matching
  02_build_model.py         train a model and write its submission file
  03_validate.py            local validation (thinned ruler)
src/reid/
  data.py                   loading the descriptors, SIFT keypoints and labels
  sift_allpairs.py          RootSIFT matching with ratio test, mutual check and RANSAC
  validation.py             splits that hide whole animals, near-duplicate groups
  metrics.py                MAP@5 and the submission checker
  plda.py                   probabilistic LDA ("known animal or new?" scores)
  keypoint_filter.py        learned filter for background-like keypoints
  models/
    pipeline.py             the final model: evidence fusion, re-ranking, two passes
    knn_baseline.py         v1: cosine nearest neighbour + threshold
    lda_projection.py       PCA → LDA projection
    spot_counts.py          matched-spot counts per candidate
    mlp_blend.py            MLP scores and test-twin evidence
    new_placement.py        where to insert new_individual (expected MAP@5)
    pairwise_ranker.py      "right animal vs strongest rival" preferences
    novelty_features.py     extra new-versus-known evidence
submissions/v3.csv          the final Kaggle submission (public MAP@5 0.88238)
docs/                       method and experiment history
archive/                    everything else from the course project (see archive/README.md)
```

## Team

Aryan Khare, Prarthna Sharma, Shaurya Dubey and Aryan Kaushik. All four contributed to data exploration, modelling, experiments and the report.
