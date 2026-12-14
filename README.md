<div align="left">

# Artemis

**Open-set re-identification of spotted hyenas and leopards, with classical machine learning only.**

Given a new photo of a hyena or a leopard, Artemis names the individual animal it shows, or says it is an animal nobody has catalogued yet (`new_individual`). Every animal's coat pattern is unique, like a fingerprint. Artemis compares a photo with a catalogue of 7,163 labelled photos of 550 animals and returns five ranked guesses.

![Kaggle](https://img.shields.io/badge/Kaggle-top%205%20in%20our%20batch-20BEFF?logo=kaggle&logoColor=white)
![MAP@5](https://img.shields.io/badge/private%20MAP%405-0.894-success)
<br>
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)

</div>

---

## The challenge

This started as a university machine-learning course project, run as a Kaggle competition. **We finished in the top 5 of our batch, with a final private-leaderboard MAP@5 of 0.894.** The rules allowed only classical machine learning: no deep-learning frameworks, no pretrained models and no new features computed from the images. Each photo came only as precomputed numbers:

- a **global descriptor** of 2,152 numbers summarising the whole photo;
- up to 500 **SIFT keypoints**: small points on the coat, each with a position and a 128-number description.

About 31% of test photos show animals that aren't in the catalogue, so the model must recognise known animals *and* notice unknown ones. Each answer is five ranked guesses, scored with **MAP@5**: 1 point if the right answer is first, 1/2 if second, down to 1/5 if fifth, and 0 otherwise.

---

## Results

| | Model | Idea | Kaggle public MAP@5 |
|---|---|---|---:|
| | v1, baseline | Cosine nearest neighbour; `new_individual` first when the best match is below a fixed threshold | 0.76892 |
| | v2, evidence fusion | PCA→LDA similarity, SIFT matches against every photo, an MLP, a pseudo-catalogue, and a learned decision on where `new_individual` goes | 0.84707 |
| **★** | **v3, final** | **A LightGBM LambdaRank model re-orders the 20 best candidates using per-animal evidence; refined new/known placement** | **0.88238** |

On the private leaderboard, which decides the final ranking and scores the other 70% of test photos, v3 scored **0.89407**.

v1, v2 and v3 are the three models. The steps between them are numbered v1.1, v1.2 … and v2.1, v2.2 …, and a letter (v2.1a) marks a side branch we tried and didn't carry forward.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/progress_dark.png">
  <img alt="Public MAP@5 of every uploaded version, rising from 0.769 (v1) through 0.847 (v2) to 0.882 (v3)" src="docs/figures/progress_light.png">
</picture>

Each step fixed the largest source of lost points in the one before. v1 lost most of its points deciding whether an animal was new. v2 added much stronger evidence and learned that decision. After v2, the right animal was usually in the top 20 but not at the top, so v2.1 learned to re-rank the shortlist: the biggest single gain. The full story is in [docs/experiments.md](docs/experiments.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/by_group_dark.png">
  <img alt="v3 local MAP@5 by type of query: 0.987 with 10+ matched spots, 0.957 for new animals, 0.427 with 1–2 catalogue photos, 0.371 with no same-flank photo" src="docs/figures/by_group_light.png">
</picture>

The final model is near-perfect when coat spots match and weak when they can't: when an animal has only one or two catalogue photos, or none of the same side.

---

## How the final model works

```mermaid
flowchart LR
    Q([query photo]) --> S["1 · Score<br/>every catalogue photo"]
    S --> T["2 · Shortlist<br/>the 20 best animals"]
    T --> R["3 · Re-rank<br/>LightGBM LambdaRank"]
    R --> P["4 · Place<br/>new_individual"]
    P --> O([five ranked guesses])
    P -. "pass 2: confident test photos<br/>join the catalogue" .-> S
```

| Step | What it does | How |
|---|---|---|
| **1 · Score** | Compares the query with every catalogue photo | `0.5 × cosine + 0.5 × LDA cosine + 0.08 × log(1 + matched SIFT spots)`, plus an MLP and evidence from similar test photos |
| **2 · Shortlist** | Keeps the 20 most likely animals | The right animal is in this list for 94% of known queries |
| **3 · Re-rank** | Reorders those 20 | LightGBM LambdaRank on 29 clues per animal: spot counts and how distinctive they are, reverse-neighbour signals, whitened similarity |
| **4 · Place `new_individual`** | Decides where "new animal" goes among the five guesses | Boosted trees estimate P(new), and it goes in the slot with the highest expected MAP@5 |

The whole pipeline runs twice. After the first pass, test photos the model is confident about join the catalogue as extra reference photos.

The full explanation, including how we validated without fooling ourselves, is in [docs/method.md](docs/method.md). Every version we tried, and why each one helped or didn't, is in [docs/experiments.md](docs/experiments.md).

---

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

---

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
submissions/v3.csv          the final Kaggle submission (MAP@5: public 0.88238, private 0.89407)
docs/                       method, experiment history and figures (figures/make_figures.py)
archive/                    everything else from the course project (see archive/README.md)
```

---

## Team

Aryan Khare, Prarthna Sharma, Shaurya Dubey and Aryan Kaushik. All four contributed to data exploration, modelling, experiments and the report.
