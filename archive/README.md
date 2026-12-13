# Archive

Everything from the course project that the final model doesn't need, kept for the record. Nothing here is maintained, and the archived scripts no longer run as they are (see below).

```
notes/
  project_log.md        data findings, validation design, results v0–v2.0, numbered decision log (D-001 …)
  experiment_log.md     the v2.1–v2.13 story
report.ipynb            the course report notebook
results/                per-split result tables behind the v1.8–v2.8 decisions
scripts/                44 scripts, numbered in project order: NN_<verb>_<subject>.py
src/reid/               model code used only by older versions (v1.8, v2.0, neighbour re-rank, OpenCV matching)
submissions/            every Kaggle submission, numbered by version: NN_<version>.csv
```

## Submissions

| File | Version | Public MAP@5 |
|---|---|---:|
| `01_v0.csv` | probe: `new_individual` for every photo | 0.31113 |
| `02_v0.1.csv` | probe 2: `new_individual` for hyenas only | 0.17554 |
| `03_v1.csv` | baseline | 0.76892 |
| `04_v1.4.csv` | learned `new_individual` placement | 0.78436 |
| `05_v1.5.csv` | + matched spot counts | 0.78742 |
| `06_v1.6.csv` | PCA→LDA fused ranking | 0.80290 |
| `07_v1.7.csv` | + MLP blend, SIFT bonus, test twins | 0.82790 |
| `08_v1.8.csv` | + PLDA, filtered keypoints | 0.83486 |
| `09_v1.9.csv` | placement trained on per-species shares | 0.82998 |
| `10_v2.0.csv` | + hubness inputs | 0.83815 |
| `11_v2.1.csv` | all-pairs SIFT + pseudo-catalogue | 0.84707 |
| `12_v2.2.csv` | + LambdaRank re-ranker | not uploaded |
| `13_v2.3.csv` | 30 candidates | ≈ 0.86 |
| `14_v2.5.csv` | second pass | 0.86495 |
| `15_v2.7.csv` | + pairwise ranking, novelty inputs | 0.86809 |
| `16_v2.8.csv` | placement blend | 0.87052 |
| `17_v2.9.csv` | + reverse-neighbour inputs | 0.87308 |
| `18_v2.12.csv` | + spot distinctiveness | not uploaded |
| `19_v2.13.csv` | + whitening (first run) | 0.87717 |

The final v2.13 run, which scored 0.88238, is [`../submissions/v2.13.csv`](../submissions/v2.13.csv).

## Old script numbers

The notes were written before the cleanup and sometimes refer to a script by its old number ("script 28"). File paths in the notes already point to the new names.

| Old | New | Old | New | Old | New |
|---|---|---|---|---|---|
| 01 | `01_explore_data` | 24 | `17_try_lda_sift_bonus` | 57 | `32_try_vlad` |
| 02 | `02_check_validation_split` | 25 | `18_try_query_expansion` | 33 | `33_validate_v1_8` |
| 10 | `03_validate_v1` | 26 | `19_try_reranker` | 37 | `34_tune_v1_8` |
| 11 | `04_validate_v1_2` | 27 | `20_validate_v1_6` | 58 | `35_try_neighbor_rerank` |
| 12 | `05_validate_v1_3` | 28 | `21_try_opencv_sift` | 59 | `36_check_neighbor_rerank` |
| 13 | `06_validate_v1_4` | 29 | `22_try_triplet` | 40 | `37_check_test_like_ruler` |
| 14 | `07_try_unlabelled_test` | 31 | `23_try_more_ideas` | 38 | `38_validate_v1_9` |
| 15 | `08_try_pseudo_ids` | 32 | `24_validate_v1_7` | 36 | `39_validate_v2_0` |
| 16 | `09_try_sift` | 50 | `25_analyse_failures` | 35 | `40_analyse_failures_v2` |
| 17 | `10_try_background` | 51 | `26_try_keypoint_filter` | 41 | `41_make_local_holdout` |
| 18 | `11_try_viewpoint` | 52 | `27_tune_v1_7` | 42 | `42_score_holdout_csv` |
| 19 | `12_validate_v1_5` | 53 | `28_try_opposite_side` | 43 | `43_score_local_holdout` |
| 20 | `13_make_submission` | 54 | `29_try_per_species` | 60 | `44_try_multishot` |
| 21 | `14_try_lda` | 55 | `30_try_mlp_embedding` | 34 | `../scripts/03_validate` |
| 22 | `15_try_lda_v1_4` | 56 | `31_try_plda` | 61 | `../scripts/02_build_model` |
| 23 | `16_try_lda_boosts` | | | | |

## Running archived code

The archived scripts import model modules by their old names (`reid.models.v1_7`, `reid.models.v2` …), which were renamed or archived in the cleanup. To run one exactly as it was, check out commit `f6d5f07`, the last commit before the cleanup.

The competition data, course PDFs and the local holdout (which contains train labels) are not in the repository.
