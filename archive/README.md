# Archive

Everything from the course project that the final model doesn't need, kept for the record. Nothing here is maintained, and the archived scripts no longer run as they are (see the end of this page).

```
notes/
  project_log.md        data findings, validation design, results up to v2, numbered decision log (D-001 …)
  experiment_log.md     the v2 → v3 story
report.ipynb            the course report notebook
results/                per-split result tables behind individual decisions
scripts/                44 scripts, numbered in project order: NN_<verb>_<subject>.py
src/reid/               model code used only by side branches and dropped ideas
submissions/            every Kaggle submission, numbered in version order: NN_<version>.csv
```

## Version numbers

v1, v2 and v3 are the three report models. The steps between them are numbered from .1, and a letter marks a side branch that wasn't carried forward. During the project we used different numbers. The notes, the report notebook, and the contents of scripts and result tables still use them:

| Now | During the project | Now | During the project | Now | During the project |
|---|---|---|---|---|---|
| probe 1 | v0 | v1.5b | v2.0 | v2.4 | v2.7 |
| probe 2 | v0.1 | v1.6 | v2 | v2.5 | v2.8 |
| **v1** | v1 | **v2** | v2.1 | v2.6 | v2.9 |
| v1.1 | v1.4 | v2.1 | v2.2 | v2.6a | v2.10 |
| v1.2 | v1.5 | v2.1a | v2.3 | v2.6b | v2.11 |
| v1.3 | v1.6 | v2.1b | v2.4 | v2.7 | v2.12 |
| v1.4 | v1.7 | v2.2 | v2.5 | **v3** | v2.13 |
| v1.5 | v1.8 | v2.3 | v2.6 | v3a | v2.14 |
| v1.5a | v1.9 | | | | |

"v1.2" and "v1.3" in the old notes were threshold checks on v1, not models. Their scripts are now `04_check_threshold_shares.py` and `05_check_threshold_split.py`.

## Submissions

| File | Version | Public MAP@5 |
|---|---|---:|
| `01_probe1.csv` | `new_individual` for every photo | 0.31113 |
| `02_probe2.csv` | `new_individual` for hyenas only | 0.17554 |
| `03_v1.csv` | baseline | 0.76892 |
| `04_v1.1.csv` | learned `new_individual` placement | 0.78436 |
| `05_v1.2.csv` | + matched spot counts | 0.78742 |
| `06_v1.3.csv` | PCA→LDA fused ranking | 0.80290 |
| `07_v1.4.csv` | + MLP blend, SIFT bonus, test twins | 0.82790 |
| `08_v1.5.csv` | + PLDA, filtered keypoints | 0.83486 |
| `09_v1.5a.csv` | placement trained on per-species shares | 0.82998 |
| `10_v1.5b.csv` | + hubness inputs | 0.83815 |
| `11_v2.csv` | evidence fusion | 0.84707 |
| `12_v2.1.csv` | + LambdaRank re-ranker | not uploaded |
| `13_v2.1a.csv` | 30 candidates | ≈ 0.86 |
| `14_v2.2.csv` | second pass | 0.86495 |
| `15_v2.4.csv` | + pairwise ranking, novelty inputs | 0.86809 |
| `16_v2.5.csv` | placement blend | 0.87052 |
| `17_v2.6.csv` | + reverse-neighbour inputs | 0.87308 |
| `18_v2.7.csv` | + spot distinctiveness | not uploaded |
| `19_v3_first_run.csv` | + whitening, first run | 0.87717 |

The final v3 run, which scored 0.88238 public and 0.89407 private, is [`../submissions/v3.csv`](../submissions/v3.csv).

## Old script numbers

The notes sometimes refer to a script by its old number ("script 28"). File paths in the notes already point to the new names.

| Old | New | Old | New | Old | New |
|---|---|---|---|---|---|
| 01 | `01_explore_data` | 24 | `17_try_lda_sift_bonus` | 57 | `32_try_vlad` |
| 02 | `02_check_validation_split` | 25 | `18_try_query_expansion` | 33 | `33_validate_v1_5` |
| 10 | `03_validate_v1` | 26 | `19_try_reranker` | 37 | `34_tune_v1_5` |
| 11 | `04_check_threshold_shares` | 27 | `20_validate_v1_3` | 58 | `35_try_neighbor_rerank` |
| 12 | `05_check_threshold_split` | 28 | `21_try_opencv_sift` | 59 | `36_check_neighbor_rerank` |
| 13 | `06_validate_v1_1` | 29 | `22_try_triplet` | 40 | `37_check_test_like_ruler` |
| 14 | `07_try_unlabelled_test` | 31 | `23_try_more_ideas` | 38 | `38_validate_v1_5a` |
| 15 | `08_try_pseudo_ids` | 32 | `24_validate_v1_4` | 36 | `39_validate_v1_5b` |
| 16 | `09_try_sift` | 50 | `25_analyse_failures` | 35 | `40_analyse_failures_v2_1` |
| 17 | `10_try_background` | 51 | `26_try_keypoint_filter` | 41 | `41_make_local_holdout` |
| 18 | `11_try_viewpoint` | 52 | `27_tune_v1_4` | 42 | `42_score_holdout_csv` |
| 19 | `12_validate_v1_2` | 53 | `28_try_opposite_side` | 43 | `43_score_local_holdout` |
| 20 | `13_make_submission` | 54 | `29_try_per_species` | 60 | `44_try_multishot` |
| 21 | `14_try_lda` | 55 | `30_try_mlp_embedding` | 34 | `../scripts/03_validate` |
| 22 | `15_try_lda_v1_1` | 56 | `31_try_plda` | 61 | `../scripts/02_build_model` |
| 23 | `16_try_lda_boosts` | | | | |

## Running archived code

The archived scripts import model modules by their old names (`reid.models.v1_7`, `reid.models.v2` …), which were renamed or archived in the cleanup. To run one exactly as it was, check out commit `f6d5f07`, the last commit before the cleanup.

The competition data, course PDFs and the local holdout (which contains train labels) are not in the repository.
