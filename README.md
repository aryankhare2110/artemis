# no-larp-zone

Wildlife Re-Identification (Kaggle, ML course project). The repo name is temporary and will change later.

The [experiment log](notes/EXPERIMENTS.md) covers v2.1 through v2.13, including the second catalogue pass, pairwise reranking, scratch novelty placement, and within-class covariance whitening.

Earlier v0–v2.0: [notes/PROJECT.md](notes/PROJECT.md). Score protocols and the train holdout: [experiments/README.md](experiments/README.md).

Everything that writes a submission lives in `src/reid/` (numpy, scipy, scikit-learn, LightGBM, opencv for SIFT matching only).

## How to run

From the repository root (needs numpy, pandas, scipy, scikit-learn, matplotlib, lightgbm; opencv-python-headless for SIFT matching):

```bash
python3 scripts/20_make_submission.py v1         # writes the v1 CSV into submissions/
python3 scripts/20_make_submission.py v1.4       # writes the v1.4 CSV into submissions/
python3 scripts/20_make_submission.py v1.5       # writes the v1.5 CSV into submissions/
python3 scripts/20_make_submission.py v1.6       # writes the v1.6 CSV into submissions/
python3 scripts/20_make_submission.py v1.7       # writes the v1.7 CSV into submissions/
python3 scripts/20_make_submission.py v1.8       # writes the v1.8 CSV into submissions/
python3 scripts/20_make_submission.py v1.9       # writes the v1.9 CSV into submissions/
python3 scripts/20_make_submission.py v2.0       # writes the v2.0 CSV into submissions/
python3 -m reid.sift_allpairs                     # all-pairs SIFT inlier table -> cache/ (~1 h on 64 cores)
python3 scripts/34_validate_v2.py --version v2.1 --thin-report 3
python3 scripts/34_validate_v2.py --version v2.2 --thin-report 3
python3 scripts/34_validate_v2.py --version v2.5 --thin-report 3
python3 scripts/34_validate_v2.py --version v2.6 --thin-report 3
python3 scripts/34_validate_v2.py --version v2.7 --thin-report 3 --sift-dir /path/to/raw-sift
python3 scripts/34_validate_v2.py --version v2.8 --thin-report 3 --sift-dir /path/to/raw-sift
python3 scripts/34_validate_v2.py --version v2.9 --thin-report 3 --sift-dir /path/to/raw-sift   # +0.0012 locally
python3 scripts/20_make_submission.py v2.1       # sub-08-v2.1
python3 scripts/20_make_submission.py v2.2       # sub-09-v2.2 (fallback)
python3 scripts/20_make_submission.py v2.5       # sub-12-v2.5
python3 scripts/20_make_submission.py v2.6       # sub-13-v2.6
python3 scripts/20_make_submission.py v2.7  # sub-14-v2.7
python3 scripts/20_make_submission.py v2.8  # sub-16-v2.8
python3 scripts/20_make_submission.py v2.9  # sub-17-v2.9
python3 scripts/20_make_submission.py v2.13 # sub-19-v2.13 (final upload)
python3 scripts/20_make_submission.py check submissions/<file>.csv
```

The SIFT folders are not in git (too big). Put them in `reid_student_data_main/` after downloading the course data.

A second local check, carved from **train.csv**:

```bash
python3 scripts/41_make_local_holdout.py         # already committed under local_holdout/
python3 scripts/43_score_local_holdout.py --version v2.2
```

## Reuse fitted models

Every model version supported by the submission command saves a bundle at
`models/<version>/models.pkl` before writing the CSV. Later runs reuse a bundle
when the version, implementation, training data, and library versions match.
Older bundles lack some fitted gallery transforms and are rebuilt once.

```bash
python scripts/20_make_submission.py v2.8
python scripts/20_make_submission.py v2.8 --mode train
python scripts/20_make_submission.py v2.8 --mode infer --models-dir /path/to/models
```

The default mode fits when needed and then predicts. `--mode train` writes a
bundle only. `--mode infer` requires a compatible bundle and skips fitting.
Only load trusted model files. The v1 nearest-neighbour bundle stores its normalized
labelled gallery. The two leaderboard probes generate fixed guesses and have no model bundle.

For Kaggle, use the same notebook revision in training and inference. Save the
training run with the model folder under `/kaggle/working/models`, then attach
that notebook's output as an input to the inference copy. The notebook finds
compatible bundles automatically. Time a full run on the supplied public test inputs.
The inference run also needs the competition descriptors and any matching SIFT
cache. Model bundles do not contain the test-image match scores.

### Kaggle notebooks

- [Report notebook](notebooks/report_notebook.ipynb) covers the selected versions,
  analysis, and training/inference workflow.
- [Last submission notebook](notebooks/last_submission_notebook.ipynb) runs v2.13
  in inference-only mode and writes /kaggle/working/submission.csv. Attach the
  competition data, a compatible v2.13 model bundle, and the full SIFT inlier
  matrix for the same train and test rows. The notebook discovers those inputs
  automatically when there is one match for each.

## Results

| Version | What it is | Local / thinned MAP@5 | Kaggle public |
|---|---|---|---|
| v0 | probe: `new_individual` for every photo | — | 0.31113 |
| v1 | nearest-neighbour ranking + one threshold | 0.81–0.83 | 0.768 |
| v1.4 | v1 + learned position for `new_individual` | 0.82–0.84 | 0.78436 |
| v1.5 | v1.4 + lined-up spot counts | 0.83–0.85 | 0.78742 |
| v1.6 | v1.5 ranking replaced by PCA→LDA fused cosine | 0.844 / 0.866 | 0.80290 |
| v1.7 | v1.6 + MLP blend, SIFT bonus, test twins, boosted placement | 0.871 / 0.889 | 0.82790 |
| v1.8 | v1.7 + PLDA and filtered-spot placement inputs, 10 training splits | 0.874 / 0.891 | 0.83486 |
| v1.9 | v1.8 trained on the measured 40% / 24% new shares (probe 2) | 0.825 / 0.834 (test-like ruler) | 0.82998 (not adopted) |
| v2.0 | v1.8 + hubness inputs, filtered-spot re-rank, placement trained on mixed splits | 0.823 / 0.842 (test-like ruler) | 0.83815 |
| v2.1 | exhaustive SIFT + first pseudo-catalogue + MLP + cluster/side placement | 0.8478 thinned | ≈ 0.84 |
| v2.2 | v2.1 + LightGBM LambdaRank over the top 20 animals | **0.8676** thinned | unrecorded |
| v2.3 | v2.2 with 30 candidates (dropped) | 0.8683 thinned | 0.86 |
| v2.5 | v2.2 + second pseudo-catalogue pass | **0.8700** thinned | ≈ 0.862 expected |
| v2.6 | Pairwise known-animal reranking in pass two | **0.87200** thinned | |
| v2.7 | Pairwise reranking + scratch novelty placement | **0.87359** thinned | **0.86809** |
| v2.8 | 80/20 blend of v2.7 and pairwise-aware placement | **0.87383** thinned | **0.87052** |
| v2.9 | v2.8 + reverse-neighbour re-ranker inputs (CSLS, reverse rank, k-reciprocal, claim, same-flank) | **0.8759** thinned (v2.8 0.8747, same machine) | **0.87308** |
| v2.13 | Distinctive SIFT evidence and within-class covariance whitening | **0.8776** thinned | **0.87717** |

**Final upload (27 Nov): v2.13 / sub-19-v2.13 scored 0.87717 on Kaggle.** The previous v2.9 upload scored 0.87308. Only the last upload counts. The +0.019 from v2.1 to v2.2 is the re-ranker. The +0.002 from v2.2 to v2.5 is the second catalogue pass. Story: [notes/EXPERIMENTS.md](notes/EXPERIMENTS.md). v2.0 (0.83815 public) is the best earlier line.
