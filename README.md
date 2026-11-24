# no-larp-zone

Wildlife Re-Identification (Kaggle, ML course project). The repo name is temporary and will change later.

Everything we found, decided and measured is in **[notes/PROJECT.md](notes/PROJECT.md)**.

## How to run

From the repository root (needs numpy, pandas, scipy, scikit-learn, matplotlib; opencv-python-headless for SIFT matching):

```bash
python3 scripts/20_make_submission.py v1         # writes the v1 CSV into submissions/
python3 scripts/20_make_submission.py v1.4       # writes the v1.4 CSV into submissions/
python3 scripts/20_make_submission.py v1.5       # writes the v1.5 CSV into submissions/
python3 scripts/20_make_submission.py v1.6       # writes the v1.6 CSV into submissions/
python3 scripts/20_make_submission.py v1.7       # writes the v1.7 CSV into submissions/
python3 scripts/20_make_submission.py v1.8       # writes the v1.8 CSV into submissions/
python3 scripts/20_make_submission.py v1.9       # writes the v1.9 CSV into submissions/
python3 scripts/20_make_submission.py v2.0       # writes the v2.0 CSV into submissions/
python3 scripts/20_make_submission.py check submissions/<file>.csv   # checks a CSV before upload
```

The SIFT folders are not in git (too big). Put them in `reid_student_data_main/` after downloading the data.

## Results

| Version | What it is | Local MAP@5 | Kaggle public |
|---|---|---|---|
| v0 | probe: `new_individual` for every photo | — | 0.31113 |
| v1 | nearest-neighbour ranking + one threshold | 0.81–0.83 | 0.768 |
| v1.4 | v1 + learned position for `new_individual` | 0.82–0.84 | 0.78436 |
| v1.5 | v1.4 + lined-up spot counts | 0.83–0.85 | 0.78742 |
| v1.6 | v1.5 ranking replaced by PCA→LDA fused cosine | 0.844 / 0.866 | 0.80290 |
| v1.7 | v1.6 + MLP blend, SIFT bonus, test twins, boosted placement | 0.871 / 0.889 | 0.82790 |
| v1.8 | v1.7 + PLDA and filtered-spot placement inputs, 10 training splits | 0.874 / 0.891 | 0.83486 |
| v1.9 | v1.8 trained on the measured 40% / 24% new shares (probe 2) | 0.825 / 0.834 (test-like ruler) | 0.82998 (not adopted) |
| v2.0 | v1.8 + hubness inputs, filtered-spot re-rank, placement trained on mixed splits | 0.823 / 0.842 (test-like ruler) | **0.83815** (best) |

Local scores assume about 31% new animals and (from v1.4) the D-021 animal folds. Details: PROJECT.md §4.
