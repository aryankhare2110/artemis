# I001 — Multi-machine checkout

Branch: `work/wildreid-v2-checkpoint-2026-11-25`.

| Machine | Working checkout | Interpreter |
|---|---|---|
| server | this repo | `envs/wildreid/bin/python` |
| nay | checkout on nay | `.venv/bin/python` in the checkout |
| prajna | checkout on prajna | `.venv/bin/python` in the checkout |

Core packages on nay/prajna: Python 3.11.15, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.17.1, lightgbm 4.7.0.

Production inlier table `(9954, 9954)`, SHA256 `7a2864f3c3d05c2e152127c695e891bd62ad113ef6d3a813249b31387ea56d3d`.

```bash
python3 scripts/34_validate_v2.py --help
python3 scripts/43_score_local_holdout.py --help
python3 scripts/20_make_submission.py check submissions/sub-09-v2.2-2026-11-25.csv
```

Example thinned validation:

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python3 -u scripts/34_validate_v2.py --version v2.5 --thin-report 3 \
  --inliers cache/sift_inliers_r0.8_t8.npy
```
