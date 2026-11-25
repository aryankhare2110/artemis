# Protocols and score meanings

Every experiment must name its protocol. A version number alone does not define a comparable score.

## Which score is which?

| Family | Queries and gallery | Training/report separation | Main entry point |
|---|---|---|---|
| Original A/B ruler | Near-duplicate groups at tau 0.72; 31% new per species; fixed animal halves | Tune on one half's seeds, report on the other half's seeds 100–104; swap directions | `scripts/34_validate_v2.py` |
| Thinned A/B ruler | Same, at most 3 report queries per near-duplicate group | Same halves; `--thin-report 3` | `scripts/34_validate_v2.py --thin-report 3` |
| Local train holdout | Exactly 1,493 `tr_` queries and 4,529 gallery photos in `local_holdout/` | Fit only on gallery labels (10 inner splits); query labels used after prediction | `scripts/43_score_local_holdout.py` |
| Actual Kaggle | 2,791 unlabeled `te_` photos against all 7,163 training photos | Submission models tune on training splits, then predict real test | `scripts/20_make_submission.py` (Kaggle scores the CSV) |

A/B halves are fixed with RNG seed 2026, split within species. Production validation uses 10 tuning seeds. In printed A/B results, `±` is the sample standard deviation across report seeds.

Do not mix the old tau-0.85 ruler (v0–v1.8 in PROJECT.md) with tau 0.72 without naming the change.

## Local holdout provenance

`local_holdout/` was generated from **train.csv** by `scripts/41_make_local_holdout.py`. Manifest: seed 100, tau 0.72, target new share 0.31, subsampled to the real test's species mix. 842 leopard / 651 hyena queries, of which 463 are new and 1,030 known. Gallery and queries do not overlap. All ids are `tr_`.

| File | SHA256 |
|---|---|
| `holdout_queries.csv` | `c8bcf0d6aaf96f2bd652cd94212905ac8da47f8c4555256aca5c3f95acf96e60` |
| `holdout_gallery.csv` | `0c3fc3bbbba7f4dc735c98047085336816398a6cf4242b98da933c483e70f7e0` |
| `holdout_answers.csv` | `8a94f2c3e0cba44ec93b5b1185485fa7ceb0bc7005d6354b9b7632e8d8833339` |

Supervised fitting uses gallery labels only. Holdout identities are consulted only after predictions. Never score this holdout with a model trained on all train labels and call it held out.

Script 43 currently accepts v2.1 / v2.2 / v2.3. There is no holdout measurement for v2.5.

## Inlier matrix

Production uses `cache/sift_inliers_r0.8_t8.npy`: shape `(9954, 9954)`, int16, training rows in train.csv order then test rows in test.csv order. SHA256:

```text
7a2864f3c3d05c2e152127c695e891bd62ad113ef6d3a813249b31387ea56d3d
```

Rebuild with the provided SIFT `.npz` files and `PYTHONPATH=src python3 -m reid.sift_allpairs`.

## Recorded Kaggle public scores

These are public scores we typed in after an upload.

| Version | Public | Note |
|---|---:|---|
| v2.1 | ≈ 0.84 | approximate |
| v2.2 | — | unrecorded |
| v2.3 | 0.86 | user-verified |
| v2.5 | — | unrecorded; expected ≈ 0.862 from thin − 0.008 |

The early public ≈ ruler + 0.012 rule over-rated v2.1. The later thin − 0.008 calibration is provisional.
