# H001 — v2.1 on the local train holdout (nay)

MAP@5 **0.86427**, known **0.83618**, new **0.92675**.

This is a single fixed split of **training** photos (`tr_`). 1,493 queries (1,030 known, 463 new), 4,529 gallery photos. Every supervised component fits on gallery labels only; query labels are used after prediction.

```bash
python3 scripts/43_score_local_holdout.py --version v2.1 --output-dir cache/reproduce-H001
python3 scripts/42_score_local_holdout.py cache/reproduce-H001/v2.1_predictions.csv
```

JSON: [evidence/holdout/nay_v2.1.json](evidence/holdout/nay_v2.1.json). Table: [frozen_holdout_results.csv](frozen_holdout_results.csv).
