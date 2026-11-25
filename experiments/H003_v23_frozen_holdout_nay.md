# H003 — v2.3 on the local train holdout (nay)

MAP@5 **0.88059**, known **0.86736**, new **0.91001**. Below v2.2 overall (−0.0037): a small known-animal gain is offset by worse new-animal placement.

Same protocol as [H001](H001_v21_frozen_holdout_nay.md).

```bash
python3 scripts/43_score_local_holdout.py --version v2.3 --output-dir cache/reproduce-H003
python3 scripts/42_score_local_holdout.py cache/reproduce-H003/v2.3_predictions.csv
```

JSON: [evidence/holdout/nay_v2.3.json](evidence/holdout/nay_v2.3.json).
