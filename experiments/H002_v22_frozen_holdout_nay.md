# H002 — v2.2 on the local train holdout (nay)

MAP@5 **0.88426**, known **0.86443**, new **0.92837**. **+0.020** over v2.1 on the same frozen split, mostly from known-animal queries.

Same protocol as [H001](H001_v21_frozen_holdout_nay.md): gallery-only fitting, query labels used only to score.

```bash
python3 scripts/43_score_local_holdout.py --version v2.2 --output-dir cache/reproduce-H002
python3 scripts/42_score_local_holdout.py cache/reproduce-H002/v2.2_predictions.csv
```

JSON: [evidence/holdout/nay_v2.2.json](evidence/holdout/nay_v2.2.json).
