# H004 — Server rerun of v2.1 / v2.2 / v2.3 on the local train holdout

Same 1,493 queries and 4,529 gallery photos as H001–H003. Gallery-only fitting. No new split.

| Version | Overall MAP@5 | Known | New | vs nay |
|---|---:|---:|---:|---:|
| v2.1 | 0.86499 | 0.83586 | 0.92981 | +0.00073 |
| v2.2 | **0.88362** | 0.86561 | 0.92369 | −0.00064 |
| v2.3 | 0.88072 | 0.86367 | 0.91865 | +0.00013 |

v2.2 leads this holdout, matching the thinned A/B ruler. Differences from nay are < 0.00073.

```bash
python3 scripts/43_score_local_holdout.py --version v2.1 v2.2 v2.3 --output-dir cache/reproduce-H004
```

JSONs: [server_v2.1](evidence/holdout/server_v2.1.json), [server_v2.2](evidence/holdout/server_v2.2.json), [server_v2.3](evidence/holdout/server_v2.3.json). v2.5 is not measured here.
