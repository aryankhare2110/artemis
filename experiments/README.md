# Experiment index

The chronological story from v2.1 to v2.5 is **[notes/EXPERIMENTS.md](../notes/EXPERIMENTS.md)**. Earlier v0–v1.8 history is **[notes/PROJECT.md](../notes/PROJECT.md)**.

## Start here

- [How scores are measured](PROTOCOLS.md): A/B ruler, thinned ruler, local train holdout, actual Kaggle.
- [Machine handoff](I001_multi_machine_handoff.md): paths and environments on nay / prajna.
- [Open work](BACKLOG.md).
- Raw numpy logs and holdout JSONs: [evidence/](evidence/).

## Versions (what actually moved the score)

| Version | What changed | Thinned MAP@5 | Verdict | File |
|---|---|---:|---|---|
| v2.1 | LDA + v1.4 placement + exhaustive SIFT + first pseudo-catalogue | 0.8478 | starting point | sub-08 |
| v2.2 | LightGBM LambdaRank over the top 20 animals; cross-fitted placement | **0.8676** | kept (fallback) | sub-09 |
| v2.3 | 30 candidates instead of 20 | 0.8683 | dropped (noise) | sub-10 |
| v2.4 | cluster-blend of P(new) | 0.8672 | dropped | — |
| v2.5 | second pseudo-catalogue pass from v2.2's confident answers | **0.8700** | kept (upload) | sub-12 |

The +0.019 from v2.1 → v2.2 is a new model (listwise re-ranker), not a threshold tweak. The +0.002 from v2.2 → v2.5 is a second catalogue pass.

Failed tries are kept on purpose (v2.3, bagging, P(new) prior, opposite-flank, v2.4). They are in [notes/EXPERIMENTS.md](../notes/EXPERIMENTS.md) §4, still runnable, and still have logs under `evidence/logs/`.

## Local train holdout

Same 1,493 `tr_` queries from train.csv, gallery-only fitting.

| ID | What | Overall MAP@5 |
|---|---|---:|
| [H001](H001_v21_frozen_holdout_nay.md) | v2.1 on nay | 0.86427 |
| [H002](H002_v22_frozen_holdout_nay.md) | v2.2 on nay | 0.88426 |
| [H003](H003_v23_frozen_holdout_nay.md) | v2.3 on nay | 0.88059 |
| [H004](H004_server_frozen_holdout_rerun.md) | all three, server rerun | 0.8650 / 0.8836 / 0.8807 |
