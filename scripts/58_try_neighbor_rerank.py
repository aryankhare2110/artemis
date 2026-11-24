"""Try a same-species query-neighbour vote on the saved v1.8 ranking.

The v1.8 new_individual positions are retained. The reranker uses only the
provided descriptors and same-species nearest test queries, with no test labels.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reid.data import SiftStore, load_global_features, load_tables  # noqa: E402
from reid.models import neighbor_rerank, v1_5, v1_7  # noqa: E402

train, test = load_tables()
ids = train.identity.to_numpy()
species = train.species.to_numpy()
image_ids = train.id.to_numpy()
X = v1_7.prepare_descriptors(load_global_features(train.id))
Xt = v1_7.prepare_descriptors(load_global_features(test.id))
ranker = v1_7.Ranker().fit(X, ids, species)
names, scores, inliers = ranker.rank(
    Xt, test.species.to_numpy(), test.id.to_numpy(),
    v1_5._cache_for(SiftStore("test")), image_ids, v1_5._cache_for(SiftStore("train")))
names, scores, inliers = neighbor_rerank.rerank(Xt, test.species.to_numpy(), names, scores, inliers)

base_path = ROOT / "submissions/sub-07-v1.8-2026-11-24.csv"
base = pd.read_csv(base_path, dtype=str, keep_default_na=False)
predictions = []
for i, prediction in enumerate(base.predictions):
    original = prediction.split()
    new_position = original.index("new_individual")
    known = [label for label in original if label != "new_individual"]
    ordered = [label for label in names[i, :4] if isinstance(label, str)]
    ordered.extend(label for label in known if label not in ordered)
    output = []
    known_index = 0
    for position in range(5):
        if position == new_position:
            output.append("new_individual")
        else:
            output.append(ordered[known_index])
            known_index += 1
    predictions.append(" ".join(output))

base["predictions"] = predictions
output_path = ROOT / "experiments/neighbor-rerank-2026-11-24.csv"
base.to_csv(output_path, index=False)
print(output_path)
