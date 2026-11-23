"""Leakage-free ranking check for v1.9 on one seed of both D-021 folds.

Uses the test-like 0.72 duplicate-group ruler. Query identities are absent from
the ranker's gallery; query labels are used only to score the returned rankings.
The metric is known-animal MAP@5 over identity candidates (without placement).
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from reid.data import NEW,SiftStore,load_global_features,load_tables,unit_length
from reid.metrics import map_at_5
from reid.models import v1_5,v1_7,v1_9
from reid.validation import make_split,near_duplicate_groups

t0=time.time(); train,test=load_tables(); mix=test.species.value_counts(normalize=True).to_dict()
Z=load_global_features(train.id); X=v1_7.prepare_descriptors(Z)
ids=train.identity.to_numpy(); species=train.species.to_numpy(); image_ids=train.id.to_numpy()
groups=near_duplicate_groups(ids,unit_length(Z),tau=0.72); cache=v1_5._cache_for(SiftStore('train'))
rng=np.random.default_rng(2026); hs={'A':[],'B':[]}
for sp in mix:
 a=np.unique(ids[species==sp]); rng.shuffle(a); m=len(a)//2; hs['A'].extend(a[:m]); hs['B'].extend(a[m:])
halves={k:np.flatnonzero(np.isin(ids,v)) for k,v in hs.items()}
for tune,report in (('A','B'),('B','A')):
 pool=halves[report]; external=halves[tune]
 split=make_split(train.iloc[pool].reset_index(drop=True),groups[pool],100,
                  new_share={'hyena':.31,'leopard':.31})
 q=pool[split.query]; g=np.r_[external,pool[split.gallery]]
 ranker=v1_7.Ranker().fit(X[g],ids[g],species[g])
 names,scores,inliers=ranker.rank(X[q],species[q],train.id.to_numpy()[q],cache,
                                  train.id.to_numpy()[g],cache)
 rn,_,_=v1_9.rerank(X[q],species[q],names,scores,inliers)
 known=split.truth!=NEW
 truth=split.truth[known]
 before=map_at_5(names[known].tolist(),truth).mean()
 after=map_at_5(rn[known].tolist(),truth).mean()
 print(f'{tune}->{report} 0.72 seed100 known identity MAP@5: {before:.5f} -> {after:.5f} '
       f'(delta {after-before:+.5f}; queries={known.sum()}; {time.time()-t0:.0f}s)',flush=True)
