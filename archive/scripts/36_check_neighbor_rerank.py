"""Leakage-free single-seed full-MAP check for query-neighbour reranking.

Uses v1.7 placement features to isolate the identity reranker; both
placement fits and identity ranking are trained without report-half labels.
This is a quick diagnostic, not the full 5-seed v1.8 evaluation.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from reid.data import SiftStore,load_global_features,load_tables,unit_length
from reid.metrics import map_at_5
from reid.models import neighbor_rerank,v1_4_new_rank,v1_5,v1_7
from reid.validation import make_split,near_duplicate_groups

t0=time.time(); train,test=load_tables(); mix=test.species.value_counts(normalize=True).to_dict()
Z=load_global_features(train.id); X=v1_7.prepare_descriptors(Z)
ids=train.identity.to_numpy(); species=train.species.to_numpy(); viewpoints=train.viewpoint.fillna('(missing)').to_numpy(); image_ids=train.id.to_numpy()
groups={tau:near_duplicate_groups(ids,unit_length(Z),tau=tau) for tau in (.85,.72)}
cache=v1_5._cache_for(SiftStore('train'))
rng=np.random.default_rng(2026); h={'A':[],'B':[]}
for sp in mix:
 a=np.unique(ids[species==sp]); rng.shuffle(a); m=len(a)//2; h['A'].extend(a[:m]); h['B'].extend(a[m:])
halves={k:np.flatnonzero(np.isin(ids,v)) for k,v in h.items()}

def weighted(points, qsp):
 return sum(mix[sp]*points[qsp==sp].mean() for sp in mix)

for tune,report in (('A','B'),('B','A')):
 feats=[]; labs=[]
 pool=halves[tune]; ext=halves[report]
 trsplit=make_split(train.iloc[pool].reset_index(drop=True),groups[.85][pool],0,new_share={'hyena':.31,'leopard':.31})
 tq=pool[trsplit.query]; tg=np.r_[ext,pool[trsplit.gallery]]
 tranker=v1_7.Ranker().fit(X[tg],ids[tg],species[tg])
 tn,ts,ti=tranker.rank(X[tq],species[tq],image_ids[tq],cache,image_ids[tg],cache)
 tf=v1_7.placement_features(tn,ts,ti,ids[tg],species[tq],viewpoints[tq],X[tq])
 model=v1_7.fit_placement(tf,v1_4_new_rank.training_labels(tn,trsplit.truth))

 pool=halves[report]; ext=halves[tune]
 rsplit=make_split(train.iloc[pool].reset_index(drop=True),groups[.72][pool],100,new_share={'hyena':.31,'leopard':.31})
 q=pool[rsplit.query]; g=np.r_[ext,pool[rsplit.gallery]]
 ranker=v1_7.Ranker().fit(X[g],ids[g],species[g])
 names,scores,inliers=ranker.rank(X[q],species[q],image_ids[q],cache,image_ids[g],cache)
 f=v1_7.placement_features(names,scores,inliers,ids[g],species[q],viewpoints[q],X[q])
 prob=v1_7.placement_probabilities(model,f)
 base=v1_4_new_rank.make_predictions(names,prob)
 rn,_,_=neighbor_rerank.rerank(X[q],species[q],names,scores,inliers)
 cand=v1_4_new_rank.make_predictions(rn,prob)
 bp=map_at_5(base,rsplit.truth); cp=map_at_5(cand,rsplit.truth)
 print(f'{tune}->{report} 0.72 seed100 full MAP@5: {weighted(bp,species[q]):.5f} -> '
       f'{weighted(cp,species[q]):.5f} (delta {weighted(cp-bp,species[q]):+.5f}; '
       f'queries={len(q)}; elapsed={time.time()-t0:.0f}s)',flush=True)
