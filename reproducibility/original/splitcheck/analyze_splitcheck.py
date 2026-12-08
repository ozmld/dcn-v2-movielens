import json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
r=Path(__file__).resolve().parent
# Original row order after filtering is preserved by prepare_data's left merge.
with zipfile.ZipFile(r/'data/ml-1m.zip') as z:
 raw=pd.read_csv(z.open('ml-1m/ratings.dat'),sep='::',engine='python',names=['user_id','movie_id','rating','timestamp'])
raw=raw.loc[raw.rating.ne(3)].reset_index(drop=True);assert len(raw)==739012
rows=[];seed_rows=[]
for split in [2027,2028]:
 diffs=[]
 for seed in [42,43,44]:
  folder=r/'runs'/f'split{split}'
  base=np.load(folder/f'dcn_v2_seed{seed}'/'test_predictions.npz')
  drop=np.load(folder/f'element_0.1_seed{seed}'/'test_predictions.npz')
  assert np.array_equal(base['row_index'],drop['row_index']) and np.array_equal(base['y'],drop['y'])
  idx=base['row_index'];assert np.array_equal((raw.rating.to_numpy()[idx]>=4).astype(float),base['y'])
  def loss(a):
   eps=np.finfo(a['p'].dtype).eps;p=np.clip(a['p'].astype(float),eps,1-eps);y=a['y']
   return -y*np.log(p)-(1-y)*np.log1p(-p)
  b,d=loss(base),loss(drop);diffs.append(d-b)
  bm=json.loads((folder/f'dcn_v2_seed{seed}'/'test_metrics.json').read_text())['groups'][0]
  dm=json.loads((folder/f'element_0.1_seed{seed}'/'test_metrics.json').read_text())['groups'][0]
  seed_rows.append(dict(split_seed=split,training_seed=seed,base_logloss=bm['logloss'],dropout_logloss=dm['logloss'],logloss_delta=dm['logloss']-bm['logloss'],base_auc=bm['auc'],dropout_auc=dm['auc'],auc_delta=dm['auc']-bm['auc']))
 delta=np.mean(diffs,axis=0);users,inv=np.unique(raw.user_id.to_numpy()[idx],return_inverse=True)
 sums=np.bincount(inv,weights=delta);counts=np.bincount(inv);rng=np.random.default_rng(20261208);draws=[]
 for _ in range(10000):
  sample=rng.integers(0,len(users),len(users));draws.append(sums[sample].sum()/counts[sample].sum())
 lo,hi=np.quantile(draws,[.025,.975]);blo,bhi=np.quantile(draws,[.0125,.9875])
 rows.append(dict(split_seed=split,model_a='element_0.1',model_b='dcn_v2',mean_logloss_delta=float(delta.mean()),ci95_low=float(lo),ci95_high=float(hi),bonferroni_2_low=float(blo),bonferroni_2_high=float(bhi),users=len(users),test_n=len(idx),training_seeds=3,bootstrap_replicates=10000,scope='Conditional user-cluster bootstrap per split; training-seed-averaged losses; dataset already used, splits overlap; not independent confirmation'))
pd.DataFrame(rows).to_csv(r/'paired_bootstrap_logloss.csv',index=False)
pd.DataFrame(seed_rows).to_csv(r/'paired_per_seed.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(seed_rows).to_string(index=False))
