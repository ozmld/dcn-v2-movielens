import json
from pathlib import Path
import numpy as np
import pandas as pd
r=Path(__file__).resolve().parent
base=Path('/workspace-SR004.nfs3/averbukh/runs/dcn_v2_full_H1fgUF3T/runs')
names=json.loads((r/'runs/frozen_names.json').read_text())
u=next(n for n in names if n.startswith('uniform_'))
f=next(n for n in names if n.startswith('inverse_sqrt_'))
def loss(a):
 p=np.clip(a['p'].astype(float),1e-12,1-1e-12);y=a['y']
 return -y*np.log(p)-(1-y)*np.log1p(-p)
rows=[]
for a,b in [(f,u),(f,'dcn_v2'),(u,'dcn_v2')]:
 diffs=[]
 for seed in [42,43,44]:
  aa=np.load((base if a=='dcn_v2' else r/'runs')/f'{a}_seed{seed}'/'test_predictions.npz')
  bb=np.load((base if b=='dcn_v2' else r/'runs')/f'{b}_seed{seed}'/'test_predictions.npz')
  assert np.array_equal(aa['row_index'],bb['row_index'])
  diffs.append(loss(aa)-loss(bb))
 delta=np.mean(diffs,axis=0)
 users,inv=np.unique(aa['user_id'],return_inverse=True)
 sums=np.bincount(inv,weights=delta);counts=np.bincount(inv)
 rng=np.random.default_rng(20261207);draws=[]
 for _ in range(2000):
  idx=rng.integers(0,len(users),len(users));draws.append(sums[idx].sum()/counts[idx].sum())
 lo,hi=np.quantile(draws,[.025,.975])
 rows.append(dict(model_a=a,model_b=b,mean_logloss_delta=delta.mean(),ci95_low=lo,ci95_high=hi,unit='user cluster; training-seed-averaged losses; fixed split; exploratory'))
pd.DataFrame(rows).to_csv(r/'paired_bootstrap_logloss.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
