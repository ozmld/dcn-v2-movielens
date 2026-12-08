import json
from pathlib import Path
import numpy as np
import pandas as pd
r=Path(__file__).resolve().parent
base=Path('/workspace-SR004.nfs3/averbukh/runs/dcn_v2_full_H1fgUF3T/runs')
names=json.loads((r/'runs/frozen_names.json').read_text())
drop=next(n for n in names if n.startswith('crossdrop_'))
pairs=[('norm_cross','dcn_v2'),('norm_both','dcn_v2'),('norm_cross','norm_both'),('gate_input','gate_constant'),('gate_input','dcn_v2'),('gate_constant','dcn_v2'),(drop,'dcn_v2'),(drop,'element_0.1')]
def load(name,seed):return np.load((base if name in ['dcn_v2','element_0.1'] else r/'runs')/f'{name}_seed{seed}'/'test_predictions.npz')
def loss(a):
 eps=np.finfo(a['p'].dtype).eps
 p=np.clip(a['p'].astype(float),eps,1-eps);y=a['y']
 return -y*np.log(p)-(1-y)*np.log1p(-p)
rows=[]
for a,b in pairs:
 diffs=[]
 for seed in [42,43,44]:
  aa,bb=load(a,seed),load(b,seed)
  assert np.array_equal(aa['row_index'],bb['row_index'])
  diffs.append(loss(aa)-loss(bb))
 delta=np.mean(diffs,axis=0);users,inv=np.unique(aa['user_id'],return_inverse=True)
 sums=np.bincount(inv,weights=delta);counts=np.bincount(inv)
 rng=np.random.default_rng(20261207);draws=[]
 for _ in range(10000):
  idx=rng.integers(0,len(users),len(users));draws.append(sums[idx].sum()/counts[idx].sum())
 lo,hi=np.quantile(draws,[.025,.975]);tail=.05/(2*len(pairs));blo,bhi=np.quantile(draws,[tail,1-tail])
 rows.append(dict(model_a=a,model_b=b,mean_logloss_delta=delta.mean(),ci95_low=lo,ci95_high=hi,bonferroni_low=blo,bonferroni_high=bhi,comparisons=len(pairs),bootstrap_replicates=10000,unit='user cluster; training-seed-averaged losses; fixed split; exploratory after repeated test inspection'))
pd.DataFrame(rows).to_csv(r/'paired_bootstrap_logloss.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
