"""Post-run paired user-cluster bootstrap for LogLoss; no model/selection changes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
runs=root/'runs'
names=json.loads((runs/'frozen_names.json').read_text())
pairs=[('dcn_v1','mlp'),('dcn_v2','mlp'),('dcn_v2','dcn_v1'),('rank_48_16','rank_32_32'),('rank_16_48','rank_32_32')]
field=next(n for n in names if n.startswith('field_'))
element=next(n for n in names if n.startswith('element_'))
pairs += [(element,'dcn_v2'),(field,'dcn_v2'),(field,element)]
def loss(pred):
 p=pred['p'].astype(float); y=pred['y'].astype(float)
 p=np.clip(p,1e-12,1-1e-12)
 return -(y*np.log(p)+(1-y)*np.log1p(-p))
rows=[]
for a,b in pairs:
 differences=[]
 for seed in [42,43,44]:
  aa=np.load(runs/f'{a}_seed{seed}'/'test_predictions.npz')
  bb=np.load(runs/f'{b}_seed{seed}'/'test_predictions.npz')
  assert np.array_equal(aa['row_index'],bb['row_index'])
  assert np.array_equal(aa['y'],bb['y'])
  differences.append(loss(aa)-loss(bb))
 delta=np.mean(differences,axis=0)
 users,inverse=np.unique(aa['user_id'],return_inverse=True)
 sums=np.bincount(inverse,weights=delta)
 sizes=np.bincount(inverse)
 rng=np.random.default_rng(20261207)
 bootstrap=[]
 for _ in range(2000):
  index=rng.integers(0,len(users),len(users))
  bootstrap.append(sums[index].sum()/sizes[index].sum())
 lower,upper=np.quantile(bootstrap,[.025,.975])
 rows.append(dict(model_a=a,model_b=b,mean_logloss_delta=float(delta.mean()),ci95_low=float(lower),ci95_high=float(upper),seeds=3,bootstrap_replicates=2000,unit='user cluster; training-seed averaged loss; fixed split; not across-dataset CI'))
pd.DataFrame(rows).to_csv(root/'paired_bootstrap_logloss.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
