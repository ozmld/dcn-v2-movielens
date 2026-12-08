import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from dcn_project import prepare_data,load_model
r=Path(__file__).resolve().parent
torch.set_num_threads(1)
data=prepare_data(r/'data',split_seed=2026)
x=torch.from_numpy(data['X'][data['splits']['valid']]).to('cuda')
rows=[]
with torch.no_grad():
 for name in ['gate_constant','gate_input']:
  for seed in [42,43,44]:
   _,m=load_model(data,r/'runs'/f'{name}_seed{seed}','cuda');m.eval()
   x0=torch.stack([emb(x[:,i]) for i,emb in enumerate(m.embeddings)],dim=1).flatten(1)
   for layer in range(len(m.cross)):
    g=(2*torch.sigmoid(m.gates[layer](x0))).flatten() if name=='gate_input' else (2*torch.sigmoid(m.gate_constants[layer])).flatten()
    v=g.cpu().numpy()
    rows.append(dict(name=name,seed=seed,layer=layer,gate_mean=float(v.mean()),gate_std=float(v.std()),p05=float(np.quantile(v,.05)),p95=float(np.quantile(v,.95)),split='validation'))
   del m,x0
pd.DataFrame(rows).to_csv(r/'gate_diagnostics.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
