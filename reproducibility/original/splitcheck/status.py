import json,csv
from pathlib import Path
r=Path('/workspace-SR004.nfs3/averbukh/runs/dcn_v2_splitcheck_UZJLiq6Z')
done=[];active=[]
for p in (r/'runs').glob('split*/*'):
 if not p.is_dir():continue
 if (p/'summary.json').exists():
  s=json.loads((p/'summary.json').read_text());s['split_seed']=int(p.parent.name[5:]);s['_mtime']=(p/'summary.json').stat().st_mtime;done.append(s)
 elif (p/'history.csv').exists():
  h=list(csv.DictReader((p/'history.csv').open()));active.append({'run':str(p.relative_to(r/'runs')),'epoch':h[-1] if h else None})
 else:active.append({'run':str(p.relative_to(r/'runs')),'epoch':'starting'})
last=sorted(done,key=lambda x:x['_mtime'])[-2:]
for s in last:s.pop('_mtime',None)
print(json.dumps({'success':(r/'SUCCESS').exists(),'failed':(r/'FAILED').exists(),'completed':len(done),'total':12,'active':active,'latest_completed':last}))
if (r/'FAILED').exists():print((r/'FAILED').read_text()[-5000:])
