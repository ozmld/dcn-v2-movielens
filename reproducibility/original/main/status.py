import json,csv,os
from pathlib import Path
r=Path('/workspace-SR004.nfs3/averbukh/runs/dcn_v2_full_H1fgUF3T')
done=[];active=[]
for p in (r/'runs').glob('*'):
 if not p.is_dir():continue
 if (p/'summary.json').exists():
  s=json.loads((p/'summary.json').read_text());done.append(s)
 elif (p/'history.csv').exists():
  h=list(csv.DictReader((p/'history.csv').open()));active.append({'run':p.name,'epoch':h[-1] if h else None})
 else:active.append({'run':p.name,'epoch':'starting'})
print(json.dumps({'success':(r/'SUCCESS').exists(),'failed':(r/'FAILED').exists(),'completed':len(done),'total':29,'active':active,'latest_completed':sorted(done,key=lambda s:(r/'runs'/Path(s['run']).name/'summary.json').stat().st_mtime)[-2:]},ensure_ascii=False))
if (r/'FAILED').exists():print((r/'FAILED').read_text()[-5000:])
