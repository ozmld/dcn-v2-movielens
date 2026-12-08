import os,json,time,traceback
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
for k,v in {'CUDA_VISIBLE_DEVICES':'0','IPYTHONDIR':str(root/'.ipython'),'MPLCONFIGDIR':str(root/'.matplotlib'),'XDG_CACHE_HOME':str(root/'.cache'),'JUPYTER_PATH':str(root/'jupyter'),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MPLBACKEND':'Agg'}.items():os.environ[k]=v
path=root/'jupyter/kernels/dcn-full';path.mkdir(parents=True,exist_ok=True)
(path/'kernel.json').write_text(json.dumps({'argv':['/workspace-SR004.nfs3/averbukh/runs/dcn_v2_pilot_OMNJmI6b/env/bin/python','-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'DCN full','language':'python'}))
import nbformat
from nbclient import NotebookClient
book=nbformat.read('input.ipynb',as_version=4)
def save(**kwargs):
 nbformat.write(book,'executed.partial.ipynb')
 print('CELL_COMPLETE',kwargs.get('cell_index'),time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
 for o in kwargs.get('cell',{}).get('outputs',[]):
  if o.get('output_type')=='stream':print(o.get('text',''),flush=True)
client=NotebookClient(book,kernel_name='dcn-full',timeout=14400,allow_errors=False,on_cell_executed=save)
try:
 client.execute()
except BaseException:
 Path('FAILED').write_text(traceback.format_exc());raise
else:Path('SUCCESS').touch()
finally:nbformat.write(book,'executed.ipynb')
