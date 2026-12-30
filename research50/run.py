"""Sequential seed-42 pilot with explicit stage completion and resource guards."""
import fcntl,json,os,shutil,subprocess,sys,time,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/eyepacs_50pct_full'
DATA=ROOT/'data/EyePACS_50pct'
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 lock=(OUT/'pipeline.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 status=OUT/'execution_status.json'
 def record(state,**kw):status.write_text(json.dumps(dict(state=state,time=time.time(),**kw),indent=2))
 try:
  import torch
  if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable; GPU validation required before launch')
  if json.loads((DATA/'dataset_statistics.json').read_text())['status']!='extracted_and_decoded':raise RuntimeError('Dataset extraction is not validated')
  # Exercise all three network heads with a real GPU backward pass before training.
  from dr.networks import build
  from dr.training import loss_for
  for task,arch in [('quality','r50'),('damage','r18'),('grade','r50')]:
   net=build(task,arch,384).cuda().train()
   batch={'quality':torch.tensor([0,1]),'grade':torch.tensor([0,4]),'present':torch.ones(2,8),'severity':torch.ones(2,8)*.5}
   with torch.autocast('cuda',dtype=torch.float16):
    loss=loss_for(task,net(torch.randn(2,3,384,384,device='cuda')),batch,torch.device('cuda'),torch.ones(5,device='cuda'))
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite GPU smoke loss')
   loss.backward();del net;torch.cuda.empty_cache()
  manifest=str(DATA/'dataset_manifest.csv'); common=['--manifest',manifest,'--size','384','--batch','4','--workers','4','--device','cuda','--seed','42']
  stages=[]
  for task in ['quality','damage','grade']:
   path=OUT/(task+'.pt')
   # Grade on every labelled photograph, as this run was designed. The default keeps good-quality ones only.
   eligible=['--grade-eligibility','all-labeled'] if task=='grade' else []
   stages.append((f'train_{task}',['train',*common,'--task',task,'--arch','r50','--epochs','50','--accumulate','4',*eligible,'--out',str(path)],path))
  for split in ['fit','policy','test']:
   stages.append((f'features_{split}',['features',*common,'--split',split,'--mode','suite' if split=='test' else 'balanced-real','--graders',str(OUT/'grade.pt'),'--quality',str(OUT/'quality.pt'),'--damage',str(OUT/'damage.pt'),'--out',str(OUT/(split+'.csv'))],OUT/(split+'.csv')))
  stages.append(('fit_checker',['fit','--fit',str(OUT/'fit.csv'),'--policy',str(OUT/'policy.csv'),'--seed','42','--out',str(OUT/'checker.joblib')],OUT/'checker.joblib'))
  stages.append(('evaluate',['evaluate','--features',str(OUT/'test.csv'),'--checker',str(OUT/'checker.joblib'),'--bootstrap','2000','--out',str(OUT/'reports')],OUT/'reports/decisions.csv'))
  for name,args,artifact in stages:
   cmd=[sys.executable,'-m','dr',*args]; marker=OUT/(name+'.done.json')
   if marker.exists():
    saved=json.loads(marker.read_text())
    if saved['command']!=cmd or not artifact.exists():raise RuntimeError(f'Invalid completion marker: {name}')
    continue
   if name.startswith('train_') and artifact.exists():raise RuntimeError(f'Checkpoint without stage marker needs inspection: {artifact}')
   if shutil.disk_usage(OUT).free<20*1024**3:raise RuntimeError('20 GiB reserve unavailable')
   record('running',stage=name,command=cmd)
   with (OUT/'pipeline.log').open('a',buffering=1) as log:
    log.write(json.dumps(cmd)+'\n');print(name,flush=True)
    # Training saves each finished epoch here, so an interrupted stage continues where it stopped.
    env=dict(os.environ)
    env.pop('DR_STAGE_EPOCH_FILE',None)
    if name.startswith('train_'):env['DR_STAGE_EPOCH_FILE']=str(OUT/(name+'.epoch.pt'))
    child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
     while child.poll() is None:
      if shutil.disk_usage(OUT).free<20*1024**3:raise RuntimeError('Disk reserve reached')
      time.sleep(10)
    except BaseException:
     os.killpg(child.pid,signal.SIGTERM);child.wait();raise
    if child.returncode:raise RuntimeError(f'{name} failed with exit code {child.returncode}')
   if not artifact.exists():raise RuntimeError(f'Missing output after {name}')
   marker.write_text(json.dumps({'command':cmd,'completed':time.time()},indent=2))
  record('core_pipeline_complete',note='Extended paper metrics and architecture comparisons remain pending')
 except BaseException as exc:
  record('failed',error=str(exc));raise
if __name__=='__main__':
 sys.path.insert(0,str(ROOT));main()
