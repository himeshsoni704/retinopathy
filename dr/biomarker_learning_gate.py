"""Strict development-only fixed-patch training gate and controlled loss ablation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .attention_cache import atomic_json, checked_cache, records_hash
from .shared_biomarker import CHANNELS, SharedBiomarker, segmentation_loss
from .shared_biomarker_data import annotations, SegmentationPatches
from .shared_biomarker_train import atomic_save, epoch_training, validation, sanity, update
from .shared_biomarker_eval import native_outputs, lesion_reports
from .training import device_for, digest


def balanced_loss(logits, target, known):
    """Per-channel balanced BCE plus soft Dice; unknown channels contribute nothing."""
    logits=logits.float()
    use=known[...,None,None].float()
    pos=use*target; neg=use*(1-target); dims=(0,2,3)
    ce=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    fg=(pos*ce).sum(dims)/pos.sum(dims).clamp_min(1)
    bg=(neg*ce).sum(dims)/neg.sum(dims).clamp_min(1)
    prob=logits.sigmoid()
    dice=(2*(pos*prob).sum(dims)+1)/((use*(prob+target)).sum(dims)+1)
    return (.5*fg+.5*bg+1-dice)[known.any(0)].mean()


def fixed_subset(data):
    chosen=[]; found=set()
    for i in range(len(data)):
        sample=data[i]
        positive=set(torch.where(sample[2].flatten(1).any(1)&sample[3])[0].tolist())
        if positive-found:
            chosen.append(sample); found.update(positive)
        if len(found)==len(CHANNELS): break
    if len(found)!=len(CHANNELS): raise ValueError('Missing positive supervision for one or more channels')
    # Minimal subset: at most five patches, with positive coverage of all channels.
    return tuple(torch.stack([x[k] for x in chosen]) for k in range(4))


@torch.inference_mode()
def fixed_dice(model,fixed,device):
    model.eval(); counts=torch.zeros(5,3,device=device)
    for rgb,green,target,known in zip(*fixed):
        _,s=model(rgb[None].to(device),green[None].to(device))
        if not torch.isfinite(s).all(): raise FloatingPointError('Nonfinite fixed predictions')
        pred=s[0].sigmoid()>=.5; truth=target.to(device).bool(); use=known.to(device)[:,None,None]
        counts+=torch.stack([(pred&truth&use).sum((1,2)),(pred&~truth&use).sum((1,2)),
                             (~pred&truth&use).sum((1,2))],1)
    return (2*counts[:,0]/(2*counts[:,0]+counts[:,1]+counts[:,2]).clamp_min(1)).cpu().numpy()


def train_gate(data,args,device,out,loss_fn):
    fixed=fixed_subset(data)
    # Save fixed inputs for inspection, without resizing masks.
    for i,(r,g,t,k) in enumerate(zip(*fixed)):
        rgb=(r.permute(1,2,0).numpy()*255).astype('uint8')
        Image.fromarray(rgb).save(out/f'patch-{i}.png')
        for ch,name in enumerate(CHANNELS):
            if k[ch]: Image.fromarray(t[ch].numpy().astype('uint8')*255).save(out/f'patch-{i}-{name}.png')
    torch.manual_seed(args.seed)
    model=SharedBiomarker().to(device)
    sanity(model,data,device,args.seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0)
    path=out/'gate-latest.pt'; history=[]; start=0
    if path.exists():
        state=torch.load(path,map_location=device,weights_only=True)
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        start=state['step']; history=state['history']
    passed=False
    for step in range(start,args.steps):
        model.train(); opt.zero_grad(set_to_none=True)
        for i in range(len(fixed[0])):
            r,g,t,k=(x[i:i+1].to(device) for x in fixed)
            _,s=model(r,g); loss=loss_fn(s,t,k)/len(fixed[0])
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite fixed-patch loss')
            loss.backward()
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(g.abs().sum()>0 for g in grads):
            raise FloatingPointError('Invalid or zero gradients')
        torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
        if (step+1)%50==0 or step+1==args.steps:
            dice=fixed_dice(model,fixed,device); passed=bool((dice>=args.dice_gate).all())
            entry=dict(step=step+1,**dict(zip(CHANNELS,map(float,dice))))
            history.append(entry); print(out.name,entry,flush=True)
            atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step+1,history=history),path)
            pd.DataFrame(history).to_csv(out/'gate.csv',index=False)
            if passed: break
    if not history: raise ValueError('No fixed-patch observations')
    dice=fixed_dice(model,fixed,device); passed=bool((dice>=args.dice_gate).all())
    # One-tile inference must reproduce direct probabilities, including preprocessing.
    r=fixed[0][0]; image=Image.fromarray((r.permute(1,2,0).numpy()*255).round().astype('uint8'))
    _,maps=native_outputs(model,image,args,device,masks=True)
    from .shared_biomarker_data import green_plane,tensor
    rgb=np.asarray(image)
    with torch.inference_mode():
        _,direct=model(tensor(rgb)[None].to(device),tensor(green_plane(rgb,args.green))[None].to(device))
    field=rgb.max(2)>12
    error=float(np.abs(maps-direct[0].sigmoid().cpu().numpy()*field).max())
    if error>1e-5: raise ValueError(f'Tile/direct probability mismatch: {error}')
    atomic_json(out/'gate.json',dict(passed=passed,dice=dict(zip(CHANNELS,map(float,dice))),
        threshold=args.dice_gate,patches=len(fixed[0]),tile_direct_max_error=error))
    return passed


def train_arm(rows,args,device,out,loss_fn):
    torch.manual_seed(args.seed)
    model=SharedBiomarker().to(device)  # Fresh model: gate weights are never reused.
    train=SegmentationPatches(rows[rows.split=='train'],args.patch,args.patches,args.seed,args.green,True)
    select=SegmentationPatches(rows[rows.split=='select'],args.patch,args.patches,args.seed,args.green,False)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.001)
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    training=DataLoader(train,batch_size=args.batch,num_workers=args.workers)
    selection=DataLoader(select,batch_size=args.batch,num_workers=args.workers)
    def step(epoch):
        train.set_epoch(epoch); total=0.
        for r,g,t,k in training:
            r,g,t,k=(x.to(device) for x in (r,g,t,k)); opt.zero_grad(set_to_none=True)
            _,s=model(r,g); loss=loss_fn(s,t,k)
            update(model,opt,scaler,loss,'fp32'); total+=float(loss.detach())*len(r)
        return total/len(train)
    def val():
        scores=validation(model,selection,device)
        return float(np.mean(scores)),dict(zip(CHANNELS,map(float,scores)))
    if not (out/'training.json').exists():
        report=epoch_training(args,model,opt,scaler,device,out,args.epochs,step,val)
        atomic_json(out/'training.json',report)
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True)['model']); model.eval()
    if not (out/'lesion_operating.csv').exists():
        lesion_reports(model,rows[rows.split=='select'],rows[rows.split=='select'],args,device,out,
            cuts=np.unique(np.r_[np.linspace(.001,.999,200),1-np.logspace(-7,-3,30),np.inf]))
    atomic_json(out/'complete.json',dict(scope='development selection only',checkpoint=digest(out/'best.pt')))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path); p.add_argument('--out',required=True,type=Path)
    p.add_argument('--device',default='cuda'); p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--epochs',type=int,default=30); p.add_argument('--patience',type=int,default=8)
    p.add_argument('--dice-gate',type=float,default=.9)
    a=p.parse_args()
    if min(a.steps,a.epochs,a.patience)<1 or not 0<a.dice_gate<=1: p.error('Invalid training settings')
    original=json.loads((a.run/'provenance.json').read_text()); config=original['config']
    for key in ('patch','patches','batch','tile_batch','stride','green','seed','workers','bootstrap'):
        setattr(a,key,config[key])
    a.batch=min(a.batch,4)
    rows=annotations([config['annotations'],*config['extra_annotations']])
    if records_hash(rows,CHANNELS)!=original['segmentation']: raise ValueError('Development inputs changed')
    checked_cache(a.out,dict(config=vars(a),data=original['segmentation'],code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}))
    device=device_for(a.device)
    data=SegmentationPatches(rows[rows.split=='train'],a.patch,a.patches,a.seed,a.green,False)
    passed=[]
    for name,loss in [('focal_dice',segmentation_loss),('balanced_bce_dice',balanced_loss)]:
        dest=a.out/name; dest.mkdir(exist_ok=True)
        if (dest/'gate.json').exists(): ok=json.loads((dest/'gate.json').read_text())['passed']
        else: ok=train_gate(data,a,device,dest,loss)
        if not ok:
            print(f'FAILED {name}: fixed-patch gate; full training prohibited',flush=True)
        else:
            passed.append(name); train_arm(rows,a,device,dest,loss)
    atomic_json(a.out/'status.json',dict(passed_arms=passed,scope='development_only',
        independent_confirmation='pending; no external images evaluated'))
    if len(passed)!=2: raise RuntimeError('One or more arms failed sanity gate; inspect gate.csv and patch images')

if __name__=='__main__': main()
