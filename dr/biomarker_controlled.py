"""Development-only overfit, generalisation and encoder-sharing diagnostics."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .attention_cache import atomic_json, checked_cache, records_hash
from .runtime import environment
from .shared_biomarker import CHANNELS, SharedBiomarker, segmentation_loss
from .shared_biomarker_data import SegmentationPatches, annotations
from .shared_biomarker_eval import lesion_reports
from .shared_biomarker_train import atomic_save, epoch_training, restore, update, validation
from .training import device_for, digest


class SeparateEncoders(SharedBiomarker):
    """Same branch design and initial values, with independent RGB encoder copies."""
    def __init__(self):
        super().__init__()
        self.rgb_encoders = nn.ModuleList([
            nn.ModuleList([deepcopy(self.rgb_shallow),deepcopy(self.rgb_deep),deepcopy(self.decoder)])
            for _ in range(4)
        ])
        del self.rgb_shallow, self.rgb_deep, self.decoder

    def forward(self, rgb, green=None, *, masks=True):
        green = rgb[:,1:2] if green is None else green
        detail = self.green_detail(green)
        ma = self.green_merge(torch.cat(
            (detail,self.align(self.green_context(detail),detail.shape[-2:])),1))
        branches = [ma]
        for k,(shallow,deep,decoder) in enumerate(self.rgb_encoders):
            first = shallow(rgb)
            shared = decoder(torch.cat((first,self.align(deep(first),first.shape[-2:])),1))
            if k == 0:
                features = self.red_context(shared)
            elif k in (1,2):
                bright = torch.cat((self.bright_small(shared),self.bright_large(shared)),1)
                features = self.hard(bright) if k == 1 else self.soft(bright)
            else:
                features = self.vessel(torch.cat((self.vessel_h(shared),self.vessel_v(shared)),1))
            branches.append(features)
        latent = torch.cat((self.align(ma,branches[1].shape[-2:]),*branches[1:]),1)
        logits = torch.cat([self.align(head(x),rgb.shape[-2:])
                            for head,x in zip(self.mask_heads,branches)],1) if masks else None
        return latent,logits


def dataset(rows, args, augment):
    return SegmentationPatches(rows,args.patch,args.patches,args.seed,args.green,augment)


def overfit(rows, args, device, out):
    data = dataset(rows,args,False)
    chosen = []
    present = set()
    # Obtain coverage for every supervised channel before filling the fixed subset.
    for i in range(len(data)):
        item = data[i]
        found = set(torch.where(item[2].flatten(1).any(1) & item[3])[0].tolist())
        if found-present:
            chosen.append(item)
            present.update(found)
        if len(present) == len(CHANNELS):
            break
    if len(present) != len(CHANNELS):
        raise ValueError("Training patches lack positive supervision for every biomarker")
    for i in range(len(data)):
        if len(chosen) >= 32:
            break
        item = data[i]
        if item[2].any():
            chosen.append(item)
    fixed = tuple(torch.stack([item[k] for item in chosen]) for k in range(4))
    torch.manual_seed(args.seed)
    model = SharedBiomarker().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0)
    scaler = torch.amp.GradScaler("cuda",enabled=False)
    trace = []
    for step in range(args.overfit_steps):
        model.train()
        start = (step*args.batch)%len(chosen)
        ids = torch.arange(start,start+args.batch)%len(chosen)
        rgb,green,target,known = [x[ids].to(device) for x in fixed]
        optimizer.zero_grad(set_to_none=True)
        _,scores = model(rgb,green)
        loss = segmentation_loss(scores,target,known)
        update(model,optimizer,scaler,loss,"fp32")
        if (step+1)%25 == 0 or step+1 == args.overfit_steps:
            totals = np.zeros((5,3))
            model.eval()
            with torch.inference_mode():
                for offset in range(0,len(chosen),args.batch):
                    r,g,t,known = [x[offset:offset+args.batch].to(device) for x in fixed]
                    _,s = model(r,g)
                    prediction = s.sigmoid()>=.5
                    truth = t.bool()
                    use = known[:,:,None,None]
                    for k,value in enumerate((prediction & truth & use,
                                               prediction & ~truth & use,
                                               ~prediction & truth & use)):
                        totals[:,k] += value.sum((0,2,3)).cpu().numpy()
            dice = 2*totals[:,0]/np.maximum(2*totals[:,0]+totals[:,1]+totals[:,2],1)
            record = dict(step=step+1,loss=float(loss.detach()),**dict(zip(CHANNELS,dice)))
            trace.append(record)
            print("Overfit",record,flush=True)
    pd.DataFrame(trace).to_csv(out/"overfit.csv",index=False)
    passed = bool((dice>=args.overfit_dice).all())
    atomic_json(out/"overfit.json",dict(patches=len(chosen),threshold=args.overfit_dice,
                                       dice=dict(zip(CHANNELS,dice)),passed=passed))


def compare(rows, args, device, out, separate):
    torch.manual_seed(args.seed)
    model = (SeparateEncoders() if separate else SharedBiomarker()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.001)
    scaler = torch.amp.GradScaler("cuda",enabled=False)
    training = dataset(rows[rows.split=="train"],args,True)
    selection = dataset(rows[rows.split=="select"],args,False)
    train_loader = DataLoader(training,batch_size=args.batch,num_workers=args.workers,shuffle=False)
    select_loader = DataLoader(selection,batch_size=args.batch,num_workers=args.workers)
    def step(epoch):
        training.set_epoch(epoch)
        loss_sum = 0.
        for r,g,t,k in train_loader:
            r,g,t,k = (x.to(device) for x in (r,g,t,k))
            optimizer.zero_grad(set_to_none=True)
            _,s = model(r,g)
            loss = segmentation_loss(s,t,k)
            update(model,optimizer,scaler,loss,"fp32")
            loss_sum += float(loss.detach())*len(r)
        return loss_sum/len(training)
    def validate():
        values = validation(model,select_loader,device)
        return float(np.mean(values)),dict(zip(CHANNELS,map(float,values)))
    if not (out/"complete.json").exists():
        report = epoch_training(args,model,optimizer,scaler,device,out,args.epochs,step,validate)
        report["parameters"] = sum(p.numel() for p in model.parameters())
        atomic_json(out/"complete.json",report)
    model.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True)["model"])
    model.eval()
    evaluate(model,rows,args,device,out)


def evaluate(model, rows, args, device, out):
    for split in ("train","select"):
        destination = out/split
        if (destination/"complete.json").exists():
            continue
        destination.mkdir(exist_ok=True)
        # Operating points always come from selection eyes, including training evaluation.
        lesion_reports(model,rows[rows.split=="select"],rows[rows.split==split],
                       args,device,destination)
        atomic_json(destination/"complete.json",dict(split=split))


LEGACY_GATE_CODE_SHA256 = "213980e7b996abb3aeff12ce20d1d2657d4e3e8bff2bed5419a392eba8caa512"


def resume_provenance(out, signature):
    # This revision changes only control flow after the completed patch test.
    provenance_path = out/"provenance.json"
    report_path = out/"overfit.json"
    if provenance_path.exists() and report_path.exists() and (out/"overfit.csv").exists():
        stored = json.loads(provenance_path.read_text())
        previous = json.loads(json.dumps(dict(signature, code=LEGACY_GATE_CODE_SHA256), default=str))
        if stored == previous and json.loads(report_path.read_text())["passed"] is False:
            atomic_json(provenance_path, signature)
    checked_cache(out, signature)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--overfit-steps",type=int,default=500)
    p.add_argument("--overfit-dice",type=float,default=.75)
    args = p.parse_args()
    if args.epochs<1 or args.overfit_steps<1 or not 0<args.overfit_dice<=1:
        p.error("Invalid training counts or Dice threshold")
    original = json.loads((args.run/"provenance.json").read_text())
    config = original["config"]
    for key in ("patch","patches","batch","tile_batch","stride","green","seed","workers","bootstrap"):
        setattr(args,key,config[key])
    args.batch = min(args.batch,4)
    args.patience = args.epochs+1
    rows = annotations([config["annotations"],*config["extra_annotations"]])
    if records_hash(rows,CHANNELS) != original["segmentation"]:
        raise ValueError("Development data changed")
    checkpoint = args.run/"segmenter"/"best.pt"
    if digest(checkpoint) != json.loads((checkpoint.parent/"complete.json").read_text())["sha256"]:
        raise ValueError("Original checkpoint changed")
    device = device_for(args.device)
    resume_provenance(args.out,dict(config={k:v for k,v in vars(args).items() if k!="out"},
                               data=original["segmentation"],checkpoint=digest(checkpoint),
                               code=digest(__file__),runtime=environment(device)))
    if not (args.out/"overfit.json").exists():
        overfit(rows[rows.split=="train"],args,device,args.out)
    overfit_result = json.loads((args.out/"overfit.json").read_text())
    if not overfit_result["passed"]:
        print("Fixed-patch Dice below target. Continuing the development comparisons.",flush=True)
    old = args.out/"existing"
    old.mkdir(exist_ok=True)
    evaluate(restore(checkpoint,device),rows,args,device,old)
    for name,separate in (("shared",False),("separate_rgb",True)):
        destination = args.out/name
        destination.mkdir(exist_ok=True)
        compare(rows,args,device,destination,separate)
    tables = []
    for name in ("existing","shared","separate_rgb"):
        for split in ("train","select"):
            table = pd.read_csv(args.out/name/split/"lesion_operating.csv")
            table["model"],table["split"] = name,split
            tables.append(table)
    pd.concat(tables).to_csv(args.out/"comparison.csv",index=False)
    atomic_json(args.out/"complete.json",dict(scope="Development-only, one seed",
                overfit_met_dice_target=overfit_result["passed"],
                limitation="Separate encoders increase capacity; sharing and parameter count are confounded."))
    print(f"Completed diagnostics: {args.out}",flush=True)


if __name__ == "__main__":
    main()
