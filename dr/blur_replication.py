"""Independent ResNet34 U-Net training and paired haemorrhage placement study."""
import json
import os
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from PIL import Image

from .blur_audit import read, sha, check, KEY, pivot, verify_original
from .blur_validation import alternatives, matches, lock, write, find_manifest, load
from .blur_evidence import HASHES, canonical, spatial, weights, slopes, interval
from .local_blur import apply_disk, control_center
from .images import degrade
from .prepare_independent import IDRID, extract

W, P = 1536, 256
SELECT = {4,5,11,21,29,31,35,36,43,48,53}
CUTS = np.unique(np.r_[.01,.025,np.arange(1,20)/20,.975,.99,.995,.999,.9999,.99999,1.0,1.01])
BUDGETS = (.5,1.,2.,4.,8.)
SEEDS = (11,17,29)


def development(root, out):
    ann = root/"runs/deepdrid-full-s11-20261128-211012/specialists.csv"
    sources = {}
    if ann.exists():
        for row in read(ann).itertuples():
            match = re.search(r"idrid[_-](\d+)$", str(row.image), re.I)
            if not match or row.haemorrhage == "":
                continue
            k = int(match[1])
            if 1 <= k <= 54:
                im = ann.parent/row.path
                mask = ann.parent/row.haemorrhage
                if im.is_file() and (mask.is_file() or row.haemorrhage == "-"):
                    sources[k] = (im, mask if row.haemorrhage != "-" else "-")
    if len(sources) != 54:
        path = Path(os.environ.get("IDRID_ARCHIVE", root.parent/"retinopathy-data/downloads/IDRiD-Segmentation.zip"))
        from setup_deepdrid_pilot import fetch
        if not path.is_file() and not os.environ.get("IDRID_ARCHIVE"):
            path = out/"downloads/IDRiD-Segmentation.zip"
        path = fetch("https://zenodo.org/records/17219542/files/A.%20Segmentation.zip?download=1",
                     path, "bdf5cd10b8b14d62e1178dda245cff60")
        folder = out/"train_images"
        folder.mkdir(exist_ok=True)
        found = {}
        with zipfile.ZipFile(path) as z:
            for item in z.infolist():
                p = Path(item.filename)
                m = IDRID.fullmatch(p.name)
                if not m or "__MACOSX" in p.parts or not any("train" in s.lower() for s in p.parts[:-1]):
                    continue
                k = int(m[1].split("_")[1])
                kind = (m[2] or "photo").upper()
                if kind not in ("PHOTO","HE"):
                    continue
                check((k,kind) not in found,"Duplicate archive member")
                found[k,kind] = folder/p.name
                extract(z,item,folder/p.name)
        check(sum(t=="HE" for k,t in found)>=50, "Incomplete IDRiD haemorrhage mask release")
        check(sum(t=="PHOTO" for k,t in found)==54,"Incomplete development archive")
        sources = {k:(found[k,"PHOTO"],found[k,"HE"]) for k in range(1,55) if (k,"HE") in found}
        print("Excluded development IDs without HE masks:",sorted(set(range(1,55))-sources.keys()))
    return pd.DataFrame([dict(image=f"IDRID_{k:02}",patient=f"source-eye-IDRID_{k:02}",
        split="select" if k in SELECT else "train",path=str(im),haemorrhage=str(mask),ma="-")
        for k,(im,mask) in sorted(sources.items())])


def build(pretrained):
    import torch
    from torch import nn
    from torchvision.models import resnet34, ResNet34_Weights
    def block(a,b):
        return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(8,b),nn.ReLU(),
                             nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(8,b),nn.ReLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            r = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
            self.encoder = nn.ModuleList([nn.Sequential(r.conv1,r.bn1,r.relu),
                nn.Sequential(r.maxpool,r.layer1),r.layer2,r.layer3,r.layer4])
            self.decoder = nn.ModuleList([block(768,256),block(384,128),block(192,64),
                                          block(128,32),block(35,16)])
            self.head = nn.Conv2d(16,1,1)

        def forward(self,x):
            features = [x]
            for layer in self.encoder:
                features.append(layer(features[-1]))
            y = features.pop()
            for layer, skip in zip(self.decoder,reversed(features)):
                up = nn.functional.interpolate(y,skip.shape[-2:],mode="bilinear",align_corners=False)
                y = layer(torch.cat([up,skip],1))
            return self.head(y)
    return UNet()


def samples(train,seed,epoch):
    rng = np.random.default_rng([seed,epoch])
    order = rng.permutation(len(train)*24)
    for j in order:
        im, mask, points = train[j//24]
        if j%2 == 0 and len(points):
            y,x = np.clip(points[rng.integers(len(points))]-rng.integers(32,P-32,2),0,W-P)
            check(mask[y:y+P,x:x+P].any(),"Lost training positive")
        else:
            y,x = rng.integers(W-P+1,size=2)
        crop = np.s_[y:y+P,x:x+P]
        axis = int(rng.integers(4))
        flip = np.s_[::(-1 if axis&1 else 1),::(-1 if axis&2 else 1)]
        yield im[crop][flip],mask[crop][flip]


def tensor(x,device):
    import torch
    t = torch.from_numpy(np.stack(x)).to(device).permute(0,3,1,2).float()/255
    return (t-t.new_tensor([.485,.456,.406])[None,:,None,None])/t.new_tensor([.229,.224,.225])[None,:,None,None]


def predict(net,im,device):
    import torch
    # Overlapping 256 patches, uniform probability averaging.
    starts = sorted(set([*range(0,W-P+1,192), W-P]))
    pos = [(y,x) for y in starts for x in starts]
    prob = np.zeros((W,W),np.float32)
    den = np.zeros_like(prob)
    with torch.inference_mode():
        for j in range(0,len(pos),4):
            loc = pos[j:j+4]
            z = tensor([im[y:y+P,x:x+P] for y,x in loc],device)
            maps = net(z).sigmoid()[:,0].cpu().numpy()
            for (y,x),m in zip(loc,maps):
                prob[y:y+P,x:x+P] += m
                den[y:y+P,x:x+P] += 1
    check(den.min()>0 and np.isfinite(prob).all(),"Invalid heatmap")
    return prob/den


def curve(score, labels, name):
    rows = []
    for tau in CUTS:
        binary = np.asarray(score) >= float(tau)
        components, n_components = ndi.label(binary)
        sizes = np.bincount(components.ravel(), minlength=n_components+1)
        largest = int(sizes[1:].max()) if n_components else 0
        hits,_,m = matches(score,labels,tau)
        rows.append(dict(image=name,tau=float(tau),hits=len(hits),fp=m-len(hits),
                         annotated=int(labels.max()),foreground_fraction=float(binary.mean()),
                         largest_fraction=float(largest/binary.size),
                         images_component_over_half=int(largest/binary.size > .5)))
    return rows


def totals(rows):
    frame = pd.DataFrame(rows)
    table = frame.groupby("tau",as_index=False).agg(hits=("hits","sum"), fp=("fp","sum"),
                annotated=("annotated","sum"),images=("image","size"),
                max_foreground=("foreground_fraction","max"),
                max_component_fraction=("largest_fraction","max"),
                images_component_over_half=("images_component_over_half","sum"))
    table["sensitivity"] = table.hits/table.annotated
    table["fppi"] = table.fp/table.images
    return table


def choose(table):
    # Predeclared sparsity guard: reject dense masks and image-scale components.
    valid = table[(table.max_foreground <= .05) &
                  (table.max_component_fraction <= .10) &
                  (table.images_component_over_half == 0)]
    selected = []
    for budget in BUDGETS:
        candidates = valid[valid.fppi <= budget]
        if candidates.empty:
            print(f"Operating point unavailable: no non-degenerate development threshold "
                  f"meets FPPI budget {budget}; retaining the point as unavailable.",
                  flush=True)
            continue
        selected.append(candidates.sort_values(
            ["hits","fp","tau"],ascending=[False,True,False]).iloc[0].to_dict()
            | dict(budget=budget,budget_met=True))
    check(any(float(v["budget"]) == 1.0 for v in selected),
          "No valid 1-FPPI development operating point; this seed cannot enter the paired extension.")
    return selected


def save_state(path,payload):
    import torch
    tmp = path.with_suffix(".tmp")
    torch.save(payload,tmp)
    tmp.replace(path)


def train_model(train,select,folder,seed,device,pretrained):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    bestfile = folder/"specialist.pt"
    resume = folder/"resume.pt"
    frozen = folder/"locked.json"
    if frozen.exists():
        check(load(frozen)["sha256"]==sha(bestfile),"Frozen checkpoint changed")
        return
    net = build(pretrained and not resume.exists()).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=3e-4)
    history, best, epoch_best = [], -1., 0
    score_budgets = None
    if resume.exists():
        state = torch.load(resume,map_location="cpu",weights_only=True)
        history,best,epoch_best = state["history"], state["best"],state["epoch_best"]
        if history:
            score_budgets = tuple(float(v) for v in history[0]["operating_budgets"])
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        del state
    for epoch in range(len(history)+1,31):
        if epoch-1-epoch_best >= 7:
            break
        net.train()
        stream = samples(train,seed,epoch)
        losses = []
        for _ in range(len(train)*6):
            xs,ys = zip(*(next(stream) for b in range(4)))
            x = tensor(xs,device)
            y = torch.from_numpy(np.stack(ys)).to(device).float()[:,None]
            opt.zero_grad(set_to_none=True)
            z = net(x)
            p = z.sigmoid()
            focal = F.binary_cross_entropy_with_logits(z,y,reduction="none")*(p-y).square()
            dice = (2*(p*y).sum((1,2,3))+1)/((p+y).sum((1,2,3))+1)
            loss = focal.mean()+1-dice.mean()
            check(torch.isfinite(loss).item(),"Nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            check(norm.item()>0,"No gradients")
            opt.step()
            losses.append(loss.item())
        net.eval()
        rows = []
        for name,im,labels in select:
            rows.extend(curve(predict(net,im,device),labels,name))
        dev = totals(rows)
        points = choose(dev)
        by_budget = {float(v["budget"]):v for v in points}
        # Model selection uses a fixed set of budgets. The 0.5-FPPI point is
        # reported when available, but is not allowed to change the selection score.
        score_budgets = (1.0, 2.0, 4.0, 8.0)
        check(all(b in by_budget for b in score_budgets),
              "A required non-degenerate development operating point is unavailable.")
        one_fp = by_budget[1.0]
        score = float(np.mean([by_budget[b]["sensitivity"] for b in score_budgets]))
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),mean_froc=score,
                            one_fp=one_fp["sensitivity"],operating_budgets=list(score_budgets),
                            unavailable_budgets=[float(b) for b in BUDGETS if float(b) not in by_budget]))
        if score > best:
            best,epoch_best = score,epoch
        # Epoch-specific snapshots avoid changing the old winner if interrupted.
        if epoch_best == epoch:
            save_state(folder/f"best-{epoch}.pt",net.state_dict())
            write(folder/f"dev-{epoch}.json",points)
            dev.to_csv(folder/f"dev-{epoch}.csv",index=False)
        save_state(resume,dict(net=net.state_dict(),opt=opt.state_dict(),
                    history=history,best=best,epoch_best=epoch_best))
        for f in folder.glob("best-*.pt"):
            if f.stem != f"best-{epoch_best}":
                f.unlink()
        pd.DataFrame(history).to_csv(folder/"epochs.csv",index=False)
        print(seed,history[-1],flush=True)
    import shutil
    shutil.copyfile(folder/f"best-{epoch_best}.pt",bestfile)
    points = load(folder/f"dev-{epoch_best}.json")
    one_fp = next(v for v in points if float(v["budget"]) == 1.0)
    write(frozen,dict(epoch=epoch_best,sha256=sha(bestfile),points=points,
                     tau=one_fp["tau"],seed=seed,architecture="ResNet34-UNet"))
    print("Locked",seed,epoch_best,one_fp,flush=True)


def design(mask, field, away, radius=48):
    points = np.argwhere(mask)
    center,_,_ = spatial(points,radius)
    req = {}
    def add(kind,r,controls,levels):
        for s in levels:
            for i,pos in enumerate([center,*controls]):
                req.setdefault((s,r,pos),[]).append((kind,i))
    near = control_center(field,away,center,radius)
    if field[center]<=radius or near is None:
        return req
    add("fixed",radius,[near],range(1,6))
    extra,_,_ = alternatives(field,away,center,radius,near)
    add("multiple",radius,extra,(2,5))
    radii = [max(1,round(k*np.sqrt(len(points)/np.pi))) for k in (.5,1.,1.5)]
    maximum = max(radius,*radii)
    # Align a second fixed-radius comparison with all relative interventions.
    anchor = control_center(field,away,center,maximum)
    if field[center]>maximum and anchor is not None:
        for kind,r in zip(("matched_fixed","half","equal","one_half"),[radius,*radii]):
            add(kind,r,[anchor],(2,5))
    return req


def eye(net,photo,masks,tau,device,name):
    im = np.asarray(photo)
    labels,n = ndi.label(masks[1])
    clean = predict(net,im,device)
    counts = curve(clean,labels,name)
    ids,_,_ = matches(clean,labels,tau)
    field = ndi.distance_transform_edt(np.pad(im.max(2)>12,1))[1:-1,1:-1]
    away = ndi.distance_transform_edt(~masks.any(axis=0))
    blur = {}
    rows = []
    for k in sorted(ids):
        mask = labels==k
        tasks = design(mask,field,away)
        if not tasks:
            continue
        pts = np.argwhere(mask)
        for (level,r,pos),uses in tasks.items():
            if level not in blur:
                blur[level] = np.asarray(degrade(photo,"defocus",level,None))
            view = apply_disk(im,blur[level],pos,r)
            hit,_,m = matches(predict(net,np.asarray(view),device),labels,tau)
            for kind,i in uses:
                rows.append(dict(image=name,component=k,area=len(pts),alpha=spatial(pts,r)[2],
                    kind=kind,level=level,sigma=[1,2,3,4,6][level-1],radius=r,
                    control=i,y=pos[0],x=pos[1],kept=int(k in hit),fp=m-len(hit)))
    return dict(counts=counts,views=rows,annotated=int(n),clean_ids=sorted(ids))


def report_views(rows,old):
    df = pd.DataFrame(rows)
    results = []
    if df.empty:
        return [dict(kind="fixed",cohort="own",n=0,status="no eligible detections")]
    keys = ["image","component"]
    def add(kind,cohort,level,g,y):
        if not len(g):
            results.append(dict(kind=kind,cohort=cohort,level=level,n=0,status="empty"))
            return
        w = weights(g.index.get_level_values("image"))
        vals = (w @ y)/w.sum(axis=1)
        rec = dict(kind=kind,cohort=cohort,level=level,n=len(g),
                   eyes=g.index.get_level_values("image").nunique(),delta_pp=vals[0])
        if rec["eyes"]>=2:
            rec.update(interval(vals))
        if "target" in g:
            rec.update(target_pct=100*g.target.mean(),control_pct=100*g.nearby.mean(),
                       control_views=int(g.controls.sum()),mean_alpha=g.alpha.mean(),
                       fp_target=g.target_fp.mean(),fp_control=g.control_fp.mean())
        results.append(rec)
        if cohort=="own" and kind in ("fixed","matched_fixed","half","equal","one_half") and level in (2,5,"5-2"):
            x = np.column_stack([np.log2(g.area),g.alpha*10])
            for adjust in [False,True]:
                m = x if adjust else x[:,:1]
                slope = slopes(w,m-m.mean(0),y)[:,0]
                entry = dict(kind=kind,cohort="area_adjusted_for_alpha" if adjust else "area_unadjusted",
                             level=level,n=len(g),eyes=rec["eyes"])
                if rec["eyes"]>=3 and np.isfinite(slope[0]):
                    entry.update(interval(slope,30))
                else:
                    entry.update(status="insufficient variation")
                results.append(entry)

    for kind,f in df.groupby("kind"):
        levels = {}
        for lev,g in f.groupby("level"):
            a = g[g.control==0].set_index(keys)
            c = g[g.control>0].groupby(keys).agg(nearby=("kept","mean"),controls=("kept","size"),
                                                  control_fp=("fp","mean"))
            part = a.rename(columns={"kept":"target","fp":"target_fp"}).join(c)
            check(len(c)==len(a) and part.nearby.notna().all() and a.index.is_unique,"Incomplete pair")
            part["d"] = 100*(part.target-part.nearby)
            levels[lev] = part
            add(kind,"own",lev,part,part.d.to_numpy())
        lo,hi = levels[2],levels[5]
        check(hi.index.equals(lo.index),"Severity denominator changed")
        delta = hi.d-lo.d
        add(kind,"own","5-2",lo[["area","alpha"]],delta.to_numpy())
        if kind!="fixed":
            continue
        same = lo.index.intersection(old.index)
        for lev,j in [(2,0),(5,2),("5-2",None)]:
            matched = lo.loc[same,["area","alpha"]]
            x = old.loc[same].to_numpy(float)
            archived = 100*(x[:,0]-x[:,1]) if j==0 else 100*(x[:,2]-x[:,3])
            fresh = (delta if j is None else levels[lev].d).loc[same].to_numpy()
            if j is None:
                archived -= 100*(x[:,0]-x[:,1])
            add(kind,"shared_original",lev,matched,archived)
            add(kind,"shared_unet",lev,matched,fresh)
            add(kind,"shared_unet_minus_original",lev,matched,fresh-archived)
    return results


def evaluate(folder, test, old, device):
    import torch
    info = load(folder/"locked.json")
    path = folder/"specialist.pt"
    check(sha(path)==info["sha256"],"Checkpoint mismatch")
    net = build(False)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    net.to(device).eval()
    views, counts = [],[]
    for i,(_,row) in enumerate(test.iterrows(),1):
        f = folder/(row.image+".json")
        if not f.exists():
            photo,masks = canonical(row,Path("/"),W,{})
            print("Test",folder.name,i,"/27",row.image,flush=True)
            write(f,eye(net,photo,masks,info["tau"],device,row.image))
        data = load(f)
        views.extend(data["views"])
        counts.extend(data["counts"])
    table = totals(counts)
    check((table.annotated==536).all(),"Test component mismatch")
    table.to_csv(folder/"test_froc.csv",index=False)
    pd.DataFrame(views).to_csv(folder/"private_views.csv",index=False)
    pd.DataFrame(counts).to_csv(folder/"private_clean.csv",index=False)
    locked = []
    for dev in info["points"]:
        g = pd.DataFrame([v for v in counts if v["tau"]==dev["tau"]])
        w = weights(g.image)
        values = (w @ g.hits.to_numpy())/(w @ g.annotated.to_numpy())
        locked.append(dict(budget=dev["budget"],tau=dev["tau"],hits=g.hits.sum(),
                     annotated=g.annotated.sum(),fp=g.fp.sum(),fppi=g.fp.mean(),**interval(values)))
    report = pd.DataFrame(report_views(views,old))
    report.to_csv(folder/"placement.csv",index=False)
    pd.DataFrame(locked).to_csv(folder/"operating.csv",index=False)
    print(report[report.kind=="fixed"].to_string(index=False),flush=True)
    return report, pd.DataFrame(locked)


def main():
    import torch
    start = time.monotonic()
    root = Path(os.environ["REPO"]).resolve()
    out = Path(os.environ["RUN_DIR"]).resolve()
    source = root/"runs/deferral-retry-20261129-182905"
    for name,digest in HASHES.items():
        check(sha(source/name)==digest,"Wrong archive "+name)
    old = pivot(read(source/"paired_views.csv"))
    verify_original(old)
    from .blur_audit import summarize
    summarize(old)[1].to_csv(out/"historical_placement.csv",index=False)
    old = old.droplevel("patient")
    check(old.index.is_unique,"Ambiguous archived IDs")
    manifest = find_manifest(root/"runs",load(source/"protocol.json")["cohorts"]["fresh_lesions"],None)
    test = read(manifest)
    check(set(test.image)=={f"IDRID_{i}" for i in range(55,82)} and len(test)==27,"Unexpected test IDs")
    for col in ("path","ma","haemorrhage"):
        test[col] = test[col].map(lambda p:str(manifest.parent/p) if p!="-" else p)
    dev = development(root,out)
    check(torch.cuda.is_available(),"CUDA required for full study")
    device = "cuda"
    torch.set_num_threads(2)
    print("Checking inputs and GPU",torch.cuda.get_device_name(),flush=True)
    raw = {}
    for _,row in pd.concat([dev,test]).iterrows():
        for key in ("path","haemorrhage","ma"):
            if row[key]!="-":
                raw[row.image+"/"+key] = sha(row[key])
    check(len({v for k,v in raw.items() if k.endswith("/path")})==len(dev)+27,"Duplicate input photo")
    init = out/"initialization.json"
    if not init.exists():
        try:
            from torchvision.models import ResNet34_Weights
            ResNet34_Weights.DEFAULT.get_state_dict(progress=False,check_hash=True)
            write(init,dict(pretrained=True))
        except (OSError,RuntimeError) as err:
            raise RuntimeError("ImageNet weights unavailable. Restore torchvision ResNet34 weights in torch hub cache.") from err
    lock(out/"protocol.json",dict(files=raw,source=sha(__file__),seeds=list(SEEDS),canvas=W,
         patch=P,select=sorted(SELECT),epochs=30,patience=7,thresholds=CUTS.tolist(),
         archive=HASHES,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
         pretrained=True, bootstrap=10000, bootstrap_seed=11,intervention_radius=48,
         revision=os.environ.get("REVISION","local"),scope="Previously analysed IDRiD source eyes"))
    dev.to_csv(out/"development.csv",index=False)
    train,select = [],[]
    for _,row in dev.iterrows():
        photo,masks = canonical(row,Path("/"),W,{})
        mask = masks[1]
        labels,n = ndi.label(mask)
        if row.split=="select":
            select.append((row.image,np.asarray(photo),labels))
        else:
            # Pick a real pixel per connected component for uniform component sampling.
            sl = ndi.find_objects(labels)
            points = []
            for j,region in enumerate(sl,1):
                pts = np.argwhere(labels[region]==j)
                points.append(pts[len(pts)//2]+[region[0].start,region[1].start])
            train.append((np.asarray(photo),mask,np.array(points)))
    check(len(train)>=39 and len(select)>=7 and sum(len(v[2]) for v in train)>0
          and sum(int(v[2].max()) for v in select)>0,"Development mask audit failed")
    # Run a disposable batch before the first expensive phase.
    if not (out/"sanity.json").exists():
        probe = build(True).to(device)
        xx,yy = zip(*[sample for _,sample in zip(range(4),samples(train,11,0))])
        batch = tensor(xx,device)
        pred = probe(batch)
        check(pred.shape==(4,1,P,P) and torch.isfinite(pred).all().item(),"Invalid network output")
        pred.square().mean().backward()
        check(torch.isfinite(probe.head.weight.grad).all().item() and
              probe.head.weight.grad.abs().sum().item()>0,"Network gradient failed")
        write(out/"sanity.json",dict(shape=list(pred.shape),training_images=len(train),
              training_components=sum(len(v[2]) for v in train),
              selection_components=sum(int(v[2].max()) for v in select)))
        del probe, pred, batch
    print("Development prepared",len(train),len(select),flush=True)
    for seed in SEEDS:
        folder = out/f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        train_model(train,select,folder,seed,device,True)
    del train,select
    reports,operating = [],[]
    for seed in SEEDS:
        report,locked = evaluate(out/f"seed-{seed}",test,old,device)
        reports.append(report.assign(seed=seed))
        operating.append(locked.assign(seed=seed))
    reports = pd.concat(reports,ignore_index=True)
    reports.to_csv(out/"placement.csv",index=False)
    pd.concat(operating).to_csv(out/"operating.csv",index=False)
    if "delta_pp" in reports:
        summary = reports[reports.delta_pp.notna()].groupby(["kind","cohort","level"],sort=False).delta_pp.agg(
              ["count","mean","std"]).reset_index()
        summary.to_csv(out/"seed_summary.csv",index=False)
        print(summary[summary.kind=="fixed"].to_string(index=False))
    write(out/"status.json",dict(seeds=list(SEEDS),elapsed_this_launch=time.monotonic()-start,
        peak_bytes=torch.cuda.max_memory_allocated(),completed=True,eligible_per_seed=[
            int(frame.loc[(frame.kind=="fixed") & (frame.cohort=="own"),"n"].iloc[0])
            for frame in (reports[reports.seed==seed] for seed in SEEDS)]))
    with zipfile.ZipFile(out/"reports.zip","w",zipfile.ZIP_DEFLATED) as z:
        for f in [*out.glob("*.csv"),out/"status.json",out/"protocol.json",*out.glob("seed-*/*.csv"),
                  *out.glob("seed-*/locked.json")]:
            if f.name!="development.csv" and not f.name.startswith("private"):
                z.write(f,f.relative_to(out))
        z.write(Path(__file__).resolve().parents[1]/"docs/BLUR_REPLICATION.md","METHODS.md")
    print("COMPLETE",out/"reports.zip")


if __name__=="__main__":
    main()
