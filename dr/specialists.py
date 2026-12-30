"""Mask-supervised, independently trainable retinal specialists."""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.transforms import functional as TF

from .data import MEAN, STD
from .epoch_resume import load_epoch, save_epoch
from .images import field_box, seed_for
from .networks import freeze_stats, tune
from .runtime import Profile, autocast, environment, precision
from .training import device_for, digest

CHANNELS = {"red": ("ma", "haemorrhage"), "bright": ("hard_exudate", "soft_exudate"),
            "vessel": ("vessel",), "beading": ("beading",)}
CANDIDATES = {"red": ("compact", "r18"), "bright": ("googlenet", "efficientnetb0"),
              "vessel": ("r18", "r50"), "beading": ("r18", "r50")}


def stages_for(arch, pretrained):
    weights = "DEFAULT" if pretrained else None
    if arch == "compact":
        stages = []
        channels = [3, 16, 32, 64]
        for a, b in zip(channels, channels[1:]):
            stages.append(nn.Sequential(nn.Conv2d(a,b,3,stride=2,padding=1), nn.ReLU(),
                                        nn.Conv2d(b,b,3,padding=1), nn.ReLU()))
        return stages, 16, 64
    if arch in ("r18", "r50"):
        m = (models.resnet18 if arch == "r18" else models.resnet50)(weights=weights)
        return [nn.Sequential(m.conv1,m.bn1,m.relu), nn.Sequential(m.maxpool,m.layer1),
                m.layer2,m.layer3,m.layer4], 64, m.fc.in_features
    if arch == "googlenet":
        m = models.googlenet(weights=weights, init_weights=False)
        return [m.conv1, nn.Sequential(m.maxpool1,m.conv2,m.conv3,m.maxpool2,m.inception3a,m.inception3b),
                nn.Sequential(m.maxpool3,m.inception4a,m.inception4b,m.inception4c,m.inception4d,m.inception4e),
                nn.Sequential(m.maxpool4,m.inception5a,m.inception5b)], 64, 1024
    m = models.efficientnet_b0(weights=weights)
    return list(m.features), 32, 1280


class Specialist(nn.Module):
    def __init__(self, kind, arch, pretrained=False, policy="full", last=1, outputs=None):
        super().__init__()
        if arch not in CANDIDATES[kind]:
            raise ValueError(f"Unsupported {kind} architecture {arch}")
        stages, early, late = stages_for(arch, pretrained)
        self.encoder = nn.ModuleList(stages)
        tune(self.encoder, stages, policy, last)
        self.context = nn.Conv2d(late,32,1)
        self.decoder = nn.Sequential(nn.Conv2d(early+32,32,3,padding=1),nn.ReLU(),
                                     nn.Conv2d(32,outputs if outputs is not None else len(CHANNELS[kind]),1))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            freeze_stats(self.encoder)
        return self

    def forward(self, x):
        first = self.encoder[0](x)
        h = first
        for stage in self.encoder[1:]:
            h = stage(h)
        context = F.interpolate(self.context(h), first.shape[-2:], mode="bilinear",align_corners=False)
        logits = self.decoder(torch.cat((first,context),1))
        return F.interpolate(logits,x.shape[-2:],mode="bilinear",align_corners=False)


def annotation_rows(csv, kind, development):
    root = Path(csv).resolve().parent
    frame = pd.read_csv(csv,dtype=str,keep_default_na=False)
    fields = ["image","path","patient","split",*CHANNELS[kind]]
    if set(fields)-set(frame):
        raise ValueError(f"Annotation CSV requires {fields}")
    # Blank = unknown. A dash explicitly confirms an examined, empty mask.
    rows = frame.loc[(frame[fields] != "").all(axis=1),fields].copy()
    if set(rows.split)!={"train","select"} or rows.image.duplicated().any():
        raise ValueError(f"{kind} requires unique, completely annotated train and select images")
    rows["path"] = [str((root/p).resolve()) for p in rows.path]
    if rows.path.duplicated().any() or rows.groupby("patient").split.nunique().max()>1:
        raise ValueError("Duplicate annotation path or patient crossing splits")
    for key in ("patient","path","image"):
        mapping = development.groupby(key).split.first()
        expected = rows[key].map(mapping)
        if (expected.notna() & (expected != rows.split)).any():
            raise ValueError(f"Specialist split conflicts with grading split for {key}")
    for name in CHANNELS[kind]:
        rows[name] = [p if p=="-" else str((root/p).resolve()) for p in rows[name]]
    return rows


def canonical(row, kind, size):
    with Image.open(row.path) as f:
        photo = f.convert("RGB")
    box = field_box(photo,row.path)
    def align(im, nearest):
        crop = im.crop(box)
        side = max(crop.size)
        canvas = Image.new(im.mode,(side,side))
        canvas.paste(crop,((side-crop.width)//2,(side-crop.height)//2))
        return canvas.resize((size,size),Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
    masks = []
    for channel in CHANNELS[kind]:
        path = row[channel]
        if path=="-":
            masks.append(np.zeros((size,size),bool))
        else:
            with Image.open(path) as mask:
                if mask.size != photo.size:
                    raise ValueError(f"Unregistered {channel} mask: {row.image}")
                masks.append(np.asarray(align(mask.convert("L"),True))>0)
    return align(photo,False),np.stack(masks)


def tensor(image):
    return TF.normalize(TF.to_tensor(image),MEAN,STD)


class TrainingPatches(torch.utils.data.Dataset):
    def __init__(self, rows, kind, canvas, patch, count, seed, hard_negatives=None):
        self.rows, self.kind, self.canvas, self.patch = rows, kind, canvas, patch
        self.count, self.seed, self.epoch = count, seed, 0
        self.hard_negatives = hard_negatives

    def __len__(self):
        return len(self.rows)*self.count

    def __getitem__(self, index):
        row = self.rows.iloc[index//self.count]
        im,mask = canonical(row,self.kind,self.canvas)
        rng = np.random.default_rng(seed_for(self.seed,self.epoch,row.image,index))
        p = self.patch
        # Alternate random context with class-balanced positive sampling.
        available = np.flatnonzero(mask.any(axis=(1,2)))
        if self.hard_negatives is not None and index % 4 == 1 and self.hard_negatives.get(row.image):
            patches = self.hard_negatives[row.image]
            x, y = patches[rng.integers(len(patches))]
        elif len(available) and (index % 2 == 0 or
                                 (self.hard_negatives is not None and index % 4 == 3)):
            channel = 0 if self.hard_negatives is not None and 0 in available else rng.choice(available)
            ys,xs = np.where(mask[channel])
            i = rng.integers(len(ys))
            x,y = np.clip([xs[i]-rng.integers(p),ys[i]-rng.integers(p)],0,self.canvas-p)
        else:
            x,y = rng.integers(0,self.canvas-p+1,size=2)
        return tensor(im.crop((x,y,x+p,y+p))), torch.from_numpy(mask[:,y:y+p,x:x+p].copy()).float()


@torch.inference_mode()
def heatmaps(model, image, patch, batch, device, *, observe=None):
    """Tile the shared high-resolution field and average at overlapping boundaries."""
    w,h = image.size
    def starts(n):
        if n < patch:
            raise ValueError("Patch exceeds retinal canvas")
        return sorted(set([*range(0,n-patch+1,patch),n-patch]))
    coords = [(x,y) for y in starts(h) for x in starts(w)]
    counts = np.zeros((h,w),np.float32)
    total = None
    for start in range(0,len(coords),batch):
        locations = coords[start:start+batch]
        tiles = [tensor(image.crop((x,y,x+patch,y+patch))) for x,y in locations]
        pred = model(torch.stack(tiles).to(device)).float().sigmoid().cpu().numpy()
        if observe is not None:
            observe([(y, x) for x, y in locations], patch)
        if total is None:
            total = np.zeros((pred.shape[1],h,w),np.float32)
        for prob,(x,y) in zip(pred,locations):
            total[:,y:y+patch,x:x+patch] += prob
            counts[y:y+patch,x:x+patch] += 1
    return total/counts


def detection_counts(score, mask, threshold):
    """One-to-one connected-component overlap at a fixed probability threshold."""
    return _match_components(score, threshold, *ndimage.label(mask))


def _match_components(score, threshold, gt, n):
    pred,m = ndimage.label(score>=threshold)
    both = (pred>0)&(gt>0)
    pairs, areas = np.unique(np.stack([pred[both],gt[both]],axis=1),axis=0,return_counts=True)
    used, found = set(),set()
    for i in np.argsort(-areas):
        a,b = pairs[i]
        if a not in used and b not in found:
            used.add(a)
            found.add(b)
    return np.array([len(found),m-len(found),n])


def validate(model, rows, kind, args, patch, device, channels=None):
    model.eval()
    thresholds = np.linspace(.05,.95,19)
    channels = list(range(len(CHANNELS[kind]))) if channels is None else list(channels)
    counts = np.zeros((len(channels),len(thresholds),3))
    dice = np.zeros((len(channels),2))
    for _,row in rows.iterrows():
        im,mask = canonical(row,kind,args.canvas)
        maps = heatmaps(model,im,patch,args.patch_batch,device)
        for c,(score,target) in enumerate(zip(maps[channels],mask[channels])):
            dice[c] += [2*((score>=.5)&target).sum(),(score>=.5).sum()+target.sum()]
            if kind!="vessel":
                gt, n = ndimage.label(target)
                for t,cut in enumerate(thresholds):
                    counts[c,t] += _match_components(score,cut,gt,n)
    if kind=="vessel":
        return float(np.mean(dice[:,0]/np.maximum(1,dice[:,1])))
    scores = []
    for arr in counts:
        if arr[0,2]==0:
            raise ValueError(f"{kind} select split needs positives of each annotated class")
        valid = arr[:,1]<=len(rows)  # one false positive per image per class
        scores.append(float(arr[valid,0].max()/arr[0,2]) if valid.any() else 0.)
    return float(np.mean(scores))


def train_candidate(rows, kind, arch, policy, args, out, *, model_factory=None,
                    target_channels=None, selection_channels=None, checkpoint_metadata=None):
    torch.manual_seed(args.seed)
    patch = args.vessel_patch if kind in ("vessel","beading") else args.patch
    train = TrainingPatches(rows[rows.split=="train"],kind,args.canvas,patch,args.patches_per_eye,args.seed,
                            getattr(args, "hard_negatives", None))
    device = device_for(args.device)
    model = (Specialist(kind,arch,not args.scratch,policy,args.last) if model_factory is None
             else model_factory()).to(device)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0003)
    batches = torch.utils.data.DataLoader(train,batch_size=args.patch_batch,shuffle=True,
                          num_workers=args.workers,pin_memory=device.type=="cuda")
    mode = precision(device,args.precision)
    scaler = torch.amp.GradScaler("cuda",enabled=mode=="fp16")
    profile = Profile(device)
    recovered = load_epoch(model,opt,scaler,device)
    best, history = recovered.get("best",-1.), recovered.get("history",[])
    best_state = recovered.pop("best_state",None)
    def write_best(state):
        torch.save(dict(state=state,kind=kind,arch=arch,patch=patch,canvas=args.canvas)
                   | (checkpoint_metadata or {}),out)
    if best_state is not None:
        write_best(best_state)
    for epoch in range(len(history),args.specialist_epochs):
        started = time.perf_counter()
        train.epoch = epoch
        model.train()
        for x,y in batches:
            if target_channels is not None:
                y = y[:, list(target_channels)]
            x,y = x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(device,mode):
                logits = model(x)
            logits = logits.float()
            p = logits.sigmoid()
            dice = (2*(p*y).sum((0,2,3))+1)/((p+y).sum((0,2,3))+1)
            loss = F.binary_cross_entropy_with_logits(logits,y)+1-dice.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite specialist loss")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        selected = rows[rows.split=="select"]
        score = (validate(model,selected,kind,args,patch,device) if selection_channels is None else
                 validate(model,selected,kind,args,patch,device,channels=selection_channels))
        history.append(score)
        print(f"{kind}/{arch}/{policy} epoch={epoch+1}/{args.specialist_epochs} "
              f"validation={score:.5f} seconds={time.perf_counter()-started:.1f}",flush=True)
        if score>best:
            best = score
            write_best(model.state_dict())
            if os.environ.get("DR_STAGE_EPOCH_FILE"):
                best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        save_epoch(model,opt,scaler,device,dict(history=history,best=best,best_state=best_state))
    return dict(kind=kind,arch=arch,tune=policy,last=args.last,score=best,history=history,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                parameters=sum(p.numel() for p in model.parameters()),
                trainable_stages=[i for i,stage in enumerate(model.encoder) if any(p.requires_grad for p in stage.parameters())],
                decoder_trainable=True,checkpoint=str(out),
                sha256=digest(out),profile=profile.finish(),runtime=environment(device))
