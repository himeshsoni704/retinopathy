"""Early-stopped segmentation and grading with atomic epoch checkpoints."""
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, cohen_kappa_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .epoch_resume import load_epoch, save_epoch
from .runtime import autocast
from .shared_biomarker import CHANNELS, GradingHead, segmentation_loss
from .biomarker_unet import build_segmenter
from .shared_biomarker_data import SegmentationPatches
from .training import temperature


def atomic_save(value, path):
    partial = path.with_suffix(".partial")
    torch.save(value, partial)
    partial.replace(path)


def restore(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_segmenter(checkpoint.get("architecture","shared"),
                            detail=checkpoint.get("detail",True))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def histogram_ap(hist):
    positive = np.cumsum(hist[0, ::-1])
    total = positive + np.cumsum(hist[1, ::-1])
    precision = np.divide(positive, total, out=np.zeros_like(positive, dtype=float), where=total > 0)
    return (precision * hist[0, ::-1]).sum() / positive[-1] if positive[-1] else np.nan


def validation(model, loader, device):
    hist = np.zeros((len(CHANNELS), 2, 65536), dtype=np.int64)
    with torch.inference_mode():
        for rgb, green, masks, known in loader:
            _, output = model(rgb.to(device), green.to(device))
            if not torch.isfinite(output).all():
                raise FloatingPointError("Nonfinite mask logits in validation")
            probability = output.sigmoid().cpu().numpy()
            bins = (probability*65536).astype(int).clip(0, 65535)
            for k in range(len(CHANNELS)):
                take = known[:, k].numpy()
                selected = bins[take, k]
                target = masks[take, k].numpy().astype(bool)
                hist[k, 0] += np.bincount(selected[target], minlength=65536)
                hist[k, 1] += np.bincount(selected[~target], minlength=65536)
    scores = [histogram_ap(h) for h in hist]
    if not np.isfinite(scores).all():
        missing = [k for k, score in zip(CHANNELS, scores) if not np.isfinite(score)]
        raise ValueError(f"No positive validation patches for {missing}; fix annotations or sampling")
    return scores


def sanity(model, dataset, device, seed):
    """Require registered known masks and finite gradients through supervised heads."""
    eye_order = np.random.default_rng(seed).permutation(len(dataset.rows))
    indices = [eye*dataset.count+i for eye in eye_order for i in range(dataset.count)]
    found = {}
    required = {k for k,name in enumerate(CHANNELS) if any(getattr(row,name) for row in dataset.rows)}
    was_training = model.training
    model.eval()
    for i in indices:
        row = dataset[int(i)]
        for k in torch.where(row[3])[0].tolist():
            found.setdefault(k, row)
        if set(found) == required:
            break
    if not found or set(found) != required:
        raise ValueError("No registered training samples for one or more supervised heads")
    model.zero_grad(set_to_none=True)
    for k, (rgb, green, target, known) in found.items():
        _, logits = model(rgb[None].to(device), green[None].to(device))
        loss = segmentation_loss(logits[:, k:k+1], target[None,k:k+1].to(device),
                                 known[None,k:k+1].to(device))
        loss.backward()
        gradient = model.mask_heads[k].weight.grad
        if gradient is None or not torch.isfinite(gradient).all() or gradient.abs().sum() <= 0:
            raise FloatingPointError(f"Invalid gradient for {CHANNELS[k]}")
    model.zero_grad(set_to_none=True)
    model.train(was_training)


def epoch_training(args, model, opt, scaler, device, out, epochs, step, validate):
    # Restore the caller's environment after adapting the existing checkpoint helper.
    import os
    old = os.environ.get("DR_STAGE_EPOCH_FILE")
    os.environ["DR_STAGE_EPOCH_FILE"] = str(out/"latest.pt")
    start = perf_counter()
    try:
        state = load_epoch(model, opt, scaler, device)
        history = state.get("history", [])
        best = state.get("best", float("-inf"))
        stale = state.get("stale", 0)
        for epoch in range(len(history), epochs):
            if stale >= args.patience:
                break
            model.train()
            loss = step(epoch)
            model.eval()
            score, metrics = validate()
            if not np.isfinite(score):
                raise ValueError("Validation metric is nonfinite")
            if score > best + 1e-6:
                best, stale = score, 0
                atomic_save(checkpoint_payload(model,epoch+1), out/"best.pt")
            else:
                stale += 1
            save_every = getattr(args,"save_epochs",0)
            if hasattr(model,"architecture") and save_every and (epoch+1)%save_every == 0:
                atomic_save(checkpoint_payload(model,epoch+1),out/f"epoch-{epoch+1:04d}.pt")
            row = dict(epoch=epoch+1, loss=loss, selection_score=score, **metrics)
            history.append(row)
            save_epoch(model, opt, scaler, device, dict(history=history, best=best, stale=stale))
            pd.DataFrame(history).to_csv(out/"history.csv", index=False)
            print(f"{out.name}: {row}", flush=True)
        if not (out/"best.pt").is_file():
            raise RuntimeError(f"No valid checkpoint for {out.name}")
        return dict(epochs=len(history), best=best, seconds_this_attempt=perf_counter()-start)
    finally:
        if old is None:
            os.environ.pop("DR_STAGE_EPOCH_FILE", None)
        else:
            os.environ["DR_STAGE_EPOCH_FILE"] = old


def update(model, opt, scaler, loss, precision):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    if precision != "fp16" and not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite training gradient")
    scaler.step(opt)
    scaler.update()



def checkpoint_payload(model, epoch):
    result = dict(model=model.state_dict(), epoch=epoch)
    if hasattr(model,"architecture"):
        result.update(architecture=model.architecture, detail=model.detail_enabled)
    return result


@torch.inference_mode()
def whole_image_validation(model, rows, args, device):
    from .shared_biomarker_eval import lesion_counts
    from .ma_metrics import DENSE_CUTS, BUDGETS, operating_indices
    records = lesion_counts(model,rows,args,device,"selection",[],cuts=DENSE_CUTS)
    metrics = {}
    for kind in CHANNELS[:4]:
        values = [c for _,_,k,c in records if k==kind]
        if not values:
            continue
        total = np.stack(values).sum(0)
        if not total[0,2]:
            continue
        indices = operating_indices(total,len(values),DENSE_CUTS)
        for budget,index in zip(BUDGETS,indices):
            metrics[f"froc_{kind}_{budget:g}"] = float(total[index,0]/total[index,2])
    if not metrics:
        raise ValueError("Whole-image selection needs annotated lesions in select patients")
    return float(np.mean(list(metrics.values()))), metrics


def train_segmenter(args, rows, device, out, mode):
    torch.manual_seed(args.seed)
    common = (args.patch, args.patches, args.seed, args.green)
    train = SegmentationPatches(rows[rows.split == "train"], *common, augment=True)
    select = SegmentationPatches(rows[rows.split == "select"], *common, augment=False)
    model = build_segmenter(getattr(args,"architecture","shared"),
                            pretrained=getattr(args,"pretrained",False) and not (out/"latest.pt").is_file(),
                            detail=not getattr(args,"no_detail",False)).to(device)
    if not (out/"latest.pt").is_file():
        sanity(model, train, device, args.seed)
    decoder_lr = getattr(args,"decoder_lr",3e-4)
    parameters = model.parameters()
    if hasattr(model,"backbone"):
        encoder = list(model.backbone.stem.parameters()) + list(model.backbone.stages.parameters())
        encoder_ids = {id(parameter) for parameter in encoder}
        parameters = [dict(params=encoder,lr=getattr(args,"encoder_lr",3e-5)),
                      dict(params=[parameter for parameter in model.parameters() if id(parameter) not in encoder_ids],lr=decoder_lr)]
    opt = torch.optim.AdamW(parameters, lr=decoder_lr, weight_decay=.001)
    scaler = torch.amp.GradScaler("cuda", enabled=mode=="fp16")
    train_loader = DataLoader(train,batch_size=args.batch,shuffle=False,num_workers=args.workers,
                              pin_memory=device.type=="cuda")
    select_loader = DataLoader(select,batch_size=args.batch,num_workers=args.workers)
    def step(epoch):
        train.set_epoch(epoch)
        total = 0.
        for rgb, green, target, known in train_loader:
            opt.zero_grad(set_to_none=True)
            with autocast(device, mode):
                _, logits = model(rgb.to(device), green.to(device))
            loss = segmentation_loss(logits, target.to(device), known.to(device))
            update(model, opt, scaler, loss, mode)
            total += float(loss.detach())*len(rgb)
        return total/len(train)

    def validate():
        if getattr(args,"selection_metric","patch_ap")=="lesion_froc":
            return whole_image_validation(model, rows[rows.split=="select"], args, device)
        ap = validation(model, select_loader, device)
        return float(np.mean(ap)), {f"patch_ap_{k}": float(v) for k, v in zip(CHANNELS, ap)}

    return epoch_training(args, model, opt, scaler, device, out, args.seg_epochs, step, validate)


def train_head(args, fit, select, cal, train_x, select_x, cal_x, device, out):
    torch.manual_seed(args.seed)
    model = GradingHead(train_x.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    x = torch.as_tensor(train_x, dtype=torch.float32)
    y = torch.as_tensor(fit, dtype=torch.long)
    loader = DataLoader(TensorDataset(x,y), batch_size=max(args.batch,16), shuffle=True)
    def step(_epoch):
        total = 0.
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            grade, referral = model(x)
            loss = F.cross_entropy(grade,y) + F.binary_cross_entropy_with_logits(referral,(y>=2).float())
            update(model,opt,scaler,loss,"fp32")
            total += float(loss.detach())*len(y)
        return total/len(fit)

    def validate():
        grade, referral = scores(model, select_x, device)
        qwk = cohen_kappa_score(select,grade.argmax(1).numpy(),labels=range(5),weights="quadratic")
        ap = average_precision_score(select>=2, referral.numpy())
        return float(qwk), dict(referral_ap=float(ap))

    profile = epoch_training(args, model,opt,scaler,device,out,args.head_epochs,step,validate)
    state = torch.load(out/"best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    grade, referral = scores(model,cal_x,device)
    ycal = torch.as_tensor(cal,dtype=torch.long)
    state["temperatures"] = [temperature(grade,ycal), temperature(referral,ycal>=2,True)]
    atomic_save(state,out/"locked.pt")
    return profile


@torch.inference_mode()
def scores(model, x, device, batch=128):
    model.eval()
    total = [model(torch.as_tensor(part, dtype=torch.float32, device=device))
             for part in np.array_split(x, max(1,(len(x)+batch-1)//batch))]
    return tuple(torch.cat(values).cpu() for values in zip(*total))
