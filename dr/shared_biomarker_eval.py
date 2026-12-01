"""Frozen grader and native biomarker inference on registered cohorts."""
from copy import copy
import numpy as np
import pandas as pd
from PIL import Image
import torch
from scipy.special import expit, softmax
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from torch.nn import functional as F

from .biomarker_fusion import GlobalViews
from .data import Photos
from .evaluation import classifier_summary
from .features import PROBS
from .ma_metrics import BUDGETS, CUTS, DENSE_CUTS, bootstrap_locked, component_counts, operating_indices
from .ma_native import native_photo, pad_array, positions
from .networks import restore
from .shared_biomarker import CHANNELS, EMBEDDING_DIM, GradingHead, SharedBiomarker
from .shared_biomarker_data import green_plane, tensor
from .spatial_pool import SpatialPool
from .biomarker_unet import build_segmenter
from .training import device_for, loader


@torch.inference_mode()
def native_outputs(model, image, args, device, *, masks=False):
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    green = pad_array(green_plane(rgb,args.green),args.patch)
    rgb = pad_array(rgb,args.patch)
    field = rgb.max(2)>12
    p = args.patch
    stride = args.stride or p*3//4
    if not 1 <= stride <= p:
        raise ValueError("Stride must be positive and no larger than patch")
    pooling = getattr(args,"pooling","legacy")
    if pooling not in ("legacy","spatial_v2"):
        raise ValueError("Unknown feature pooling")
    edge = np.maximum(np.hanning(p),.1).astype(np.float32)
    window = edge[:,None]*edge[None,:]
    pool = SpatialPool(field,EMBEDDING_DIM//2,p,window) if pooling=="spatial_v2" else None
    coords = [(y,x) for y in positions(rgb.shape[0],p,stride) for x in positions(rgb.shape[1],p,stride)
              if field[y:y+p,x:x+p].any()]
    if not coords:
        raise ValueError("Image has no retinal field")
    if masks:
        heat = np.zeros((len(CHANNELS),*field.shape),np.float32)
        weights = np.zeros(field.shape,np.float32)
        edge = np.maximum(np.hanning(p),.1).astype(np.float32)
        window = edge[:,None]*edge[None,:]
    total = torch.zeros(EMBEDDING_DIM//2,device=device)
    maximum = torch.full_like(total,-torch.inf)
    support = torch.zeros((),device=device)
    for offset in range(0,len(coords),args.tile_batch):
        group = coords[offset:offset+args.tile_batch]
        rgb_batch = torch.stack([tensor(rgb[y:y+p,x:x+p]) for y,x in group]).to(device)
        green_batch = torch.stack([tensor(green[y:y+p,x:x+p]) for y,x in group]).to(device)
        latent, logits = model(rgb_batch,green_batch,masks=masks)
        valid = torch.as_tensor(np.stack([field[y:y+p,x:x+p] for y,x in group]),
                                dtype=torch.float32,device=device)
        valid = F.interpolate(valid[:,None],size=latent.shape[-2:],mode="area")
        latent = latent.float()
        if not torch.isfinite(latent).all():
            raise FloatingPointError("Nonfinite native latent features")
        if pool is not None:
            dense = F.interpolate(latent,size=(p,p),mode="bilinear",align_corners=False).cpu().numpy()
            for (y,x),values in zip(group,dense):
                pool.add(y,x,values)
        total += (latent*valid).sum((0,2,3))
        support += valid.sum()
        maximum = torch.maximum(maximum,latent.masked_fill(valid==0,-torch.inf).amax((0,2,3)))
        if masks:
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite lesion heatmaps")
            for score,(y,x) in zip(logits.float().sigmoid().cpu().numpy(),group,strict=True):
                heat[:,y:y+p,x:x+p] += window*score
                weights[y:y+p,x:x+p] += window
    vector = pool.finish() if pool is not None else torch.cat((total/support,maximum)).cpu().numpy()
    if not np.isfinite(vector).all():
        raise FloatingPointError("Nonfinite concatenated biomarker embedding")
    return vector, (heat[:,:h,:w]/weights[:h,:w].clip(1e-8)*field[:h,:w] if masks else None)


@torch.inference_mode()
def grader_outputs(rows, checkpoint, opts, device):
    model, state = restore(checkpoint,device)
    if state["task"] != "grade" or state["size"] != opts.size:
        raise ValueError("Expected the selected frozen grading checkpoint and input size")
    dataset = GlobalViews(Photos(rows,opts.canvas,opts.view_seed,"natural"),opts.size)
    grades, referable, pooled, order = [],[],[],[]
    def hook(_module,_inputs,out):
        pooled.append(out.flatten(1).float().cpu().numpy())
    handle = model.encoder.register_forward_hook(hook)
    try:
        for batch in loader(dataset,opts):
            grade, ref = model(batch["x"].to(device))
            grades.append(grade.float().cpu().numpy()/state["temperatures"][0])
            referable.append(ref.flatten().float().cpu().numpy()/state["temperatures"][1])
            order.extend(batch["image"])
    finally:
        handle.remove()
    if order != list(rows.image):
        raise ValueError("Grader embeddings are not in manifest order")
    return softmax(np.concatenate(grades),axis=1),expit(np.concatenate(referable)),np.concatenate(pooled)


def native_lesion_counts(score, mask_path, size, box, *, cuts=CUTS, matching="legacy_greedy"):
    """Count every annotated lesion on the original grid, including beyond the crop."""
    width, height = size
    left, top, right, bottom = box
    if score.shape != (bottom-top, right-left):
        raise ValueError("Lesion prediction shape does not match the retinal crop")
    if mask_path == "-":
        target = np.zeros((height,width),dtype=bool)
    else:
        with Image.open(mask_path) as source:
            if source.size != size:
                raise ValueError(f"Mask geometry does not match the original image: {mask_path}")
            target = np.asarray(source.convert("L")) > 0
    cropped = target[top:bottom,left:right]
    outside = int(target.sum())-int(cropped.sum())
    if not outside:
        return component_counts(score,cropped,cuts,matching=matching), outside
    full_score = np.zeros((height,width),dtype=score.dtype)
    full_score[top:bottom,left:right] = score
    return component_counts(full_score,target,cuts,matching=matching), outside


def lesion_counts(model, data, args, device, role, crop_audit, *, cuts=None):
    cuts = (DENSE_CUTS if getattr(args,"matching","legacy_greedy")=="max_cardinality_v2" else CUTS) if cuts is None else cuts
    map_options = copy(args)
    map_options.pooling = "legacy"  # Embedding discarded here; avoid expensive feature stitching.
    records = []
    for row in data.itertuples(index=False):
        masks = [getattr(row,k) for k in CHANNELS[:4]]
        if not any(masks):
            continue
        image, size, box = native_photo(row.path)
        _, maps = native_outputs(model,image,map_options,device,masks=True)
        for k, (channel,mask) in enumerate(zip(CHANNELS,masks)):
            if mask:
                counts, outside = native_lesion_counts(maps[k],mask,size,box,cuts=cuts,
                    matching=getattr(args,"matching","legacy_greedy"))
                records.append((str(row.patient),str(row.image),channel,counts))
                crop_audit.append(dict(role=role,patient=row.patient,image=row.image,lesion=channel,
                                       annotated_pixels_outside_crop=outside))
        print(f"Lesion masks: {row.image}", flush=True)
    return records


def lesion_reports(model, select, external, args, device, out):
    cuts = DENSE_CUTS if getattr(args,"matching","legacy_greedy")=="max_cardinality_v2" else CUTS
    crop_audit = []
    val = lesion_counts(model,select,args,device,"selection",crop_audit)
    locked = {}
    for channel in CHANNELS[:4]:
        take = [counts for _,_,kind,counts in val if kind == channel]
        if take and np.stack(take).sum(0)[0,2] > 0:
            locked[channel] = operating_indices(np.stack(take).sum(0),len(take),cuts)
    # Record choices before running inference on the external mask cohort.
    pd.DataFrame([dict(lesion=k,fp_budget=b,threshold=cuts[i]) for k,idx in locked.items()
                  for b,i in zip(BUDGETS,idx,strict=True)]).to_csv(out/"lesion_thresholds.csv",index=False)
    rows = lesion_counts(model,external,args,device,"evaluation",crop_audit)
    pd.DataFrame(crop_audit).to_csv(out/"lesion_crop_audit.csv",index=False)
    curves, points, details = [],[],[]
    for channel, idx in locked.items():
        group = [(patient,image,value) for patient,image,kind,value in rows if kind==channel]
        if not group:
            continue
        counts = np.stack([value for _,_,value in group])
        total = counts.sum(0)
        positives = total[0,2]
        intervals = (bootstrap_locked(counts[:,idx],[p for p,_,_ in group],args.bootstrap,args.seed)
                     if positives else np.full((2,len(idx)),np.nan))
        for j,(cut, (hits, fp, n)) in enumerate(zip(cuts,total,strict=True)):
            curves.append(dict(lesion=channel,threshold=cut,detected=hits,false_positives=fp,
                               annotated=n,images=len(group),fp_per_image=fp/len(group),
                               sensitivity=hits/n if n else np.nan))
        for k,(budget,i) in enumerate(zip(BUDGETS,idx,strict=True)):
            hits,fp,n = total[i]
            points.append(dict(lesion=channel,fp_budget=budget,threshold=cuts[i],detected=hits,
                               false_positives=fp,annotated=n,images=len(group),
                               fp_per_image=fp/len(group), sensitivity=hits/n if n else np.nan,
                               ci_low=intervals[0,k],ci_high=intervals[1,k]))
            details.extend(dict(patient=p,image=image,lesion=channel,fp_budget=budget,
                                detected=c[i,0],false_positives=c[i,1],annotated=c[i,2])
                           for p,image,c in group)
    for name,values in (("lesion_froc",curves),("lesion_operating",points),("lesion_per_image",details)):
        pd.DataFrame(values).to_csv(out/f"{name}.csv",index=False)


def grading_report(rows, arms, args, out):
    stats, predictions = [],[]
    labels = rows.grade.to_numpy()
    yref = labels>=2
    groups = list(rows.groupby("patient", sort=False).indices.values())
    rng = np.random.default_rng(args.seed)
    points = {}
    for name,(grade,ref) in arms.items():
        pred = np.argmax(grade,axis=1)
        frame = rows[["image","patient","grade"]].copy()
        frame[PROBS] = grade
        frame["ref_probability"] = ref
        frame["predicted_grade"] = pred
        frame["arm"] = name
        predictions.append(frame)
        values = classifier_summary(frame)
        values.update(arm=name,patients=len(groups),missed=int((yref & (ref<.5)).sum()),
                      false_referrals=int((~yref & (ref>=.5)).sum()),referable=int(yref.sum()))
        stats.append(values)
        points[name] = ((pred==labels).astype(float), (yref & (ref<.5)).astype(float))
    contrasts = []
    comparisons = [("global_and_biomarker","global_mlp"),("global_and_biomarker","frozen_grader"),
                   ("biomarker_only","frozen_grader")]
    draws = [np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
             for _ in range(args.bootstrap)]
    for arm,base in comparisons:
        for metric in ("accuracy","missed_referable_rate","qwk","ref_auroc"):
            def difference(ix):
                y = labels[ix]
                truth = yref[ix]
                if metric == "accuracy":
                    return (points[arm][0][ix]-points[base][0][ix]).mean()
                if metric == "missed_referable_rate":
                    return (points[arm][1][ix]-points[base][1][ix]).sum()/truth.sum() if truth.any() else np.nan
                if metric == "ref_auroc":
                    if truth.min() == truth.max():
                        return np.nan
                    return roc_auc_score(truth,arms[arm][1][ix])-roc_auc_score(truth,arms[base][1][ix])
                def qwk(name):
                    predicted = arms[name][0][ix].argmax(1)
                    if np.unique(np.r_[y,predicted]).size < 2:
                        return np.nan
                    return cohen_kappa_score(y,predicted,labels=range(5),weights="quadratic")
                return qwk(arm)-qwk(base)
            samples = np.asarray([difference(ix) for ix in draws])
            samples = samples[np.isfinite(samples)]
            lo,hi = np.quantile(samples,[.025,.975]) if len(samples) else (np.nan,np.nan)
            contrasts.append(dict(arm=arm,baseline=base,metric=metric,delta=difference(np.arange(len(labels))),
                                  ci_low=lo,ci_high=hi,bootstrap=len(samples)))
    pd.DataFrame(stats).to_csv(out/"grading.csv",index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"paired.csv",index=False)
    return pd.DataFrame(stats)


@torch.inference_mode()
def predict(image, checkpoint, device):
    """Single-photo grading from the bundled biomarker checkpoint."""
    from argparse import Namespace

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_segmenter(state.get("architecture","shared"),
                            detail=state.get("detail",True)).to(device).eval()
    model.load_state_dict(state["segmenter"])
    photo, _, _ = native_photo(image)
    vector, _ = native_outputs(model, photo, Namespace(**state["options"]), device)
    bio = ((torch.from_numpy(vector)-state["center"])/state["scale"]).clamp(-8,8)
    features = torch.cat((torch.zeros(state["global_width"]),bio)).to(device)
    head = GradingHead(len(features)).to(device).eval()
    head.load_state_dict(state["head"])
    logits, ref = head(features[None])
    t_grade,t_ref = state["temperatures"]
    probabilities = (logits[0]/t_grade).softmax(0)
    return dict(grade=int(probabilities.argmax()), grade_probabilities=probabilities.tolist(),
                referable_probability=float((ref[0]/t_ref).sigmoid()))


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Grade a photograph with the standalone biomarker model.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    options = parser.parse_args()
    print(json.dumps(predict(options.image, options.checkpoint, device_for(options.device)), indent=2))
