"""Evaluate locked shared biomarker heatmaps on development selection eyes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .attention_cache import atomic_json, records_hash
from .ma_metrics import BUDGETS, CUTS, operating_indices
from .ma_native import native_photo
from .shared_biomarker import CHANNELS
from .shared_biomarker_data import annotations
from .shared_biomarker_eval import native_lesion_counts, native_outputs
from .shared_biomarker_train import restore
from .training import device_for, digest

LESIONS = CHANNELS[:4]
DIAGNOSTIC_CUTS = np.unique(np.r_[CUTS,np.arange(.85,.999,.005),.9995,.9999])


def overlay(photo, mask, score, output):
    """Show one annotated region on an absolute 0–1 score scale."""
    y, x = np.argwhere(mask)[0]
    box = (max(0,x-96),max(0,y-96),min(photo.width,x+96),min(photo.height,y+96))
    x0,y0,x1,y1 = box
    photo = photo.crop(box)
    mask = mask[y0:y1,x0:x1]
    score = score[y0:y1,x0:x1]
    labels = np.asarray(photo).copy()
    labels[mask] = (255,32,32)
    panels = [photo,Image.fromarray(labels),Image.fromarray(np.uint8(score*255)).convert("RGB")]
    width,height = 288,288
    figure = Image.new("RGB",(width*3,height+20))
    draw = ImageDraw.Draw(figure)
    for i,(panel,title) in enumerate(zip(panels,("Input","Annotation","Probability (0 to 1)"))):
        figure.paste(panel.resize((width,height),Image.Resampling.NEAREST),(i*width,20))
        draw.text((i*width+8,4),title,fill="white")
    figure.save(output)


def diagnose(run, output, device_name):
    provenance = json.loads((run/"provenance.json").read_text())
    config = provenance["config"]
    checkpoint = run/"segmenter"/"best.pt"
    locked = json.loads((checkpoint.parent/"complete.json").read_text())
    if digest(checkpoint) != locked["sha256"]:
        raise ValueError("Locked segmenter changed")
    dev = annotations([config["annotations"],*config["extra_annotations"]])
    if records_hash(dev,CHANNELS) != provenance["segmentation"]:
        raise ValueError("Locked development annotations changed")
    device = device_for(device_name)
    model = restore(checkpoint,device)
    options = argparse.Namespace(**config)
    output.mkdir(parents=True,exist_ok=False)
    counts = {kind:[] for kind in LESIONS}
    quantiles, examples = [],set()
    for row in dev[dev.split=="select"].itertuples(index=False):
        if not any(getattr(row,kind) for kind in LESIONS):
            continue
        rgb,size,box = native_photo(row.path)
        _, maps = native_outputs(model,rgb,options,device,masks=True)
        field = np.asarray(rgb).max(2)>12
        for k,kind in enumerate(LESIONS):
            mask_path = getattr(row,kind)
            if not mask_path:
                continue
            score = maps[k]
            values,outside = native_lesion_counts(score,mask_path,size,box,cuts=DIAGNOSTIC_CUTS,
                                                 matching=getattr(options,"matching","legacy_greedy"))
            counts[kind].append(values)
            mask = np.zeros(field.shape,bool)
            if mask_path != "-":
                with Image.open(mask_path) as source:
                    mask = np.asarray(source.convert("L").crop(box))>0
            if mask.any() and kind not in examples:
                overlay(rgb,mask,score,output/f"{kind}.png")
                examples.add(kind)
            for population,take in (("annotated_pixels",mask),("in_field_background",field & ~mask)):
                if take.any():
                    q = np.quantile(score[take],[.5,.9,.99,.999])
                    quantiles.append(dict(image=row.image,lesion=kind,population=population,
                                          pixels=int(take.sum()),annotated_pixels_outside_crop=outside,
                                          p50=q[0],p90=q[1],p99=q[2],p999=q[3]))
        print(f"Scored development eye {row.image}",flush=True)
    curves,operating = [],[]
    for kind,values in counts.items():
        if not values:
            continue
        summed = np.stack(values).sum(0)
        locked_indices = (operating_indices(summed,len(values),DIAGNOSTIC_CUTS) if summed[0,2] else [])
        series = [dict(lesion=kind,threshold=cut,detected=hit,annotated=n,false_positives=fp,
                       images=len(values),fp_per_image=fp/len(values),sensitivity=hit/n if n else np.nan)
                  for cut,(hit,fp,n) in zip(DIAGNOSTIC_CUTS,summed,strict=True)]
        curves.extend(series)
        operating.extend(dict(fp_budget=budget,**series[idx]) for budget,idx in zip(BUDGETS,locked_indices))
    for name,data in (("development_froc",curves),("development_operating",operating),
                      ("development_score_quantiles",quantiles)):
        pd.DataFrame(data).to_csv(output/f"{name}.csv",index=False)
    atomic_json(output/"complete.json",dict(role="selection",segmenter_sha256=locked["sha256"],
                                            matching=getattr(options,"matching","legacy_greedy"),
                                            development=provenance["segmentation"]))
    print(f"Development diagnostics: {output}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",default="auto")
    args = parser.parse_args()
    diagnose(args.run,args.out,args.device)
