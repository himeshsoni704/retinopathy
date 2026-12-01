"""Reselect available checkpoints using selection eyes only; retain both metric versions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .attention_cache import atomic_json, atomic_npz, checked_cache, records_hash
from .biomarker_unet import build_segmenter
from .ma_metrics import BUDGETS, DENSE_CUTS, MATCHING_RULES, operating_indices
from .ma_native import native_photo
from .shared_biomarker import CHANNELS
from .shared_biomarker_data import annotations
from .shared_biomarker_eval import native_outputs, native_lesion_counts
from .shared_biomarker_train import atomic_save
from .training import device_for, digest


def audit(run, out, device_name="auto"):
    run, out = Path(run).resolve(), Path(out).resolve()
    provenance = json.loads((run/"provenance.json").read_text())
    config = provenance["config"]
    source = annotations([config["annotations"], *config.get("extra_annotations",[])])
    fingerprint = records_hash(source,CHANNELS)
    if fingerprint != provenance["segmentation"]:
        raise ValueError("Source annotations changed since the original study")
    rows = source[source.split=="select"].sort_values("image")
    if rows.empty:
        raise ValueError("No selection images")
    checkpoints = sorted((run/"segmenter").glob("epoch-*.pt"))
    checkpoints += [p for p in (run/"segmenter"/"best.pt",run/"segmenter"/"latest.pt") if p.exists()]
    if not checkpoints:
        raise ValueError("No saved segmenter checkpoints; cannot reconstruct unsaved epochs")
    locked = run/"segmenter"/"complete.json"
    if locked.exists() and digest(run/"segmenter"/"best.pt") != json.loads(locked.read_text())["sha256"]:
        raise ValueError("Original locked checkpoint changed")
    signature = dict(role="selection_only",source=str(run),source_provenance=digest(run/"provenance.json"),annotations=fingerprint,
                     checkpoints={str(p):digest(p) for p in checkpoints},
                     code={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")})
    checked_cache(out,signature)
    if (out/"complete.json").exists():
        return json.loads((out/"complete.json").read_text())
    device = device_for(device_name)
    options = argparse.Namespace(**config)
    options.pooling = "legacy"  # Embeddings unused; score maps are unaffected.
    all_curves, all_points, detail, summaries = [],[],[],[]
    for checkpoint in checkpoints:
        ck = torch.load(checkpoint,map_location="cpu",weights_only=True)
        architecture = ck.get("architecture",config.get("architecture","shared"))
        model = build_segmenter(architecture,detail=ck.get("detail",not config.get("no_detail",False)))
        model.load_state_dict(ck["model"])
        del ck
        model.to(device).eval()
        cache = out/checkpoint.stem
        cache.mkdir(exist_ok=True)
        collected = {(rule,kind):[] for rule in MATCHING_RULES for kind in CHANNELS[:4]}
        for i,row in enumerate(rows.itertuples(index=False)):
            item = cache/f"counts-{i:06d}.npz"
            if item.exists():
                with np.load(item,allow_pickle=False) as stored:
                    values = dict(stored)
            else:
                photo,size,box = native_photo(row.path)
                _, maps = native_outputs(model,photo,options,device,masks=True)
                values = {}
                for k,kind in enumerate(CHANNELS[:4]):
                    mask = getattr(row,kind)
                    if not mask:
                        continue
                    for rule in MATCHING_RULES:
                        counts,_ = native_lesion_counts(maps[k],mask,size,box,cuts=DENSE_CUTS,matching=rule)
                        values[rule+"__"+kind] = counts
                atomic_npz(item,**values)
            for key,value in values.items():
                rule,kind = key.split("__")
                collected[rule,kind].append(value)
                for cut,(tp,fp,n) in zip(DENSE_CUTS,value):
                    detail.append(dict(checkpoint=checkpoint.name,matching=rule,patient=row.patient,
                        image=row.image,lesion=kind,threshold=cut,detected=tp,false_positives=fp,annotated=n))
            print(f"Audit {checkpoint.name}: {row.image}",flush=True)
        for rule in MATCHING_RULES:
            points = []
            for kind in CHANNELS[:4]:
                values = collected[rule,kind]
                if not values:
                    continue
                total = np.stack(values).sum(0)
                curves = [dict(checkpoint=checkpoint.name,matching=rule,lesion=kind,threshold=cut,
                    detected=tp,false_positives=fp,annotated=n,images=len(values),
                    fp_per_image=fp/len(values),sensitivity=tp/n if n else np.nan)
                    for cut,(tp,fp,n) in zip(DENSE_CUTS,total)]
                all_curves.extend(curves)
                if total[0,2]:
                    indices = operating_indices(total,len(values),DENSE_CUTS)
                    points.extend(dict(fp_budget=budget,**curves[index]) for budget,index in zip(BUDGETS,indices))
            all_points.extend(points)
            if points:
                summaries.append(dict(checkpoint=checkpoint.name,matching=rule,
                                      selection_score=float(np.mean([x["sensitivity"] for x in points]))))
        model.cpu()
        del model
    corrected = [r for r in summaries if r["matching"]=="max_cardinality_v2"]
    if not corrected:
        raise ValueError("No annotated selection lesions")
    chosen = max(corrected,key=lambda r:(r["selection_score"],r["checkpoint"]=="best.pt"))
    selected = run/"segmenter"/chosen["checkpoint"]
    state = torch.load(selected,map_location="cpu",weights_only=True)
    atomic_save(dict(model=state["model"],architecture=state.get("architecture",config.get("architecture","shared")),
                     detail=state.get("detail",not config.get("no_detail",False)),
                     source_sha256=digest(selected)),out/"selected.pt")
    for name,values in (("froc",all_curves),("operating",all_points),("per_image",detail),("selection",summaries)):
        pd.DataFrame(values).to_csv(out/f"{name}.csv",index=False)
    pd.DataFrame([x for x in all_points if x["checkpoint"]==chosen["checkpoint"]
                  and x["matching"]=="max_cardinality_v2"]).to_csv(out/"locked_thresholds.csv",index=False)
    result = dict(**chosen,role="selection_only",source_sha256=digest(selected),
                  selected_sha256=digest(out/"selected.pt"),available_checkpoints=len(checkpoints),
                  warning="Reselection covers saved checkpoints only; no external labels were used.")
    atomic_json(out/"complete.json",result)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--device",default="auto")
    a=p.parse_args()
    print(json.dumps(audit(a.run,a.out,a.device),indent=2))
