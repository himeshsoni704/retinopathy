"""Predict and route one natural photograph using a saved biomarker experiment."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .biomarker_fusion import GlobalViews, apply_fusion, local_table
from .data import Photos
from .features import collect, PROBS
from .policy import route, scores
from .training import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",required=True,help="Experiment arm directory containing checker.joblib")
    p.add_argument("--image",required=True)
    p.add_argument("--device",default="auto")
    p.add_argument("--coverage",type=float,choices=[.8,.9],default=.9)
    p.add_argument("--maps",type=Path,help="New directory for registered specialist probability maps")
    a = p.parse_args()
    if a.maps:
        a.maps.mkdir(parents=True,exist_ok=False)
    arm = Path(a.arm).resolve()
    root = arm.parent.parent
    cfg = json.loads((root/"config.json").read_text())["options"]
    opts = argparse.Namespace(**cfg)
    opts.device,opts.workers = a.device,0
    opts.graders = [arm.parent/"grader.pt"]
    opts.quality,opts.damage = root/"quality.pt",root/"damage.pt"
    ck = joblib.load(arm/"checker.joblib")
    im = Path(a.image).resolve()
    row = pd.DataFrame([dict(image=im.name,path=str(im),patient="inference",split="external",grade=-1,quality=-1)])
    photo = Photos(row,opts.canvas,opts.seed)
    z = []
    table,meta = collect(GlobalViews(photo,opts.size),opts,z)
    if (arm/"fusion.joblib").exists():
        model = joblib.load(arm/"fusion.joblib")
        paths,ids = [],{}
        winners = json.loads((root/"winners.json").read_text())
        for k in ck["meta"]["specialists"]:
            path = root/Path(winners[k]["checkpoint"]).name
            ids[k] = digest(path)
            paths.append(path)
        if paths:
            table = table.merge(local_table(photo,paths,opts,a.maps),on=["image","variant"],validate="one_to_one")
        meta.update(specialists=ids,fusion=digest(arm/"fusion.joblib"))
        table = apply_fusion(table,np.concatenate(z),model)
    if meta!=ck["meta"]:
        raise ValueError("Model identities or inference precision differ from checker training")
    part = ck["targets"]["grade"]
    risk,accepted,decision = route(table,part,a.coverage)
    ref = ck["targets"]["referral"]
    print(json.dumps(dict(grade_probabilities=table[PROBS].iloc[0].tolist(),
        referable_probability=float(table.ref_probability.iloc[0]),estimated_grade_error=float(risk[0]),
        estimated_referral_error=float(scores(table,ref)[ref.get("routing_model","P6")][0]),
        route=decision[0],reported_grade=int(table.prediction.iloc[0]) if accepted[0] else None),indent=2))


if __name__=="__main__":
    main()
