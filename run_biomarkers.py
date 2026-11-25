"""Run controlled biomarker, grading and routing experiments from registered annotations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from dr.biomarker_fusion import GlobalViews, experiment, local_table, make_views
from dr.confirm import freeze_selection
from dr.data import read_manifest
from dr.runtime import environment
from dr.specialists import CANDIDATES, annotation_rows, train_candidate
from dr.training import device_for, digest


def module(name,*args):
    cmd = [sys.executable,"-m",name,*map(str,args)]
    print(subprocess.list2cmdline(cmd),flush=True)
    subprocess.run(cmd,check=True)


def reserve_fusion(frame, seed):
    """Subdivide selection patients before any model sees their images."""
    frame = frame.copy()
    if not (frame.split=="fusion").any():
        select = frame[frame.split=="select"]
        patient_grades = select.groupby("patient").grade.max()
        rng = np.random.default_rng(seed)
        reserved = []
        for grade,group in patient_grades.groupby(patient_grades):
            patients = rng.permutation(group.index)
            reserved.extend(patients[:len(group)//2])
        frame.loc[frame.patient.isin(reserved),"split"] = "fusion"
    grades = set(frame.loc[frame.split=="fusion","grade"])
    if not set(range(5)) <= grades or not (frame.split=="select").any():
        raise ValueError("Reserve a patient-disjoint fusion split with all five grades; too few selection patients for the automatic subdivision")
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest","annotations","out"):
        p.add_argument("--"+field,required=True)
    p.add_argument("--archs",nargs="+",default=["r50","vit","retfound"],
                   choices=["r50","vit","retfound","r18","efficientnetb0","mobilenetv3"])
    p.add_argument("--retinal-weights")
    p.add_argument("--specialists",nargs="+",choices=list(CANDIDATES),default=["red","bright"])
    for kind,options in CANDIDATES.items():
        p.add_argument("--"+kind+"-archs",nargs="+",choices=options,default=list(options))
    p.add_argument("--specialist-tunes",nargs="+",choices=["head","late","full"],default=["full"])
    p.add_argument("--global-tunes",nargs="+",choices=["default","head","late","full"],default=["default"])
    p.add_argument("--shuffle-control", action="store_true", help="Evaluate a grade/quality-matched local evidence control on policy validation")
    p.add_argument("--coverage", type=float, choices=[.8,.9], default=.9)
    p.add_argument("--grade-eligibility", nargs="+", choices=["good","all-labeled"], default=["good"])
    p.add_argument("--augmentation",nargs="+",choices=["clean","random","conditioned"],default=["random","conditioned"])
    p.add_argument("--exposure-operator",choices=["dark","bright"],default="dark")
    p.add_argument("--noise-operator",choices=["noise","jpeg"],default="noise")
    p.add_argument("--presence-threshold",type=float,default=.5)
    p.add_argument("--last",type=int,default=2)
    p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--view-seed",type=int,default=42)
    p.add_argument("--seed",type=int,default=11)
    p.add_argument("--size",type=int,default=320)
    p.add_argument("--canvas",type=int,default=1536)
    p.add_argument("--patch",type=int,default=256)
    p.add_argument("--vessel-patch",type=int,default=512)
    p.add_argument("--patches-per-eye",type=int,default=8)
    p.add_argument("--patch-batch",type=int,default=4)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--accumulate",type=int,default=4)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--specialist-epochs",type=int,default=20)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--precision",choices=["fp16","bf16","fp32","auto"],default="auto")
    p.add_argument("--device",default="auto")
    p.add_argument("--cache-dir")
    p.add_argument("--scratch",action="store_true")
    p.add_argument("--test-mode",choices=["natural","balanced-real","suite"],default="balanced-real")
    p.add_argument("--bootstrap",type=int,default=0)
    a = p.parse_args()
    if "retfound" in a.archs and not a.scratch and not (a.retinal_weights and Path(a.retinal_weights).is_file()):
        p.error("Provide the local colour-fundus RETFound-MAE weights with --retinal-weights")
    if min(a.size,a.patch, a.vessel_patch)<32 or a.size%16 or a.canvas<max(a.size,a.patch,
                                                           a.vessel_patch if set(a.specialists)&{"beading","vessel"} else 0):
        p.error("Use size divisible by 16 and canvas at least as large as all active inputs")
    if min(a.batch,a.patch_batch,a.epochs,a.specialist_epochs,a.accumulate,a.last,a.patches_per_eye)<1 or a.workers<0:
        p.error("Invalid batch, epoch, accumulation, depth or worker settings")
    frame = read_manifest(a.manifest)
    rows = {k:annotation_rows(a.annotations,k,frame) for k in a.specialists}
    frame = reserve_fusion(frame,a.split_seed)
    reserved = frame[frame.split=="fusion"]
    for kind,subset in rows.items():
        held = subset.patient.isin(reserved.patient)|subset.path.isin(reserved.path)|subset.image.isin(reserved.image)
        rows[kind] = subset[~held]
        if set(rows[kind].split)!={"train","select"}:
            p.error(f"No independent training or selection patients left for {kind}")
    all_rows = pd.concat(rows.values())
    if any(all_rows.groupby(key).split.nunique().max()>1 for key in ("patient","path","image")):
        p.error("Annotation splits disagree across specialists")
    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()):
        p.error("Use a new or empty output directory")
    out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps(dict(options=vars(a),manifest=digest(a.manifest),
        annotations=digest(a.annotations),runtime=environment(device_for(a.device))),indent=2))
    a.manifest = str(out/"development.csv")
    frame.to_csv(a.manifest,index=False)
    winners = {}
    results = []
    for kind,subset in rows.items():
        for arch in getattr(a,kind+"_archs"):
            for tune in a.specialist_tunes:
                candidate = train_candidate(subset,kind,arch,tune,a,out/f"{kind}-{arch}-{tune}.pt")
                results.append(candidate)
                (out/"specialist_selection.json").write_text(json.dumps(results,indent=2))
                if kind not in winners or candidate["score"]>winners[kind]["score"]:
                    winners[kind] = candidate
    (out/"winners.json").write_text(json.dumps(winners,indent=2))
    common = ["--manifest",a.manifest,"--device",a.device,"--batch",a.batch,"--seed",a.seed,"--workers",a.workers]
    if a.cache_dir:
        common.extend(["--cache-dir",a.cache_dir])
    training = [*common,"--precision",a.precision,"--size",a.size,"--epochs",a.epochs,"--accumulate",a.accumulate]
    if a.scratch:
        training.append("--scratch")
    a.damage,a.quality = str(out/"damage.pt"),str(out/"quality.pt")
    for task in ("damage","quality"):
        module("dr","train",*training,"--task",task,"--out",getattr(a,task),
               *(["--corruption-size",a.canvas] if task=="damage" else []))
    profile = out/"conditioning.json"
    if "conditioned" in a.augmentation:
        module("dr.conditioning",*common,"--checkpoint",a.damage,"--out",profile,
               "--exposure-operator",a.exposure_operator,"--noise-operator",a.noise_operator,
               "--presence-threshold",a.presence_threshold)
    local = {}
    global_views = {}
    auxiliary_cache = {}
    for split in ("fusion","cal","fit","policy"):
        photos = make_views(frame,split,a)
        global_views[split] = GlobalViews(photos,a.size)
        local[split] = local_table(photos,[v["checkpoint"] for v in winners.values()],a)
        local[split].to_csv(out/f"{split}.local.csv",index=False)
    ranking = []
    for arch in a.archs:
        for policy in a.global_tunes:
            for augmentation in a.augmentation:
                for eligibility in a.grade_eligibility:
                    name = f"{arch}-{policy}-{augmentation}"
                    if eligibility != "good":
                        name += "-"+eligibility
                    path = out/name
                    path.mkdir()
                    checkpoint = path/"grader.pt"
                    extra = ["--robust","--corruption-size",a.canvas] if augmentation!="clean" else []
                    if augmentation=="conditioned":
                        extra.extend(["--condition-profile",profile,"--condition-checkpoint",a.damage])
                    if arch=="retfound" and a.retinal_weights:
                        extra.extend(["--retinal-weights",a.retinal_weights])
                    module("dr","train",*training,"--task","grade","--grade-eligibility",eligibility,"--arch",arch,"--tune",policy,"--last",a.last,
                           "--out",checkpoint,*extra)
                    a.graders = [str(checkpoint)]
                    ranking.extend(experiment(global_views,local,a,path,{k:v["sha256"] for k,v in winners.items()},auxiliary_cache))
    board = pd.DataFrame(ranking).sort_values(
        ["coverage_shortfall","missed_referable_rate","selective_risk","qwk","experiment","arm"],
        ascending=[True,True,True,False,True,True])
    board.to_csv(out/"policy_selection.csv", index=False)
    eligible = board.dropna(subset=["missed_referable_rate","selective_risk","qwk"])
    if eligible.empty:
        raise ValueError("No evaluable policy candidate. Check labeled grades and referable cases in policy validation.")
    winner = eligible.iloc[0]
    freeze_selection(out, out/winner.experiment/winner.arm, a.coverage)


if __name__=="__main__":
    main()
