"""Sequential, resumable metric/observability audit and matched three-arm U-Net study."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from .attention_cache import atomic_json, checked_cache
from .training import digest


def invoke(module, arguments, log):
    command = [sys.executable,"-u","-m",module,*map(str,arguments)]
    print("Starting:"," ".join(command),flush=True)
    with log.open("a") as output:
        result = subprocess.run(command,stdout=output,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{module} exited {result.returncode}; inspect {log}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--seeds",nargs="+",type=int,default=[11,22,33])
    p.add_argument("--seg-epochs",type=int,default=60)
    p.add_argument("--head-epochs",type=int,default=80)
    p.add_argument("--patch",type=int,default=256)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--tile-batch",type=int,default=4)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--no-pretrained",action="store_true")
    p.add_argument("--grade-manifest",type=Path)
    p.add_argument("--only",choices=("both","audit","unet"),default="both")
    a=p.parse_args()
    if (min(a.seg_epochs,a.head_epochs,a.batch,a.tile_batch,a.bootstrap)<1 or a.workers<0
        or a.patch<32 or a.patch%32 or len(a.seeds)!=len(set(a.seeds))):
        p.error("Use positive counts, unique seeds and a patch divisible by 32")
    a.source_run,a.out = a.source_run.resolve(),a.out.resolve()
    source = a.source_run/"provenance.json"
    cfg = json.loads(source.read_text())["config"]
    for name in ("study","annotations","test"):
        if not Path(cfg[name]).exists():
            raise FileNotFoundError(f"Original {name} path is unavailable: {cfg[name]}")
    signature = dict(options=vars(a),source=digest(source),
        code={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")})
    checked_cache(a.out,signature)
    status = {}
    if a.only in ("both","audit"):
        invoke("dr.biomarker_metric_audit",["--run",a.source_run,"--out",a.out/"metric_audit","--device",a.device],a.out/"metric_audit.log")
        target_args = ["--run",a.source_run,"--audit",a.out/"metric_audit","--out",a.out/"targets","--device",a.device,"--seed",a.seeds[0]]
        if a.grade_manifest:
            target_args += ["--grade-manifest",a.grade_manifest]
        # Very small development cohorts cannot support even a separate q calibration set.
        from .shared_biomarker_data import annotations
        data = annotations([cfg["annotations"],*cfg.get("extra_annotations",[])])
        needed = 2 if cfg.get("lesion_test") else 3
        if data[data.split=="select"].patient.nunique()<needed:
            status["observability"] = "requires_data: insufficient selection patients for disjoint roles"
        else:
            invoke("dr.observation_targets",target_args,a.out/"observation_targets.log")
            table = pd.read_csv(a.out/"targets"/"observations.csv")
            positive_fit = table[table.split=="fit"].groupby("lesion").annotated.sum()
            if set(table.lesion)-set(positive_fit[positive_fit>0].index):
                status["observability"] = "requires_data: at least one lesion type has no positive fit supervision"
            else:
                invoke("dr.observation_study",["--table",a.out/"targets"/"observations.csv","--out",a.out/"observation"],a.out/"observation_fit.log")
                invoke("dr.evidence_risk",["--targets",a.out/"targets","--observation",a.out/"observation","--out",a.out/"risk",
                    "--seed",a.seeds[0],"--bootstrap",a.bootstrap],a.out/"evidence_risk.log")
                risk_status = a.out/"risk"/"complete.json"
                if not risk_status.exists():
                    risk_status = a.out/"risk"/"status.json"
                status["observability"] = "complete image-level detector pilot"
                status["risk"] = json.loads(risk_status.read_text())
        atomic_json(a.out/"audit_status.json",status)
    if a.only in ("both","unet"):
        common = []
        for name in ("study","annotations","test"):
            common += ["--"+name,cfg[name]]
        for name in ("extra_annotations","extra_grading"):
            for path in cfg.get(name,[]):
                common += ["--"+name.replace("_","-"),path]
        if cfg.get("lesion_test"):
            common += ["--lesion-test",cfg["lesion_test"]]
        common += ["--cohort",cfg.get("cohort","historical"),"--green",cfg.get("green","green-clahe"),
            "--fit-splits",*cfg.get("fit_splits",["train","fusion"]),
            "--device",a.device,"--precision","fp32","--patch",a.patch,"--stride",a.patch*3//4,
            "--patches",cfg.get("patches",20),"--batch",a.batch,"--tile-batch",a.tile_batch,
            "--workers",a.workers,"--seg-epochs",a.seg_epochs,"--head-epochs",a.head_epochs,
            "--patience",cfg.get("patience",8),"--bootstrap",a.bootstrap,
            "--selection-metric","lesion_froc","--matching","max_cardinality_v2","--pooling","spatial_v2"]
        if not a.no_pretrained:
            common += ["--pretrained"]
        grading,lesions = [],[]
        for seed in a.seeds:
            for architecture in ("unet_plain","unet_scse","unet_gated"):
                destination = a.out/f"{architecture}-s{seed}"
                invoke("dr.shared_biomarker_study",common+["--seed",seed,"--architecture",architecture,"--out",destination],
                       a.out/f"{architecture}-s{seed}.log")
                grading.append(pd.read_csv(destination/"reports"/"grading.csv").assign(architecture=architecture,seed=seed))
                lesion_file = destination/"reports"/"lesion_operating.csv"
                if lesion_file.exists():
                    lesions.append(pd.read_csv(lesion_file).assign(architecture=architecture,seed=seed))
                pd.concat(grading).to_csv(a.out/"unet_grading_comparison.csv",index=False)
                if lesions:
                    pd.concat(lesions).to_csv(a.out/"unet_lesion_comparison.csv",index=False)
        status["unet"] = "complete"
    atomic_json(a.out/"suite_status.json",dict(status="finished",stages=status,
        note="requires_data stages are incomplete, not successful negative experiments"))
    print(json.dumps(status,indent=2),flush=True)


if __name__=="__main__":
    main()
