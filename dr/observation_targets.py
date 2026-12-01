"""Create all-lesion detection targets from a frozen segmenter, including clean misses."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import ndimage

from .attention_cache import atomic_json, checked_cache, records_hash
from .data import read_manifest
from .ma_native import native_photo
from .missing_evidence import QUALITY_FEATURES
from .shared_biomarker import CHANNELS
from .shared_biomarker_data import annotations
from .shared_biomarker_eval import grader_outputs, native_outputs, native_lesion_counts
from .shared_biomarker_train import restore
from .training import device_for, digest


def quality_features(image):
    rgb = np.asarray(image)
    field = rgb.max(2)>12
    if not field.any():
        raise ValueError("Empty retinal field")
    green = rgb[:,:,1].astype(np.float32)/255
    lap = ndimage.laplace(green)
    gy,gx = np.gradient(green)
    return dict(zip(QUALITY_FEATURES,(float(green[field].mean()),float(green[field].std()),
        float(np.log1p(lap[field].var())),float(np.hypot(gx,gy)[field].mean()),float(field.mean()))))


def render(photo, variant):
    if variant=="clean":
        return photo
    if variant.startswith("blur"):
        return photo.filter(ImageFilter.GaussianBlur(float(variant[4:])))
    if variant.startswith("jpeg"):
        buffer = BytesIO()
        photo.save(buffer,format="JPEG",quality=int(variant[4:]))
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")
    raise ValueError(f"Unsupported intervention: {variant}")


def generate(run, audit, out, device_name="auto", seed=11, grade_manifest=None):
    run,audit,out = map(Path,(run,audit,out))
    provenance = json.loads((run/"provenance.json").read_text())
    config = provenance["config"]
    source = annotations([config["annotations"],*config.get("extra_annotations",[])])
    if records_hash(source,CHANNELS)!=provenance["segmentation"]:
        raise ValueError("Source development annotations changed")
    selection = source[source.split=="select"].sort_values("image").copy()
    patients = np.array(sorted(selection.patient.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    external = (annotations([config["lesion_test"]],("external","test"),"external")
                if config.get("lesion_test") else None)
    if len(patients)<(2 if external is not None else 3):
        raise ValueError("Insufficient selection patients to separate observation fit/cal/test")
    ncal = max(1,len(patients)//4)
    roles = {p:"fit" for p in patients}
    roles.update({p:"cal" for p in patients[:ncal]})
    if external is None:
        roles.update({p:"test" for p in patients[ncal:2*ncal]})
    selection["split"] = selection.patient.map(roles)
    rows = selection
    if external is not None:
        for key in ("patient","image","path"):
            if set(external[key])&set(source[key]):
                raise ValueError(f"External annotation overlap by {key}")
        if {digest(p) for p in external.path}&{digest(p) for p in source.path}:
            raise ValueError("External image bytes overlap detector development")
        external = external.copy()
        external["split"] = "test"
        rows = pd.concat([rows,external],ignore_index=True)
    complete = json.loads((audit/"complete.json").read_text())
    if digest(audit/"selected.pt")!=complete["selected_sha256"]:
        raise ValueError("Audited segmenter changed")
    thresholds = pd.read_csv(audit/"locked_thresholds.csv")
    cuts = thresholds[thresholds.fp_budget==1].set_index("lesion").threshold.to_dict()
    variants = ("clean","blur1.5","blur3","jpeg60","jpeg30")
    study = Path(config["study"])
    grade_files = [study/"development.csv",Path(config["test"])]
    if grade_manifest:
        grade_files.append(Path(grade_manifest))
    selected = json.loads((study/"selection.json").read_text())
    for path,expected in selected["files"].items():
        if digest(study/path)!=expected:
            raise ValueError(f"Frozen grading artifact changed: {path}")
    grader = (study/selected["arm"]).parent/"grader.pt"
    locked_files = [*grade_files,study/"config.json",study/"selection.json",grader]
    signature = dict(source=str(run.resolve()),source_provenance=digest(run/"provenance.json"),checkpoint=digest(audit/"selected.pt"),
        thresholds=digest(audit/"locked_thresholds.csv"),rows=records_hash(rows,CHANNELS),seed=seed,
        grades={str(p.resolve()):digest(p) for p in locked_files},
        code={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")})
    checked_cache(out,signature)
    if (out/"complete.json").exists():
        return out/"observations.csv"
    device = device_for(device_name)
    options = argparse.Namespace(**config)
    options.pooling = "legacy"
    model = restore(audit/"selected.pt",device)
    records = []
    for i,row in enumerate(rows.itertuples(index=False)):
        cache = out/f"eye-{i:06d}.csv"
        if cache.exists():
            records.extend(pd.read_csv(cache,dtype={"image":str,"patient":str}).to_dict("records"))
            continue
        photo,size,box = native_photo(row.path)
        eye = []
        for variant in variants:
            view = render(photo,variant)
            _,maps = native_outputs(model,view,options,device,masks=True)
            features = quality_features(view)
            for k,lesion in enumerate(CHANNELS[:4]):
                mask = getattr(row,lesion)
                if not mask or lesion not in cuts:
                    continue
                counts,_ = native_lesion_counts(maps[k],mask,size,box,
                    cuts=[cuts[lesion]],matching="max_cardinality_v2")
                tp,fp,n = map(int,counts[0])
                eye.append(dict(patient=row.patient,image=row.image,path=row.path,split=row.split,
                    variant=variant,lesion=lesion,annotated=n,detected=tp,false_positives=fp,
                    observed=tp+fp,**features))
        pd.DataFrame(eye).to_csv(cache.with_suffix(".partial"),index=False)
        cache.with_suffix(".partial").replace(cache)
        records.extend(eye)
        print(f"All-lesion observation targets: {row.image}",flush=True)
    model.cpu()
    table = pd.DataFrame(records)
    table.to_csv(out/"observations.csv",index=False)
    # Optional natural-image oracle/risk dataset, with verified mask/grade intersection.
    grade_tables = [read_manifest(p) for p in grade_files]
    grades = pd.concat(grade_tables,ignore_index=True)
    for path,same in grades.groupby("path"):
        if same.grade.nunique()>1 or same.patient.nunique()>1:
            raise ValueError(f"Inconsistent grade/patient ledger for {path}")
    grades = grades.drop_duplicates("path").set_index("path")
    labelled = []
    for row in rows.itertuples(index=False):
        if row.path in grades.index and grades.loc[row.path,"grade"]>=0:
            item = grades.loc[row.path]
            if str(item.patient)!=row.patient or str(item.image)!=row.image:
                raise ValueError(f"Mask/grade identifiers disagree for {row.path}")
            labelled.append(dict(image=row.image,patient=row.patient,path=row.path,split=row.split,
                                 grade=int(item.grade),quality=int(item.quality)))
    risk_status = "unavailable: no verified mask/grade overlap"
    if labelled:
        labelled = pd.DataFrame(labelled)
        original = grade_tables[0]
        trained = original[original.split=="train"]
        for key in ("patient","image","path"):
            if set(labelled[key])&set(trained[key]):
                raise ValueError("Oracle/risk rows overlap frozen-grader training patients/images")
        opts = argparse.Namespace(**json.loads((study/"config.json").read_text())["options"])
        opts.batch,opts.workers,opts.device = config["batch"],config["workers"],str(device)
        probs,ref,_ = grader_outputs(labelled,grader,opts,device)
        for k in range(5):
            labelled[f"global_p{k}"] = probs[:,k]
        labelled["global_ref"] = ref
        labelled.to_csv(out/"natural_grades.csv",index=False)
        risk_status = "available; eligibility still checked by risk experiment"
    atomic_json(out/"complete.json",dict(status="complete",images=len(rows),observations=len(table),
        test_cohort="external" if external is not None else "development_subset",
        detector_selection_reused=True,risk_status=risk_status,
        limitation="Exploratory image-level pilot; fit/cal use detector-selection eyes. Synthetic variants are not natural paired images."))
    return out/"observations.csv"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","audit","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--grade-manifest",type=Path)
    p.add_argument("--device",default="auto")
    p.add_argument("--seed",type=int,default=11)
    a=p.parse_args()
    generate(a.run,a.audit,a.out,a.device,a.seed,a.grade_manifest)
