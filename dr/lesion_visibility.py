"""Fit paired lesion detectability and compare fixed-grader deferral on original photos."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from torch import inference_mode, load

from .biomarker_fusion import GlobalViews, split_policy
from .data import Photos, read_manifest
from .evaluation import metrics
from .features import D, Q, U, collect
from .images import FAMILY_OF, degrade, seed_for
from .networks import restore
from .policy import errors, fit_one
from .specialists import CHANNELS, Specialist, annotation_rows, canonical, heatmaps, tensor
from .training import device_for, digest


def matched_components(score, target, threshold):
    """Return IDs of annotated lesions matched one-to-one to predicted components."""
    truth, _ = ndimage.label(target)
    predicted, _ = ndimage.label(score >= threshold)
    overlap = (truth > 0) & (predicted > 0)
    pairs, counts = np.unique(np.column_stack((truth[overlap], predicted[overlap])),
                              axis=0, return_counts=True)
    matched, used = set(), set()
    for i in np.argsort(-counts, kind="stable"):
        lesion, detection = pairs[i]
        if lesion not in matched and detection not in used:
            matched.add(lesion)
            used.add(detection)
    return matched


@inference_mode()
def damage_features(image, model, size, device):
    x = tensor(image.resize((size, size), Image.Resampling.LANCZOS))
    presence, severity = model(x.unsqueeze(0).to(device))
    return (presence.float().sigmoid()*severity.float().sigmoid()).cpu().numpy()[0]


def paired_lesions(annotations, frame, specialists, net, opts, device, recipes, threshold):
    records = []
    # These photos were excluded from specialist gradient updates. Their clean
    # labels were available for specialist checkpoint selection.
    for kind, path in specialists.items():
        ck = load(path, map_location="cpu", weights_only=True)
        if ck["kind"] != kind or ck["canvas"] != opts.canvas:
            raise ValueError(f"Specialist identity or canvas mismatch: {path}")
        model = Specialist(kind, ck["arch"]).to(device).eval()
        model.load_state_dict(ck["state"])
        rows = annotation_rows(annotations, kind, frame)
        rows = rows.loc[rows.split=="select"]
        for row in rows.itertuples(index=False):
            image, masks = canonical(pd.Series(row._asdict()), kind, opts.canvas)
            clean = heatmaps(model, image, ck["patch"], opts.patch_batch, device)
            if kind=="vessel":
                reference = [mask & (score>=threshold) for score,mask in zip(clean,masks)]
                counts = [int(np.count_nonzero(mask)) for mask in masks]
            else:
                reference = [matched_components(score,mask,threshold) for score,mask in zip(clean,masks)]
                counts = [ndimage.label(mask)[1] for mask in masks]
            for op, level in recipes:
                view = image if level==0 else degrade(image, op, level, np.random.default_rng(
                    seed_for(opts.seed, row.image, op, level)))
                maps = clean if level==0 else heatmaps(model, view, ck["patch"], opts.patch_batch, device)
                signals = dict(zip(D, damage_features(view, net, opts.size, device)))
                for channel, mask, score, before, count in zip(CHANNELS[kind],masks,maps,reference,counts):
                    if not count:
                        continue
                    if kind=="vessel":
                        after = mask & (score>=threshold)
                        detected, clean_detected, lost = (int(np.count_nonzero(v))
                                                         for v in (after,before,before & ~after))
                        unit = "vessel_pixel"
                    else:
                        after = before if level==0 else matched_components(score,mask,threshold)
                        detected, clean_detected, lost = len(after),len(before),len(before-after)
                        unit = "lesion_component"
                    records.append(dict(image=row.image,patient=row.patient,lesion=channel,unit=unit,
                        operator=op,level=level,annotated=count,detected=detected,
                        clean_detected=clean_detected,lost=lost,**signals))
        print(f"Paired lesion evaluation complete for {kind}", flush=True)
        del model
    return pd.DataFrame(records)


def fit_detectability(pairs):
    models = {}
    for channel, table in pairs.groupby("lesion"):
        # Fit binomial counts by sharing each image's mass over its lesions.
        # This gives a crowded image the same total weight as any other image.
        success = table.detected.to_numpy()/table.annotated.to_numpy()
        if success.sum()==0 or success.sum()==len(table):
            models[channel] = float(success.mean())
            continue
        x = np.concatenate([table[D].to_numpy()]*2)
        y = np.repeat([1,0],len(table))
        weight = np.concatenate([success,1-success])
        models[channel] = LogisticRegression(max_iter=1000).fit(x,y,sample_weight=weight)
    return models


def visibility_features(table, models):
    updated = table.copy()
    for channel, model in models.items():
        updated[f"visibility_{channel}"] = (model if isinstance(model,float) else
                                           model.predict_proba(table[D].to_numpy())[:,1])
    return updated


def accept_order(risk, coverage):
    """Match the number of accepted images with stable image-order tie breaking."""
    k = int(np.floor(coverage*len(risk)+.5))
    accepted = np.zeros(len(risk), dtype=bool)
    accepted[np.argsort(risk,kind="stable")[:k]] = True
    return accepted


OUTCOMES = ("selective_risk", "missed_referable_rate", "coverage_all")


def compare(test, risks, thresholds, coverage, bootstrap, seed):
    def estimate(t, values, mode):
        return [metrics(t,accept_order(s,coverage) if mode=="matched" else s<=thresholds[name],
                        "grade") for name,s in zip(risks,values)]
    names = list(risks)
    values = list(risks.values())
    groups = list(test.groupby("patient",sort=False).indices.values())
    rng = np.random.default_rng(seed)
    rows = []
    for mode in ("matched","fixed"):
        point = estimate(test,values,mode)
        samples = []
        for _ in range(bootstrap):
            ids = np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
            samples.append(estimate(test.iloc[ids],[v[ids] for v in values],mode))
        for i,name in enumerate(names):
            for key in OUTCOMES:
                x = np.array([sample[i][key] for sample in samples])
                finite = x[np.isfinite(x)]
                lo,hi = np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
                rows.append(dict(mode=mode,method=name,metric=key,baseline="",value=point[i][key],
                                 ci_low=lo,ci_high=hi,patients=len(groups),images=len(test),
                                 valid_bootstraps=len(finite)))
                if i and key!="coverage_all":
                    for j in range(i):
                        delta = x-np.array([sample[j][key] for sample in samples])
                        finite = delta[np.isfinite(delta)]
                        lo,hi = np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
                        rows.append(dict(mode=mode,method=name,metric=key,baseline=names[j],
                            value=point[i][key]-point[j][key],ci_low=lo,ci_high=hi,patients=len(groups),
                            images=len(test),valid_bootstraps=len(finite)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--annotations",type=Path,help="Defaults to RUN/specialists.csv")
    parser.add_argument("--grader",type=Path,help="Fixed grader checkpoint. Defaults to the run's selected backbone.")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--device")
    parser.add_argument("--operators",nargs="+",choices=FAMILY_OF,default=["defocus","dark","contrast","haze"])
    parser.add_argument("--levels",nargs="+",type=int,choices=range(1,6),default=[2,5])
    parser.add_argument("--bootstrap",type=int,default=1000)
    parser.add_argument("--threshold",type=float,default=.5)
    parser.add_argument("--coverage",type=float,default=.9)
    args = parser.parse_args()
    if not 0<args.threshold<1 or not 0<args.coverage<=1 or args.bootstrap<1:
        parser.error("Use a positive bootstrap count and valid threshold and coverage")
    root = args.run.resolve()
    out = (args.out or root/"lesion_visibility").resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    frozen = json.loads((root/"selection.json").read_text())
    for name,expected in frozen["files"].items():
        if digest(root/name)!=expected:
            raise ValueError(f"Frozen pilot artifact changed: {name}")
    opts = SimpleNamespace(**json.loads((root/"config.json").read_text())["options"])
    if args.device:
        opts.device = args.device
    device = device_for(opts.device)
    opts.device = str(device)
    opts.graders = [args.grader or (root/frozen["arm"]).parent/"grader.pt"]
    opts.quality,opts.damage = root/"quality.pt",root/"damage.pt"
    manifest = root/"development.csv"
    frame = read_manifest(manifest)
    annotations = (args.annotations or root/"specialists.csv").resolve()
    winners = json.loads((root/"winners.json").read_text())
    specialists = {k:root/Path(row["checkpoint"]).name for k,row in winners.items() if k in ("red","bright","vessel")}
    if not {"red","bright"} <= set(specialists):
        raise ValueError("A completed run with red and bright specialist winners is required")
    for k,path in specialists.items():
        if digest(path)!=winners[k]["sha256"]:
            raise ValueError(f"Specialist checkpoint changed: {path}")
    annotated = pd.read_csv(annotations,dtype=str,keep_default_na=False)
    evaluation = frame[frame.split.isin(["fit","policy","test"])]
    for key in ("patient","image","path"):
        v = annotated[key]
        if key=="path":
            v = v.map(lambda p: str((annotations.parent/p).resolve()) if p else "")
        if set(v)&set(evaluation[key]):
            raise ValueError(f"Specialist annotations overlap reliability fitting or evaluation by {key}")
    net,meta = restore(opts.damage,device)
    if meta["task"]!="damage" or meta["run_id"]!=digest(manifest) or meta["size"]!=opts.size:
        raise ValueError("Damage checkpoint differs from the pilot manifest or resolution")
    # Extract using the same FP32 scores on synthetic pairs and natural photographs.
    # The grader checkpoint and ordinal scores are fixed across all deferral arms.
    opts.precision = "fp32"
    recipes = [("original",0),*dict.fromkeys((op,level) for op in args.operators for level in args.levels)]
    pairs = paired_lesions(annotations,frame,specialists,net,opts,device,recipes,args.threshold)
    del net
    if pairs.empty or set(pairs.lesion)!={channel for k in specialists for channel in CHANNELS[k]}:
        raise ValueError("Registered selection masks must contain every studied lesion type")
    models = fit_detectability(pairs)
    tables = {}
    for split in ("fit","policy","test"):
        subset = frame.loc[(frame.split==split)&(frame.grade>=0)]
        if split=="test":
            subset = subset.loc[subset.quality.isin([1,2])]
        if subset.empty:
            raise ValueError(f"No eligible original photos for {split}")
        photos = Photos(subset,opts.canvas,opts.view_seed,"natural")
        table,meta = collect(GlobalViews(photos,opts.size),opts)
        tables[split] = visibility_features(table,models).sort_values("image").reset_index(drop=True)
    fit = tables["fit"]
    policy,_ = split_policy(tables["policy"],opts.split_seed)
    test = tables["test"]
    visibility = [f"visibility_{name}" for name in models]
    columns = {"confidence":U, "confidence_quality":U+Q,
               "confidence_quality_visibility":U+Q+visibility,
               "confidence_quality_raw_damage":U+Q+D}
    checkers = {name:fit_one(fit,cols,errors(fit,"grade"),False,opts.seed)
                for name,cols in columns.items()}
    thresholds = {name:float(np.quantile(model.predict_proba(policy[columns[name]])[:,1],
                                        args.coverage,method="inverted_cdf"))
                  for name,model in checkers.items()}
    risks = {name:model.predict_proba(test[columns[name]])[:,1] for name,model in checkers.items()}
    results = compare(test,risks,thresholds,args.coverage,args.bootstrap,opts.seed)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/"results"
        stage.mkdir()
        pairs.to_csv(stage/"paired_lesions.csv",index=False)
        pairs.groupby(["lesion","unit","operator","level"]).agg(
            annotated=("annotated","sum"),detected=("detected","sum"),
            clean_detected=("clean_detected","sum"),lost=("lost","sum")).reset_index().to_csv(
                stage/"lesion_breakdown.csv",index=False)
        test.assign(**{f"risk_{k}":v for k,v in risks.items()}).to_csv(stage/"heldout_scores.csv",index=False)
        pd.DataFrame(results).to_csv(stage/"deferral_comparison.csv",index=False)
        joblib.dump(dict(detectability=models,checkers=checkers,columns=columns,thresholds=thresholds),
                    stage/"models.joblib")
        (stage/"settings.json").write_text(json.dumps(dict(grader=str(opts.graders[0]),
            grader_sha256=digest(opts.graders[0]), annotations_sha256=digest(annotations),
            recipes=recipes, threshold=args.threshold, coverage=args.coverage,
            bootstrap=args.bootstrap, specialists={k:digest(v) for k,v in specialists.items()},
            quality_mapping="Natural held-out rows with quality 1 or 2; known reference grade only.",
            confidence_intervals="Paired patient bootstrap with fixed models."),indent=2))
        stage.rename(out)
    print(f"Wrote visibility experiment to {out}")


if __name__=="__main__":
    main()
