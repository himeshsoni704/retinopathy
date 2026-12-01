"""Train shared biomarker masks and compare frozen-grader grading heads."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.decomposition import PCA
import torch

from .attention_cache import atomic_json, atomic_npz, checked_cache, read_cache, records_hash
from .data import read_manifest
from .ma_native import native_photo
from .prepare_independent import EYE
from .runtime import Profile, environment, precision
from .shared_biomarker import CHANNELS, GradingHead
from .biomarker_unet import ARCHITECTURES
from .shared_biomarker_data import annotations
from .shared_biomarker_eval import grader_outputs, grading_report, lesion_reports, native_outputs
from .shared_biomarker_train import atomic_save, restore, scores, train_head, train_segmenter
from .training import device_for, digest


def overlaps(external, known):
    for key in ("image", "path", "patient"):
        if set(external[key].str.casefold()) & set(known[key].str.casefold()):
            raise ValueError(f"Evaluation overlaps a development cohort by {key}")
    def eyepacs_ids(frame):
        ids = frame.image.map(lambda image: Path(str(image)).stem.casefold())
        return set(ids.str.extract(EYE,expand=False).dropna())
    if eyepacs_ids(external) & eyepacs_ids(known):
        raise ValueError("EyePACS patient stems overlap another cohort")


def stage(out, name):
    path = out/name
    path.mkdir(exist_ok=True)
    return path


def allowed_role(seg, dev):
    for key in ("image","path","patient"):
        mapped = seg[key].map(dev.set_index(key,drop=False).groupby(level=0).split.first())
        if (mapped.notna() & (mapped != seg.split)).any():
            raise ValueError(f"Mask development roles conflict with grade roles by {key}")


def features(rows, grader, model, opts, args, out, hashes):
    root = checked_cache(out, dict(**hashes, role=out.name, rows=records_hash(rows)))
    archive = root/"data.npz"
    if archive.exists():
        return read_cache(archive)
    device = device_for(args.device)
    # Keep at most one heavy model resident at a time.
    model.cpu()
    global_cache = root/"global.npz"
    if not global_cache.exists():
        grade, ref, frozen = grader_outputs(rows,grader,opts,device)
        atomic_npz(global_cache, global_grade=grade, global_ref=ref, global_embedding=frozen)
    model.to(device).eval()
    bio = []
    profile = Profile(device)
    for i,row in enumerate(rows.itertuples(index=False)):
        piece = root/f"patches-{i:06d}.npz"
        if not piece.exists():
            start = perf_counter()
            photo, _, _ = native_photo(row.path)
            vector,_ = native_outputs(model,photo,args,device)
            atomic_npz(piece, vector=vector, seconds=perf_counter()-start)
            print(f"{out.name} features: {i+1}/{len(rows)}",flush=True)
        bio.append(read_cache(piece)["vector"])
    atomic_json(root/"profile.json",dict(**profile.finish(),images=len(rows)))
    model.cpu()
    arrays = dict(**read_cache(global_cache),biomarker=np.stack(bio),id=rows.image.to_numpy(str))
    atomic_npz(archive,**arrays)
    return arrays


def design(data, pca, normalizers):
    raw = np.c_[pca.transform(data["global_embedding"]), data["global_grade"], data["global_ref"]]
    scale = lambda key,x: np.clip((x-normalizers[key][0])/normalizers[key][1],-8,8).astype(np.float32)
    return scale("global",raw),scale("bio",data["biomarker"])


def arm_features(pair, arm):
    global_x,bio = pair
    if arm=="global_mlp":
        bio = np.zeros_like(bio)
    elif arm=="biomarker_only":
        global_x = np.zeros_like(global_x)
    return np.concatenate((global_x,bio),axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study","annotations","test","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--extra-annotations",action="append",type=Path,default=[])
    p.add_argument("--extra-grading",action="append",type=Path,default=[],
                   help="Standard grade manifest. Only its train rows are used.")
    p.add_argument("--lesion-test",type=Path)
    p.add_argument("--architecture",choices=ARCHITECTURES,default="shared")
    p.add_argument("--pretrained",action="store_true")
    p.add_argument("--encoder-lr",type=float,default=3e-5)
    p.add_argument("--decoder-lr",type=float,default=3e-4)
    p.add_argument("--no-detail",action="store_true")
    p.add_argument("--save-epochs",type=int,default=0,help="Archive model every N epochs; 0 keeps best/latest only")
    p.add_argument("--selection-metric",choices=("lesion_froc","patch_ap"),default="lesion_froc")
    p.add_argument("--matching",choices=("max_cardinality_v2","legacy_greedy"),default="max_cardinality_v2")
    p.add_argument("--pooling",choices=("spatial_v2","legacy"),default="spatial_v2")
    p.add_argument("--cohort",choices=("historical","external"),default="historical")
    p.add_argument("--device",default="auto")
    p.add_argument("--precision",choices=("auto","fp16","bf16","fp32"),default="auto")
    p.add_argument("--green",choices=("green-clahe","green"),default="green-clahe")
    p.add_argument("--fit-splits",nargs="+",choices=("train","fusion"),default=["train","fusion"])
    for key,value in dict(seed=11,patch=128,stride=0,patches=20,batch=8,tile_batch=24,
                          workers=1,seg_epochs=60,head_epochs=80,patience=8,bootstrap=2000).items():
        p.add_argument("--"+key.replace("_","-"),type=int,default=value)
    args = p.parse_args()
    if (args.patch < 32 or args.patch % 4 or not 0 <= args.stride <= args.patch or
        min(args.patches,args.batch,args.tile_batch,args.seg_epochs,args.head_epochs,args.patience,args.bootstrap)<1
        or args.workers < 0 or args.save_epochs < 0
        or not np.isfinite([args.encoder_lr,args.decoder_lr]).all() or min(args.encoder_lr,args.decoder_lr)<=0):
        p.error("Invalid patch or counts")
    args.out = args.out.resolve()
    device = device_for(args.device)
    mode = precision(device,args.precision)
    dev_path = args.study/"development.csv"
    development = read_manifest(dev_path)
    test = read_manifest(args.test)
    if (test.empty or set(test.split)!={"external"} or (test.grade<0).any()
        or set(test.grade>=2)!={False,True}):
        raise ValueError("Expected a graded external manifest with both referral classes")
    fit_extra = [d[d.split == "train"] for d in map(read_manifest,args.extra_grading)]
    prior_candidates = [development]
    for extra in fit_extra:
        overlaps(extra,pd.concat(prior_candidates,ignore_index=True))
        prior_candidates.append(extra)
    prior = pd.concat(prior_candidates,ignore_index=True)
    seg = annotations([args.annotations,*args.extra_annotations])
    allowed_role(seg,prior)
    known = pd.concat([prior,seg],ignore_index=True)
    overlaps(test,known)
    test_masks = (annotations([args.lesion_test],("external","test"),default_split="external")
                  if args.lesion_test else None)
    if test_masks is not None:
        overlaps(test_masks,known)
    registered = known[["path","split"]].drop_duplicates().copy()
    fingerprints = {path:digest(path) for path in registered.path.unique()}
    registered["sha256"] = registered.path.map(fingerprints)
    if registered.groupby("sha256").split.nunique().max() > 1:
        raise ValueError("An exact image copy crosses development roles")
    previous = set(fingerprints.values())
    for held in (test,test_masks):
        if held is None:
            continue
        hashes = [digest(path) for path in held.path]
        if len(set(hashes))!=len(hashes) or previous.intersection(hashes):
            raise ValueError("Evaluation images contain exact duplicates or overlap training")
    selection = json.loads((args.study/"selection.json").read_text())
    for path,fingerprint in selection["files"].items():
        if digest(args.study/path)!=fingerprint:
            raise ValueError(f"Frozen study artifact changed: {path}")
    grader = (args.study/selection["arm"]).parent/"grader.pt"
    cfg = json.loads((args.study/"config.json").read_text())["options"]
    opts = argparse.Namespace(**cfg)
    opts.device,opts.batch,opts.workers = str(device),args.batch,args.workers
    sources = [dev_path,grader,args.study/"config.json",args.study/"selection.json",
               args.annotations,args.test,*args.extra_annotations,*args.extra_grading]
    if args.lesion_test:
        sources.append(args.lesion_test)
    config = {k:v for k,v in vars(args).items() if k!="out"}
    signature = dict(config=config, files={str(x.resolve()):digest(x) for x in sources},
                     code={x.name:digest(x) for x in sorted(Path(__file__).parent.glob("*.py"))},
                     segmentation=records_hash(seg,CHANNELS), grades=records_hash(prior),
                     test_images=records_hash(test),
                     lesion_test=records_hash(test_masks,CHANNELS) if test_masks is not None else None,
                     runtime=environment(device), resolved_precision=mode)
    checked_cache(args.out,signature)
    segment = stage(args.out,"segmenter")
    if not (segment/"complete.json").exists():
        info = train_segmenter(args,seg,device,segment,mode)
        info["parameters"] = sum(p.numel() for p in restore(segment/"best.pt",torch.device("cpu")).parameters())
        info["sha256"] = digest(segment/"best.pt")
        atomic_json(segment/"complete.json",info)
    seg_info = json.loads((segment/"complete.json").read_text())
    if digest(segment/"best.pt")!=seg_info["sha256"]:
        raise ValueError("Locked segmenter changed")
    model = restore(segment/"best.pt",torch.device("cpu"))
    cache = stage(args.out,"features")
    hashes = dict(segmenter=seg_info["sha256"],grader=digest(grader),pooling=args.pooling)
    fit = pd.concat([development[development.split.isin(args.fit_splits)],*fit_extra],ignore_index=True)
    groups = {"fit":fit,"select":development[development.split=="policy"],
              "calibration":development[development.split=="cal"],"test":test}
    groups = {k:v[v.grade>=0].sort_values("image").reset_index(drop=True) for k,v in groups.items()}
    for k in ("fit","select","calibration"):
        if groups[k].grade.nunique()<2 or set(groups[k].grade>=2)!={False,True}:
            raise ValueError(f"{k} needs at least two grades and both referral outcomes")
    collected = {k:features(rows,grader,model,opts,args,cache/k,hashes)
                 for k,rows in groups.items() if k!="test"}
    train=collected["fit"]
    pca=PCA(min(32,len(train["global_embedding"])-1,train["global_embedding"].shape[1]),svd_solver="full").fit(train["global_embedding"])
    raw=np.c_[pca.transform(train["global_embedding"]),train["global_grade"],train["global_ref"]]
    normalizers={k:(value.mean(0),value.std(0).clip(1e-5))
                 for k,value in (("global",raw),("bio",train["biomarker"]))}
    arms=("global_mlp","biomarker_only","global_and_biomarker")
    prepared={role:design(data,pca,normalizers) for role,data in collected.items()}
    outputs={}
    results=stage(args.out,"reports")
    frozen=stage(args.out,"heads")
    atomic_npz(frozen/"feature_transforms.npz",pca_mean=pca.mean_,pca_components=pca.components_,
               global_center=normalizers["global"][0],global_scale=normalizers["global"][1],
               bio_center=normalizers["bio"][0],bio_scale=normalizers["bio"][1])
    lock={}
    for name in arms:
        path=stage(frozen,name)
        if not (path/"complete.json").exists():
            report=train_head(args,*(groups[k].grade.to_numpy() for k in ("fit","select","calibration")),
                              *(arm_features(prepared[k],name) for k in ("fit","select","calibration")),
                              device,path)
            report["sha256"]=digest(path/"locked.pt")
            atomic_json(path/"complete.json",report)
        lock[name]=json.loads((path/"complete.json").read_text())["sha256"]
        if digest(path/"locked.pt")!=lock[name]:
            raise ValueError(f"Locked grading head changed: {name}")
    atomic_json(frozen/"locked.json",{"heads":lock,"transforms":digest(frozen/"feature_transforms.npz")})
    standalone = frozen/"biomarker_grader.pt"
    if not standalone.exists():
        head = torch.load(frozen/"biomarker_only"/"locked.pt",map_location="cpu",weights_only=True)
        atomic_save(dict(segmenter=model.state_dict(), architecture=args.architecture, detail=not args.no_detail, head=head["model"], temperatures=head["temperatures"],
                         center=torch.from_numpy(normalizers["bio"][0]),
                         scale=torch.from_numpy(normalizers["bio"][1]), global_width=raw.shape[1],
                         options={k:getattr(args,k) for k in ("green","patch","stride","tile_batch","pooling")}),
                    standalone)
    final_data=features(groups["test"],grader,model,opts,args,cache/"test",hashes)
    outputs["frozen_grader"]=(final_data["global_grade"],final_data["global_ref"])
    for name in arms:
        x=arm_features(design(final_data,pca,normalizers),name)
        head=GradingHead(x.shape[1]).to(device)
        state=torch.load(frozen/name/"locked.pt",map_location="cpu",weights_only=True)
        head.load_state_dict(state["model"])
        grade,ref=scores(head,x,device)
        t_grade,t_ref=state["temperatures"]
        outputs[name]=(softmax(grade.numpy()/t_grade,axis=1),expit(ref.numpy()/t_ref))
    table=grading_report(groups["test"],outputs,args,results)
    print(table[["arm","qwk","ref_auroc","missed","false_referrals"]].to_string(index=False),flush=True)
    if test_masks is not None and not (results/"lesion_complete.json").exists():
        model.to(device)
        lesion_reports(model,seg[seg.split=="select"],test_masks,args,device,results)
        atomic_json(results/"lesion_complete.json",dict(images=len(test_masks)))
    atomic_json(results/"summary.json",dict(cohort=args.cohort,seed=args.seed,
                images=len(groups["test"]),roles={k:len(v) for k,v in groups.items()},
                primary="global_and_biomarker vs global_mlp",reference="frozen_grader",
                grader_sha256=hashes["grader"],segmenter_sha256=hashes["segmenter"], standalone_sha256=digest(standalone)))


if __name__ == "__main__":
    main()
