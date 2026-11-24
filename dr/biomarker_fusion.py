"""Aligned local evidence, whole-image features, calibration and learned fusion."""
from itertools import combinations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Photos
from .features import collect, entropy, PROBS
from .policy import fit, scores
from .evaluation import evaluate, classifier_summary, metrics
from .specialists import CHANNELS, Specialist, heatmaps, tensor
from .training import device_for, digest, temperature
from .runtime import Profile


class GlobalViews(torch.utils.data.Dataset):
    def __init__(self, photos, size):
        self.photos, self.size = photos,size

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, index):
        im,row = self.photos.view(index)
        row["x"] = tensor(im.resize((self.size,self.size),Image.Resampling.LANCZOS))
        return row


def evidence(image, maps, kind):
    field = np.asarray(image).max(-1)>12
    result = {}
    if kind=="vessel":
        inside = (maps[0]>=.5)&field
        distance = ndimage.distance_transform_edt(inside)
        ridge = inside & (distance==ndimage.maximum_filter(distance,size=3))
    grey = np.asarray(image.convert("L"),dtype=float)
    for i,(ys,xs) in enumerate([(y,x) for y in np.array_split(np.arange(image.height),2)
                                     for x in np.array_split(np.arange(image.width),2)]):
        region = np.ix_(ys,xs)
        valid = field[region]
        prefix = f"bio_{kind}_q{i}"
        result[prefix+"_field_fraction"] = valid.mean()
        # Measured local contrast is a visibility proxy, never a clinical visibility label.
        result[prefix+"_contrast"] = grey[region][valid].std()/255 if valid.any() else 0.
        if kind=="vessel":
            radii = distance[region][ridge[region]]
            result[prefix+"_ridge_diameter_px"] = float(2*np.median(radii)) if len(radii) else 0.
        for name,score in zip(CHANNELS[kind],maps):
            pixels = score[region][valid]
            result[f"{prefix}_{name}_peak"] = pixels.max() if len(pixels) else 0.
            result[f"{prefix}_{name}_area"] = (pixels>=.5).mean() if len(pixels) else 0.
    return result


def local_table(photos, checkpoints, args, map_dir=None):
    tables = []
    device = device_for(args.device)
    for ck in checkpoints:
        state = torch.load(ck,map_location="cpu",weights_only=True)
        kind = state["kind"]
        if photos.size != state["canvas"]:
            raise ValueError("Specialist canvas mismatch")
        model = Specialist(kind,state["arch"])
        model.load_state_dict(state.pop("state"))
        model.eval().to(device)
        rows = []
        for i in range(len(photos)):
            im,row = photos.view(i)
            maps = heatmaps(model,im,state["patch"],args.patch_batch,device)
            if map_dir is not None:
                np.savez_compressed(map_dir/f"{kind}-{i}.npz", probabilities=maps,
                                    channels=CHANNELS[kind], image=row["image"], variant=row["variant"])
            rows.append(dict(image=row["image"],variant=row["variant"],**evidence(im,maps,kind)))
        tables.append(pd.DataFrame(rows).set_index(["image","variant"],verify_integrity=True))
        del model
    return pd.concat(tables,axis=1,verify_integrity=True).reset_index()


def make_views(frame, split, args):
    mode = args.test_mode if split=="test" else "balanced-real"
    return Photos(frame[frame.split==split],args.canvas,args.view_seed,mode,cache_dir=args.cache_dir)


def fusion_inputs(table, embeddings, bundle):
    global_features = bundle["pca"].transform(embeddings)
    return np.column_stack([global_features,table[PROBS+["ref_probability"]+bundle["columns"]]])


def fit_fusion(table, z, cal, cal_z, cols, seed):
    known = table.grade.to_numpy()>=0
    y = table.grade.to_numpy()[known]
    if set(y)!=set(range(5)):
        raise ValueError("Fusion training split requires all five grades")
    bundle = dict(columns=cols,pca=PCA(n_components=min(32,len(y)-1,z.shape[1]),random_state=seed).fit(z[known]))
    x = fusion_inputs(table,z,bundle)[known]
    def classifier(target):
        return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(x,target)
    bundle["grade"],bundle["ref"] = classifier(y),classifier(y>=2)
    known = cal.grade.to_numpy()>=0
    labels = torch.as_tensor(cal.grade.to_numpy()[known])
    if not len(labels):
        raise ValueError("No calibration labels")
    x = fusion_inputs(cal,cal_z,bundle)[known]
    bundle["temperatures"] = [temperature(torch.tensor(bundle["grade"].decision_function(x)),labels),
                              temperature(torch.tensor(bundle["ref"].decision_function(x)),labels>=2,True)]
    return bundle


def apply_fusion(table,z,bundle):
    x = fusion_inputs(table,z,bundle)
    result = table.drop(columns=[c for c in table if c.startswith("bio_") and c not in bundle["columns"]]).copy()
    tg,tr = bundle["temperatures"]
    p = torch.tensor(bundle["grade"].decision_function(x)/tg).softmax(-1).numpy()
    result["bio_global_disagreement"] = .5*np.abs(p-table[PROBS].to_numpy()).sum(1)
    result[PROBS] = p
    result["prediction"] = p.argmax(1)
    result["ref_probability"] = torch.tensor(bundle["ref"].decision_function(x)/tr).sigmoid().numpy()
    result["unc_max"],result["unc_entropy"] = 1-p.max(1),entropy(p)
    return result


def ablations(kinds):
    yield "global",()
    yield "global_fusion_control",()
    for n in range(1,len(kinds)+1):
        for subset in combinations(kinds,n):
            yield "+".join(subset),subset


def experiment(frame, local, args, path, identities):
    from argparse import Namespace
    tables,zs = {},{}
    profile = Profile(device_for(args.device))
    for split,local_features in local.items():
        views = make_views(frame,split,args)
        pooled = []
        table,meta = collect(GlobalViews(views,args.size),args,pooled)
        keys = ["image","variant"]
        if not table[keys].equals(local_features[keys]):
            raise ValueError("Global and local views differ in identity or order")
        tables[split] = table.merge(local_features,on=keys,validate="one_to_one",sort=False)
        zs[split] = np.concatenate(pooled)
        np.save(path/f"{split}.embeddings.npy",zs[split])
        tables[split].to_csv(path/f"{split}.inputs.csv",index=False)
    (path/"extraction.json").write_text(json.dumps(profile.finish(),indent=2))
    ranking = []
    for name,kinds in ablations(list(identities)):
        arm = path/name
        arm.mkdir()
        cols = [c for c in tables["fusion"] if any(c.startswith("bio_"+k+"_") for k in kinds)]
        fusion = None
        arm_meta = dict(meta)
        if name!="global":
            fusion = fit_fusion(tables["fusion"],zs["fusion"],tables["cal"],zs["cal"],cols,args.seed)
            joblib.dump(fusion,arm/"fusion.joblib")
            arm_meta.update(fusion=digest(arm/"fusion.joblib"), specialists={k:identities[k] for k in kinds})
        for split in ("fit","policy","test"):
            table = tables[split]
            result = (apply_fusion(table,zs[split],fusion) if fusion is not None else
                      table.drop(columns=[c for c in table if c.startswith("bio_")]))
            result.to_csv(arm/f"{split}.csv",index=False)
            (arm/f"{split}.meta.json").write_text(json.dumps(arm_meta))
        fit(Namespace(fit=arm/"fit.csv",policy=arm/"policy.csv",out=arm/"checker.joblib",
                      seed=args.seed,mlp=False,min_retakes=20,max_referable_share=.05))
        # Choose candidate systems only on natural policy eyes and at matched review workload.
        policy = pd.read_csv(arm/"policy.csv",dtype={"image":str,"patient":str})
        policy = policy[policy.variant=="original"].sort_values("image").reset_index(drop=True)
        part = joblib.load(arm/"checker.joblib")["targets"]["grade"]
        risk = scores(policy,part)[part.get("routing_model","P6")]
        accepted = np.zeros(len(risk),bool)
        accepted[np.argsort(risk,kind="stable")[:int(np.floor(.9*len(risk)+.5))]] = True
        ranking.append(dict(experiment=path.name,arm=name,**classifier_summary(policy),
                            **metrics(policy,accepted,"grade")))
        evaluate(Namespace(features=arm/"test.csv",checker=arm/"checker.joblib",out=arm/"reports",
                           bootstrap=args.bootstrap))
    return ranking
