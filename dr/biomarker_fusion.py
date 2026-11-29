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
from .evaluation import classifier_summary, metrics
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


def local_table(photos, checkpoints, args, map_dir=None, *, ma_checkpoint=None):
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
        use_ma = kind == "red" and ma_checkpoint is not None
        if use_ma:
            from .ma_native import infer_replacement, restore_ma
            replacement, ma_state = restore_ma(ma_checkpoint, device)
        for i in range(len(photos)):
            im,row = photos.view(i)
            maps = heatmaps(model,im,state["patch"],args.patch_batch,device)
            if use_ma:
                source = photos.frame.iloc[photos.items[i][0]].path if row["variant"] == "original" else None
                maps[0] = infer_replacement(replacement, ma_state, im, device, args.patch_batch, source)
            if map_dir is not None:
                np.savez_compressed(map_dir/f"{kind}-{i}.npz", probabilities=maps,
                                    channels=CHANNELS[kind], image=row["image"], variant=row["variant"])
            rows.append(dict(image=row["image"],variant=row["variant"],**evidence(im,maps,kind)))
        tables.append(pd.DataFrame(rows).set_index(["image","variant"],verify_integrity=True))
        del model
        if use_ma:
            del replacement
    return pd.concat(tables,axis=1,verify_integrity=True).reset_index()


def make_views(frame, split, args):
    mode = "natural" if split in ("policy", "cal") else "balanced-real"
    if split == "test":
        mode = args.test_mode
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


def split_policy(table, seed):
    """Separate natural policy eyes used for threshold fitting and candidate selection."""
    originals = table.loc[table.variant == "original"].sort_values("image")
    patients = np.sort(originals.patient.unique())
    if len(patients) < 2:
        raise ValueError("Policy selection requires at least two independent patients")
    shuffled = np.random.default_rng(seed).permutation(patients)
    is_calibration = originals.patient.isin(shuffled[:len(patients)//2])
    return originals.loc[is_calibration], originals.loc[~is_calibration]


def policy_summary(table, part, coverage):
    model = part.get("routing_model", "P6")
    risk = scores(table, part)[model]
    cutoff = part["thresholds"][model][coverage]
    fixed = metrics(table, risk <= cutoff, "grade")
    ranked = np.zeros(len(table), dtype=bool)
    count = int(np.floor(coverage * len(table) + .5))
    ranked[np.argsort(risk, kind="stable")[:count]] = True
    matched = metrics(table, ranked, "grade")
    return dict(cutoff=cutoff, coverage_target=coverage,
                coverage_shortfall=max(0., coverage-fixed["coverage_all"]),
                **fixed, **{"rank_"+key:value for key,value in matched.items()})


def permute_local_evidence(table, columns, seed):
    """Permute complete evidence vectors within grade/quality strata on validation eyes."""
    shuffled = table.copy()
    rng = np.random.default_rng(seed)
    moved = 0
    for _, group in table.groupby(["grade", "quality"], sort=True):
        patients = rng.permutation(group.patient.unique())
        blocks = [group.index[group.patient == patient].to_numpy() for patient in patients]
        rows = np.concatenate(blocks)
        # Rotating the grouped rows by the largest block separates patients wherever possible.
        sources = np.roll(rows, max(map(len, blocks)))
        different = table.loc[rows, "patient"].to_numpy() != table.loc[sources, "patient"].to_numpy()
        shuffled.loc[rows, columns] = table.loc[sources, columns].to_numpy()
        moved += int(different.sum())
    return shuffled, moved


def experiment(views_by_split, local, args, path, identities, auxiliary_cache):
    from argparse import Namespace
    tables,zs = {},{}
    profile = Profile(device_for(args.device))
    for split,local_features in local.items():
        pooled = []
        table,meta = collect(views_by_split[split],args,pooled,auxiliary_cache)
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
        for split in ("fit","policy"):
            table = tables[split]
            result = (apply_fusion(table,zs[split],fusion) if fusion is not None else
                      table.drop(columns=[c for c in table if c.startswith("bio_")]))
            if split == "policy":
                result, validation = split_policy(result, args.split_seed)
            result.to_csv(arm/f"{split}.csv",index=False)
            (arm/f"{split}.meta.json").write_text(json.dumps(arm_meta))
        fit(Namespace(fit=arm/"fit.csv",policy=arm/"policy.csv",out=arm/"checker.joblib",
                      seed=args.seed,mlp=False,min_retakes=20,max_referable_share=.05))
        part = joblib.load(arm/"checker.joblib")["targets"]["grade"]
        ranking.append(dict(experiment=path.name, arm=name,
                            **classifier_summary(validation),
                            **policy_summary(validation, part, args.coverage)))
        if cols and args.shuffle_control:
            source = tables["policy"].loc[validation.index]
            permuted, moved = permute_local_evidence(source, cols, args.split_seed)
            shuffled = apply_fusion(permuted, zs["policy"][validation.index], fusion)
            diagnostic = dict(cross_patient_rows=moved, rows=len(shuffled),
                              **classifier_summary(shuffled),
                              **policy_summary(shuffled, part, args.coverage))
            pd.DataFrame([diagnostic]).to_csv(arm/"shuffled_policy_control.csv", index=False)
    return ranking
