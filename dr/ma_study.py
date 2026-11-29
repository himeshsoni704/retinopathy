"""Train the native MA specialist or benchmark three frozen specialists on untouched eyes."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import ndimage
import torch

from .data import read_manifest
from .images import seed_for
from .ma_metrics import (BUDGETS, CUTS, bootstrap_locked, bootstrap_pixels, component_counts, operating_indices,
                         matched_ids, paired_sensitivity_delta, pixel_counts, pixel_summary)
from .ma_native import load_eye, native_map, restore_ma, reverse_map
from .ma_training import audit_masks, lock_calibration, score_checkpoint, train_config
from .runtime import Profile, environment
from .specialists import Specialist, annotation_rows, heatmaps
from .training import device_for, digest


def setup(args):
    manifest = args.study/"development.csv"
    frame = read_manifest(manifest)
    rows = annotation_rows(args.annotations, "red", frame)
    # The study reserves fusion patients after reading annotations. Do not reuse them.
    reserved = frame.loc[~frame.split.isin(["train", "select"])]
    if any(set(reserved[key]) & set(rows[key]) for key in ("patient", "image", "path")):
        raise ValueError("Specialist rows overlap a grading fit/holdout role")
    return frame, rows, manifest


def train(args):
    resume = getattr(args, "resume", False)
    args.out.mkdir(parents=True, exist_ok=resume)
    _, rows, manifest = setup(args)
    options = json.loads((args.study/"config.json").read_text())["options"]
    train_rows, select = (rows.loc[rows.split == name] for name in ("train", "select"))
    device = device_for(args.device)
    config = dict({k: v for k,v in vars(args).items() if k != "resume"},
                  annotations_sha256=digest(args.annotations), development_sha256=digest(manifest))
    config = json.loads(json.dumps(config, default=str))
    protocol = args.out/"config.json"
    if protocol.exists() and json.loads(protocol.read_text()) != config:
        raise ValueError("Native MA resume settings differ from the previous attempt")
    protocol.write_text(json.dumps(config, indent=2))
    if not (args.out/"mask_audit.csv").exists():
        # A broken audit leaves no completion CSV. Repair the inputs before resume.
        audit_masks(rows, args.out, options["canvas"])
    if resume and (args.out/"run.json").exists():
        compare_provenance(args.out/"specialist.pt", args, manifest)
        return
    candidates = []
    for patch in args.patch:
        for preprocessing in args.preprocessing:
            destination = args.out/f"{patch}-{preprocessing}"
            destination.mkdir(exist_ok=resume)
            old_epoch_path = os.environ.get("DR_STAGE_EPOCH_FILE")
            try:
                if resume:
                    os.environ["DR_STAGE_EPOCH_FILE"] = str(destination/"epoch.pt")
                result = train_config(train_rows, select, args, device, destination, patch,
                                      preprocessing, args.sanity_only)
            finally:
                if old_epoch_path is None:
                    os.environ.pop("DR_STAGE_EPOCH_FILE", None)
                else:
                    os.environ["DR_STAGE_EPOCH_FILE"] = old_epoch_path
            if result:
                candidates.append(result)
    if args.sanity_only:
        print("All overfit gates passed. Inspect mask overlays before running the training sweep.", flush=True)
        return
    best_score, best_path, profile = max(candidates, key=lambda item: item[0])
    model, state = restore_ma(best_path, device)
    state = lock_calibration(model, state, select, args, device, args.out)
    output = args.out/"specialist.pt"
    torch.save(dict(state=model.state_dict(), **state), output)
    record = dict(config=config, selected=best_path.parent.name, runtime=environment(device),
                  arms=[dict(name=p.parent.name, development_score=s, training_profile=t) for s,p,t in candidates],
                  training=dict(sha256=digest(output), selection_score=best_score, profile=profile,
                                parameters=sum(p.numel() for p in model.parameters())))
    (args.out/"run.json").write_text(json.dumps(record, indent=2, default=str))
    print(f"Locked specialist: {output}", flush=True)


def compare_provenance(path, args, manifest):
    config = json.loads((path.parent/"run.json").read_text())
    fields = config["config"]
    if (fields["annotations_sha256"] != digest(args.annotations)
            or fields["development_sha256"] != digest(manifest)
            or config["training"]["sha256"] != digest(path)):
        raise ValueError(f"Checkpoint differs from this development study: {path}")


def old_predictor(path, original, batch, device):
    from .ma_ablation import build_model
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["kind"] != "red" or (not original and ck.get("ma_ablation_arm") not in {"ma_only", "unet"}):
        raise ValueError(f"Wrong MA benchmark checkpoint: {path}")
    model = Specialist("red", ck["arch"]) if original else build_model(ck["ma_ablation_arm"])
    model.load_state_dict(ck["state"])
    model.to(device).eval()
    size, patch = ck["canvas"], ck["patch"]

    def predict(_row, photo):
        h, w = photo.shape[:2]
        side = max(h,w)
        canvas = Image.new("RGB", (side,side))
        canvas.paste(Image.fromarray(photo), ((side-w)//2,(side-h)//2))
        view = canvas.resize((size,size), Image.Resampling.LANCZOS)
        return reverse_map(heatmaps(model, view, patch, batch, device)[0], (h,w))

    return predict


def predictors(args, device, manifest):
    winner = json.loads((args.study/"winners.json").read_text())["red"]
    original_path = args.study/Path(winner["checkpoint"]).name
    if digest(original_path) != winner["sha256"]:
        raise ValueError("Frozen red checkpoint fingerprint differs")
    extra = {"old_unet": args.unet} if getattr(args, "unet", None) else {}
    if extra:
        for path, arm in ((args.dedicated, "ma_only"), (args.unet, "unet")):
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if ck.get("ma_ablation_arm") != arm:
                raise ValueError(f"Expected a frozen {arm} checkpoint: {path}")
    for path in (args.dedicated, args.checkpoint, *extra.values()):
        compare_provenance(path, args, manifest)
    model, state = restore_ma(args.checkpoint, device)
    new = partial(native_map, model, patch=state["patch"], batch=args.batch, device=device,
                  preprocessing=state["preprocessing"])
    return ({"old_red": old_predictor(original_path, True, args.batch, device), "old_dedicated": old_predictor(args.dedicated, False, args.batch, device),
             "native_scse": lambda row, photo: new(photo),
             **{k: old_predictor(p, False, args.batch, device) for k, p in extra.items()}}, state, original_path)


def diagnose(args):
    """Inspect the actual historical weights and simulate the legacy sampler before retraining."""
    from .specialists import TrainingPatches, canonical

    _, rows, manifest = setup(args)
    compare_provenance(args.dedicated, args, manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    device = device_for(args.device)
    checkpoint = torch.load(args.dedicated, map_location="cpu", weights_only=True)
    audit_masks(rows, args.out, checkpoint["canvas"])
    old = old_predictor(args.dedicated, False, args.batch, device)
    prob, counts = [], []
    for row in rows.loc[rows.split=="select"].itertuples():
        photo, mask, _ = load_eye(row.path, row.ma)
        _, old_masks = canonical(pd.Series(row._asdict()), "red", checkpoint["canvas"])
        score = old(row, photo)
        field = photo.max(axis=2)>12
        pred = np.where(field, score, 0)
        values = pred[mask]
        q = np.quantile(values, [.1,.5,.9]) if len(values) else [np.nan]*3
        prob.append(dict(image=row.image, native_pixels=int(mask.sum()), legacy_pixels=int(old_masks[0].sum()),
                         positive_p10=q[0], positive_p50=q[1], positive_p90=q[2],
                         background_p999=float(np.quantile(pred[field & ~mask], .999)),
                         max_probability=float(pred.max())))
        counts.append(component_counts(pred, mask, CUTS))
    pd.DataFrame(prob).to_csv(args.out/"old_probability_audit.csv", index=False)
    total = np.sum(counts, axis=0)
    pd.DataFrame(dict(threshold=CUTS, hits=total[:,0], false_positives=total[:,1], lesions=total[:,2],
                      evaluated_images=len(prob))).to_csv(args.out/"old_native_grid_froc.csv", index=False)
    legacy = TrainingPatches(rows.loc[rows.split=="train"].head(8), "red", checkpoint["canvas"],
                             checkpoint["patch"], 8, args.seed)
    sample = [int(legacy[i][1][0].sum()) for i in range(len(legacy))]
    pd.DataFrame(dict(index=range(len(sample)), ma_pixels=sample)).to_csv(args.out/"legacy_sample.csv",index=False)
    print(f"Diagnostic: {sum(x>0 for x in sample)}/{len(sample)} legacy patches contain MA", flush=True)


def write_report(out, predict, rows, cuts, picked, args, device):
    all_counts, pixels = [], []
    inference_seconds = 0.
    for row in rows.itertuples():
        photo, mask, _ = load_eye(row.path, row.ma)
        field = photo.max(axis=2)>12
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        prediction = predict(row, photo)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds += perf_counter()-start
        score = np.where(field, prediction, 0)
        all_counts.append(component_counts(score, mask, cuts))
        pixels.append(pixel_counts(score, mask, field, picked[BUDGETS.index(1)]))
        print(f"{out.name}: {row.image}", flush=True)
    all_counts = np.stack(all_counts)
    summed = all_counts.sum(0)
    curve = pd.DataFrame(dict(threshold=cuts, detected=summed[:,0], false_positives=summed[:,1],
                              annotated=summed[:,2], images=len(rows)))
    curve["sensitivity"] = curve.detected / curve.annotated
    curve["fp_per_image"] = curve.false_positives / len(rows)
    curve.to_csv(out/"froc.csv", index=False)
    idx = [int(np.where(cuts == cut)[0][0]) for cut in picked]
    intervals = bootstrap_locked(all_counts[:, idx], rows.patient, args.bootstrap, args.seed)
    locked = curve.iloc[idx].copy()
    locked["development_fp_budget"] = BUDGETS
    locked["sensitivity_ci_low"], locked["sensitivity_ci_high"] = intervals
    locked.to_csv(out/"locked_operating_points.csv", index=False)
    fpi = curve.iloc[operating_indices(summed, len(rows), cuts)].copy()
    fpi["test_fp_budget_descriptive_only"] = BUDGETS
    fpi.to_csv(out/"descriptive_froc_budgets.csv", index=False)
    counts, pos, neg = [sum(a) for a in zip(*pixels)]
    pixel = pixel_summary(counts, pos, neg)
    for key, (lo, hi) in bootstrap_pixels(pixels, rows.patient, args.bootstrap, args.seed).items():
        pixel[key+"_ci_low"], pixel[key+"_ci_high"] = lo, hi
    pixel.update(positives=int(pos.sum()), negatives=int(neg.sum()), threshold=float(picked[BUDGETS.index(1)]))
    pd.DataFrame([pixel]).to_csv(out/"pixel_metrics.csv", index=False)
    return locked.assign(model=out.name), all_counts[:, idx], inference_seconds


def blur_pairs(rows, models, picked, args):
    """Common candidate locations, measured at the chosen frozen development cuts."""
    from .local_blur import apply_disk, control_center, summarize

    records = []
    for row in rows.itertuples():
        photo, mask, _ = load_eye(row.path, row.ma)
        if not mask.any():
            continue
        labels, _ = ndimage.label(mask)
        field = photo.max(axis=2) > 12
        border = ndimage.distance_transform_edt(np.pad(field, 1))[1:-1, 1:-1]
        exclusion = mask.copy()
        if getattr(row, "haemorrhage", "-") not in ("", "-"):
            from .ma_native import native_photo
            _, original_size, box = native_photo(row.path)
            with Image.open(row.haemorrhage) as he:
                if he.size != original_size:
                    raise ValueError(f"Unregistered haemorrhage exclusion mask: {row.image}")
                exclusion |= np.asarray(he.convert("L").crop(box))>0
        away = ndimage.distance_transform_edt(~exclusion)
        radius = max(2, round(max(mask.shape)/32))
        clean = {name: matched_ids(predict(row, photo), mask, picked[name])
                 for name,predict in models.items()}
        rng = np.random.default_rng(seed_for(args.seed, row.image, "native_pair"))
        used = 0
        for lesion in rng.permutation(sorted(set().union(*clean.values()))):
            locations = np.argwhere(labels == lesion)
            center = tuple(map(int, locations[np.argmin(((locations-locations.mean(0))**2).sum(1))]))
            if border[center] <= radius:
                continue
            control = control_center(border, away, center, radius)
            if control is None:
                continue
            used += 1
            for level, sigma in ((2, 2), (5, 6)):
                blur = np.asarray(Image.fromarray(photo).filter(
                    ImageFilter.GaussianBlur(sigma*max(mask.shape)/1536)))
                views = [np.asarray(apply_disk(photo, blur, point, radius)) for point in (center, control)]
                for name,predict in models.items():
                    detected = lesion in clean[name]
                    flags = [lesion in matched_ids(predict(row, view), mask, picked[name])
                             for view in views] if detected else [False, False]
                    records.append(dict(model=name, image=row.image, patient=row.patient, lesion="ma",
                                        component=int(lesion), level=level, clean_detected=detected,
                                        all_models_clean_detected=all(lesion in c for c in clean.values()),
                                        target_detected=flags[0], control_detected=flags[1]))
            if used >= args.blur_pairs:
                break
    pairs = pd.DataFrame(records)
    if pairs.empty:
        return pairs, pd.DataFrame()
    summaries = []
    for model, group in pairs.groupby("model"):
        for scope, subset in (("model_clean", group), ("common_clean", group[group.all_models_clean_detected])):
            if not subset.empty:
                summaries.append(summarize(subset, args.bootstrap, args.seed).assign(model=model, scope=scope))
    return pairs, pd.concat(summaries, ignore_index=True)


def lesion_manifest(path):
    """Read IDRiD-style or MA-only (for example, e-ophtha) external annotations."""
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["image", "patient", "path", "ma"]
    if rows.empty or set(required)-set(rows) or (rows[required]=="").any().any():
        raise ValueError("Provide image,patient,path,ma and optional haemorrhage; use '-' for reviewed empty masks")
    for key in ("path", "ma", "haemorrhage"):
        if key in rows:
            rows[key] = rows[key].map(lambda p: str((path.resolve().parent/p).resolve()) if p not in ("-","") else p)
    if rows.image.duplicated().any() or rows.path.duplicated().any() or "-" in set(rows.path):
        raise ValueError("External manifest must contain unique images and valid paths")
    return rows


def evaluate(args):
    from .paper_benchmark import check_independence

    frame, annotations, manifest = setup(args)
    # Evaluate only after a winner and all operating points were fixed on select.
    rows = lesion_manifest(args.fresh_lesions)
    used = pd.concat([frame, pd.read_csv(args.annotations, dtype=str, keep_default_na=False)], ignore_index=True)
    used["path"] = [str((args.annotations.resolve().parent/p).resolve()) for p in used.path]
    check_independence(rows, used, "External lesion cohort")
    known = {digest(p) for p in set(used.path) if Path(p).is_file()}
    external_digests = [digest(p) for p in rows.path]
    if len(set(external_digests)) != len(external_digests) or set(external_digests) & known:
        raise ValueError("External set includes exact-byte duplicates")
    device = device_for(args.device)
    all_models, state, old_path = predictors(args, device, manifest)
    dev = annotations.loc[annotations.split == "select"]
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint_paths = dict(old_red=old_path, old_dedicated=args.dedicated, native_scse=args.checkpoint)
    if args.unet:
        checkpoint_paths["old_unet"] = args.unet
    for label,name in checkpoint_paths.items():
        print(f"{label}: {name}", flush=True)
    (args.out/"protocol.json").write_text(json.dumps(dict(holdout_sha256=digest(args.fresh_lesions),
        checkpoint_hashes={k: digest(p) for k,p in checkpoint_paths.items()},
        thresholds="Locked on specialist select; held-out FROC budget rows are descriptive",
        groups="Manifest patient IDs, eye proxies if the release omits patient linkage",
        gpu_profile="Peaks include the three resident comparators; seconds_per_image times the predictor only",
        runtime=environment(device), blur_pairs=args.blur_pairs, blur_budget=args.blur_budget), indent=2))
    locked, timings, selected_cuts, count_arrays = [], [], {}, {}
    calibrated = {}
    for name, predict in all_models.items():
        if name == "native_scse":
            picked = state["calibrated_thresholds"]
        else:
            calibration, _ = score_checkpoint(predict, dev, CUTS)
            summed = calibration.sum(0)
            picked = CUTS[operating_indices(summed, len(dev), CUTS)]
        calibrated[name] = picked
        selected_cuts[name] = picked[BUDGETS.index(args.blur_budget)]
    pd.DataFrame([dict(model=name, development_fp_budget=budget, threshold=cut)
                  for name,cuts in calibrated.items() for budget,cut in zip(BUDGETS,cuts)]).to_csv(
        args.out/"thresholds_before_scoring.csv", index=False)
    for name, predict in all_models.items():
        dest = args.out/name
        dest.mkdir()
        picked = calibrated[name]
        prof = Profile(device)
        summary, count_arrays[name], inference_seconds = write_report(dest, predict, rows, CUTS, picked, args, device)
        locked.append(summary)
        timings.append(dict(model=name, images=len(rows), inference_seconds=inference_seconds,
                            seconds_per_image=inference_seconds/len(rows), **prof.finish()))
    pd.concat(locked).to_csv(args.out/"locked_comparison.csv", index=False)
    pd.DataFrame(timings).to_csv(args.out/"evaluation_runtime.csv", index=False)
    differences = []
    for baseline in (name for name in all_models if name != "native_scse"):
        change, ci = paired_sensitivity_delta(count_arrays["native_scse"], count_arrays[baseline],
                                              rows.patient, args.bootstrap, args.seed)
        differences.append(pd.DataFrame(dict(baseline=baseline, development_fp_budget=BUDGETS,
            sensitivity_difference=change, ci_low=ci[0], ci_high=ci[1])))
    pd.concat(differences).to_csv(args.out/"paired_sensitivity_delta.csv", index=False)
    if args.blur_pairs:
        pairs, retention = blur_pairs(rows, all_models, selected_cuts, args)
        pairs.to_csv(args.out/"paired_native_blur.csv", index=False)
        retention.to_csv(args.out/"paired_native_retention.csv", index=False)
        if "haemorrhage" in rows:
            evaluate_haemorrhages(rows, dev, old_path, args, device)


def evaluate_haemorrhages(rows, dev, old_path, args, device):
    from .local_blur import apply_disk, control_center, summarize
    from .ma_native import native_photo
    from .paper_benchmark import clean_counts, lesion_threshold

    ck = torch.load(old_path, map_location="cpu", weights_only=True)
    model = Specialist("red", ck["arch"]).to(device).eval()
    model.load_state_dict(ck["state"])
    def maps(view):
        return heatmaps(model, view, ck["patch"], args.batch, device)

    counts = clean_counts(dev, maps, dict.fromkeys(("ma", "haemorrhage"), finite_cuts()), ck["canvas"])
    he = counts[counts.lesion == "haemorrhage"].groupby("cut", as_index=False)[["hits", "fp"]].sum()
    threshold = lesion_threshold(he, len(dev))
    (args.out/"haemorrhage_threshold.json").write_text(json.dumps({"threshold": threshold, "source": "development select"}))
    records = []
    for row in rows.itertuples():
        if row.haemorrhage in ("-", ""):
            continue
        view, size, box = native_photo(row.path)
        source = np.asarray(view)
        with Image.open(row.haemorrhage) as target:
            if target.size != size:
                raise ValueError(f"Unregistered haemorrhage mask: {row.image}")
            mask = np.asarray(target.convert("L").crop(box)) > 0
        _, ma, _ = load_eye(row.path, row.ma)
        labels, _ = ndimage.label(mask)
        h, w = mask.shape
        side = max(h, w)
        def predict(image):
            canvas = Image.new("RGB", (side, side))
            canvas.paste(image, ((side-w)//2, (side-h)//2))
            return reverse_map(maps(canvas.resize((ck["canvas"],)*2, Image.Resampling.LANCZOS))[1], (h,w))
        rng = np.random.default_rng(seed_for(args.seed, row.image, "haemorrhage_pair"))
        border = ndimage.distance_transform_edt(np.pad(source.max(2)>12, 1))[1:-1, 1:-1]
        exclusion = ndimage.distance_transform_edt(~(ma | mask))
        radius = max(2, round(side/32))
        used = 0
        clean = matched_ids(predict(view), mask, threshold)
        for idx in rng.permutation(sorted(clean)):
            pts = np.argwhere(labels == idx)
            center = tuple(map(int, pts[((pts-pts.mean(0))**2).sum(1).argmin()]))
            if border[center] <= radius:
                continue
            control = control_center(border, exclusion, center, radius)
            if control is None:
                continue
            for level, sigma in ((2, 2), (5, 6)):
                blur = np.asarray(view.filter(ImageFilter.GaussianBlur(sigma*side/1536)))
                found = [idx in matched_ids(predict(apply_disk(source, blur, pos, radius)), mask, threshold)
                         for pos in (center, control)]
                records.append(dict(image=row.image, patient=row.patient, lesion="haemorrhage",
                                    component=int(idx), level=level, clean_detected=True,
                                    target_detected=found[0], control_detected=found[1]))
            used += 1
            if used >= args.blur_pairs:
                break
    pairs = pd.DataFrame(records)
    pairs.to_csv(args.out/"paired_haemorrhage.csv", index=False)
    (summarize(pairs, args.bootstrap, args.seed) if not pairs.empty else pd.DataFrame()).to_csv(
        args.out/"paired_haemorrhage_retention.csv", index=False)


def finite_cuts():
    return [*np.linspace(.05, .95, 19), 1.01]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("diagnose", "train", "evaluate"):
        p = sub.add_parser(name)
        for key in ("study", "annotations", "out"):
            p.add_argument("--"+key, type=Path, required=True)
        p.add_argument("--device", default="auto")
        p.add_argument("--batch", type=int, default=4)
        p.add_argument("--seed", type=int, default=11)
        if name == "train":
            p.add_argument("--patch", nargs="+", choices=[128,256], type=int, default=[128,256])
            p.add_argument("--preprocessing", nargs="+", choices=["rgb","green-clahe"], default=["rgb","green-clahe"])
            p.add_argument("--patches", type=int, default=24)
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--epochs", type=int, default=12)
            p.add_argument("--patience", type=int, default=3, help="Number of validation checks")
            p.add_argument("--mine-every", type=int, default=3)
            p.add_argument("--validate-every", type=int, default=3)
            p.add_argument("--sanity-steps", type=int, default=360)
            p.add_argument("--resume", action="store_true", help="Recover an identical native MA run at epoch boundaries")
            p.add_argument("--sanity-only", action="store_true")
            p.add_argument("--scratch", action="store_true")
            p.add_argument("--precision", choices=["auto","fp16","bf16","fp32"], default="auto")
        elif name == "diagnose":
            p.add_argument("--dedicated", type=Path, required=True)
        else:
            for key in ("checkpoint", "dedicated", "fresh-lesions"):
                p.add_argument("--"+key, type=Path, required=True)
            p.add_argument("--bootstrap", type=int, default=1000)
            p.add_argument("--unet", type=Path, help="Additional frozen MA-only U-Net comparator")
            p.add_argument("--blur-budget", type=float, choices=BUDGETS, default=1.)
            p.add_argument("--blur-pairs", type=int, default=1, help="Maximum native pairs per eye; zero disables")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.action == "train":
        if min(args.epochs,args.patience,args.mine_every,args.validate_every,args.sanity_steps,args.patches) < 1 or args.workers < 0:
            parser.error("Training counts must be positive and workers nonnegative")
        if "green-clahe" in args.preprocessing:
            try:
                import cv2  # noqa: F401
            except ImportError:
                parser.error("Green CLAHE requires opencv-python-headless in the training environment")
        train(args)
    elif args.action == "diagnose":
        diagnose(args)
    else:
        if args.bootstrap < 1 or args.blur_pairs < 0:
            parser.error("Bootstrap must be positive and blur pair count nonnegative")
        evaluate(args)


if __name__ == "__main__":
    main()
