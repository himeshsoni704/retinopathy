"""Compare lesion-centred defocus with matched nearby defocus using a frozen specialist."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage


def control_center(field_distance, lesion_distance, center, radius):
    """Find the closest fully in-field disk clear of all annotated red lesions."""
    cy, cx = center
    height, width = field_distance.shape
    reach = 4 * radius
    y0, y1 = max(0, cy - reach), min(height, cy + reach + 1)
    x0, x1 = max(0, cx - reach), min(width, cx + reach + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance_sq = (yy - cy) ** 2 + (xx - cx) ** 2
    window = np.s_[y0:y1, x0:x1]
    allowed = ((distance_sq >= (2 * radius) ** 2) & (distance_sq <= reach ** 2)
               & (field_distance[window] > radius) & (lesion_distance[window] > radius))
    if not allowed.any():
        return None
    y, x = np.unravel_index(np.where(allowed, distance_sq, np.inf).argmin(), allowed.shape)
    return int(y + y0), int(x + x0)


def apply_disk(image, blurred, center, radius):
    """Blend a precomputed defocus image into one disk with a feathered boundary."""
    cy, cx = center
    region = np.s_[cy-radius:cy+radius+1, cx-radius:cx+radius+1]
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    alpha = np.clip((radius - np.hypot(yy, xx)) / (radius * .25), 0, 1)[..., None]
    result = image.copy()
    result[region] = np.rint((1 - alpha) * image[region] + alpha * blurred[region])
    return Image.fromarray(result)


def summarize(pairs, bootstrap, seed):
    """Report retention in clean-detected pairs and a paired patient bootstrap."""
    rng = np.random.default_rng(seed)
    results = []
    for (lesion, level), group in pairs.groupby(["lesion", "level"]):
        eligible = group.loc[group.clean_detected]
        patients = group.patient.nunique()
        # Cluster totals preserve the dependence of lesions from the same patient.
        counts = eligible.groupby("patient")[["target_detected", "control_detected"]].sum()
        counts["n"] = eligible.groupby("patient").size()
        blocks = counts.reindex(group.patient.unique(), fill_value=0).to_numpy()
        totals = blocks[rng.integers(patients, size=(bootstrap, patients))].sum(axis=1)
        valid = totals[:, 2] > 0
        changes = (totals[valid, 0] - totals[valid, 1]) / totals[valid, 2]
        bounds = np.quantile(changes, [.025, .975]) if len(changes) else [np.nan, np.nan]
        target = eligible.target_detected.mean()
        control = eligible.control_detected.mean()
        results.append(dict(lesion=lesion, level=level, patients=patients,
                            pairs=len(group), clean_detected=len(eligible),
                            target_retention=target, control_retention=control,
                            target_minus_control=target-control, ci_low=bounds[0],
                            ci_high=bounds[1], valid_bootstraps=int(valid.sum())))
    return pd.DataFrame(results)


def evaluate(rows, model, ck, opts, args, device):
    from .images import degrade, seed_for
    from .lesion_visibility import matched_components
    from .specialists import CHANNELS, canonical, heatmaps

    pairs, clean = [], []
    for i, row in enumerate(rows.itertuples(index=False), 1):
        photo, masks = canonical(pd.Series(row._asdict()), "red", ck["canvas"])
        source = np.asarray(photo)
        field = source.max(axis=2) > 12
        padded = np.pad(field, 1, constant_values=False)
        field_distance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
        lesion_distance = ndimage.distance_transform_edt(~masks.any(axis=0))

        def predict(image):
            return heatmaps(model, image, ck["patch"], opts["patch_batch"], device)

        maps = predict(photo)
        blurred = {level: np.asarray(degrade(photo, "defocus", level, np.random.default_rng(
            seed_for(args.seed, row.image, level)))) for level in args.levels}
        rng = np.random.default_rng(seed_for(args.seed, row.image))
        for channel, lesion in enumerate(CHANNELS["red"]):
            mask = masks[channel]
            labels, count = ndimage.label(mask)
            hits = matched_components(maps[channel], mask, args.threshold)
            predictions = ndimage.label(maps[channel] >= args.threshold)[1]
            tested = 0
            candidates = sorted(hits) if args.all_clean_detected else rng.permutation(
                np.arange(1, count + 1))
            for index in candidates:
                if not args.all_clean_detected and tested >= args.lesions_per_image:
                    break
                points = np.argwhere(labels == index)
                y, x = (int(v) for v in points[((points - points.mean(axis=0)) ** 2).sum(axis=1).argmin()])
                center = (y, x)
                if field_distance[center] <= args.radius:
                    continue
                control = control_center(field_distance, lesion_distance, center, args.radius)
                if control is None:
                    continue
                tested += 1
                for level, degraded in blurred.items():
                    target_map = predict(apply_disk(source, degraded, center, args.radius))[channel]
                    control_map = predict(apply_disk(source, degraded, control, args.radius))[channel]
                    target_hits = matched_components(target_map, mask, args.threshold)
                    control_hits = matched_components(control_map, mask, args.threshold)
                    pairs.append(dict(image=row.image, patient=row.patient, lesion=lesion,
                                      lesion_id=int(index), level=level, target_y=y, target_x=x,
                                      control_y=control[0], control_x=control[1],
                                      clean_detected=index in hits, target_detected=index in target_hits,
                                      control_detected=index in control_hits))
            clean.append(dict(image=row.image, patient=row.patient, lesion=lesion, annotated=count,
                              detected=len(hits), false_positives=predictions-len(hits), paired=tested))
        print(f"Local blur: {i}/{len(rows)} specialist-selection images", flush=True)
    if not pairs:
        raise ValueError("No eligible lesion/control pairs. Check the masks or try a smaller radius.")
    return pd.DataFrame(pairs), pd.DataFrame(clean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed biomarker study directory")
    parser.add_argument("--annotations", type=Path, help="Specialist CSV, defaults to RUN/specialists.csv")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--levels", nargs="+", type=int, choices=range(1, 6), default=[2, 5])
    parser.add_argument("--radius", type=int, default=32, help="Blur disk radius in specialist canvas pixels")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--lesions-per-image", type=int, default=3, help="Cap per image and lesion type")
    sampling.add_argument("--all-clean-detected", action="store_true",
                          help="Try every clean-detected lesion, with no per-image cap")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if min(args.radius, args.lesions_per_image, args.bootstrap) < 1 or not 0 < args.threshold < 1:
        parser.error("Use positive radius, lesion cap and bootstrap count, and a threshold in (0, 1)")
    args.levels = sorted(set(args.levels))
    root, out = args.run.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(out)

    from torch import load
    from .data import read_manifest
    from .specialists import Specialist, annotation_rows
    from .training import device_for, digest

    opts = json.loads((root / "config.json").read_text())["options"]
    winner = json.loads((root / "winners.json").read_text())["red"]
    checkpoint = root / Path(winner["checkpoint"]).name
    checkpoint_sha = digest(checkpoint)
    if checkpoint_sha != winner["sha256"]:
        raise ValueError("Frozen red specialist checkpoint changed")
    ck = load(checkpoint, map_location="cpu", weights_only=True)
    if ck["kind"] != "red" or ck["canvas"] != opts["canvas"]:
        raise ValueError("Specialist identity or canvas differs from run configuration")
    annotations = (args.annotations or root / "specialists.csv").resolve()
    rows = annotation_rows(annotations, "red", read_manifest(root / "development.csv"))
    rows = rows.loc[rows.split == "select"].sort_values("image")
    device = device_for(args.device)
    model = Specialist("red", ck["arch"]).to(device).eval()
    model.load_state_dict(ck["state"])

    pairs, clean = evaluate(rows, model, ck, opts, args, device)
    summary = summarize(pairs, args.bootstrap, args.seed)
    clean_summary = clean.groupby("lesion").agg(
        images=("image", "size"), annotated=("annotated", "sum"),
        detected=("detected", "sum"), false_positives=("false_positives", "sum"),
        paired=("paired", "sum"))
    clean_summary["sensitivity"] = clean_summary.detected / clean_summary.annotated
    clean_summary["false_positives_per_image"] = clean_summary.false_positives / clean_summary.images
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        pairs.to_csv(stage / "pairs.csv", index=False)
        clean.to_csv(stage / "clean_detections.csv", index=False)
        summary.to_csv(stage / "retention.csv", index=False)
        clean_summary.to_csv(stage / "clean_summary.csv")
        existing = root / "lesion_visibility" / "lesion_breakdown.csv"
        if existing.is_file():
            prior = pd.read_csv(existing)
            prior = prior.loc[prior.unit == "lesion_component"].copy()
            prior["sensitivity"] = prior.detected / prior.annotated.replace(0, np.nan)
            prior["retention"] = 1 - prior.lost / prior.clean_detected.replace(0, np.nan)
            prior.to_csv(stage / "prior_global_corruption.csv", index=False)
        settings = vars(args) | dict(checkpoint_sha256=checkpoint_sha, checkpoint=str(checkpoint),
                                     annotations_sha256=digest(annotations), canvas=ck["canvas"],
                                     cohort="Specialist selection split, exploratory")
        (stage / "settings.json").write_text(json.dumps(settings, default=str, indent=2))
        stage.rename(out)
    print(clean_summary.to_string())
    print(summary.to_string(index=False))
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
