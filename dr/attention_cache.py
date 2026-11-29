"""Resumable frozen feature extraction and controlled paired blur views."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
import torch

from .attention_model import GRID, LESIONS
from .attention_tokens import Extractor, grid_cell, raster_tokens
from .biomarker_fusion import GlobalViews
from .data import Photos, read_manifest
from .features import D, Q, U, PROBS, collect
from .images import degrade, seed_for
from .local_blur import apply_disk, control_center, summarize
from .ma_metrics import matched_ids
from .runtime import Profile
from .specialists import canonical, tensor
from .training import digest

GLOBAL = PROBS + ["ref_probability"] + U + Q + D
PAIR_COLUMNS = ("patient", "image", "component", "lesion", "level", "arm", "retained")


def atomic_json(path, value):
    path = Path(path)
    stage = path.with_suffix(path.suffix + ".partial")
    stage.write_text(json.dumps(value, indent=2, allow_nan=False, default=str))
    stage.replace(path)


def atomic_npz(path, **values):
    stage = path.with_suffix(".partial")
    with stage.open("wb") as stream:
        np.savez_compressed(stream, **values)
    stage.replace(path)


def image_key(path):
    return str(Path(path).resolve())


def records_hash(rows, extra=()):
    cols = list(dict.fromkeys(["path", *extra]))
    paths = {str(v) for col in cols for v in rows[col] if v not in ("", "-")}
    values = {p: digest(p) for p in sorted(paths)}
    return sha256((rows.to_csv(index=False) + json.dumps(values)).encode()).hexdigest()


def checked_cache(root, signature):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "provenance.json"
    expected = json.loads(json.dumps(signature, default=str))
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Cache inputs changed in {root}. Use a new run directory.")
    else:
        atomic_json(path, expected)
    return root


def natural_cache(rows, args, opts, paths, native, root, signature):
    rows = rows.sort_values("image").reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"Empty cohort for {root.name}")
    root = checked_cache(root, dict(**signature, images=records_hash(rows)))
    archive = root / "data.npz"
    if archive.exists():
        return read_cache(archive)
    device = torch.device(opts.device)
    profile = Profile(device)
    photos = Photos(rows, opts.canvas, opts.view_seed, "natural")
    global_archive = root / "global.npz"
    if not global_archive.exists():
        embeddings = []
        table, _ = collect(GlobalViews(photos, opts.size), opts, embeddings)
        features = table[GLOBAL].to_numpy(np.float32)
        atomic_npz(global_archive, global_features=features, embedding=np.concatenate(embeddings),
                   grade=table.grade.to_numpy(int), prediction=table.prediction.to_numpy(int),
                   patient=table.patient.to_numpy(str), image=table.image.to_numpy(str))
    arrays = read_cache(global_archive)
    if list(arrays["image"]) != list(rows.image.astype(str)):
        raise ValueError("Cached global image order differs from regional image order")
    shards = root / "images"
    shards.mkdir(exist_ok=True)
    extractor = None
    times = []
    for i, row in enumerate(rows.itertuples()):
        piece = shards / f"{i:06d}.npz"
        if not piece.exists():
            if extractor is None:
                extractor = Extractor(paths, native, device, args.patch_batch, opts.canvas)
            then = perf_counter()
            photo, _ = photos.view(i)
            maps, shallow_deep = extractor.maps(photo, row.path)
            values = raster_tokens(photo, maps, shallow_deep)
            atomic_npz(piece, **values, seconds=perf_counter()-then)
            print(f"{root.name}: {i+1}/{len(rows)} cached", flush=True)
        values = read_cache(piece)
        times.append(float(values.pop("seconds")))
        if i == 0:
            regions = {k: [] for k in values}
        for k, v in values.items():
            regions[k].append(v)
    result = {**arrays, **{k: np.stack(v) for k, v in regions.items()}}
    atomic_json(root / "profile.json", dict(**profile.finish(), images=len(rows),
                mean_regional_seconds=float(np.mean(times)), total_regional_seconds=float(np.sum(times))))
    atomic_npz(archive, **result)
    return result


def read_cache(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def attach_grades(rows, grades):
    result = rows.copy()
    result["grade"], result["quality"] = -1, -1
    if grades is None:
        return result
    table = read_manifest(grades).set_index("path")
    for i, row in result.iterrows():
        path = image_key(row.path)
        if path not in table.index:
            continue
        verified = table.loc[path]
        if Path(str(verified.image)).stem.casefold() != Path(str(row.image)).stem.casefold():
            raise ValueError(f"Grade ledger image ID disagrees with registered image: {path}")
        result.loc[i, ["grade", "quality"]] = verified[["grade", "quality"]].to_numpy()
    if not (result.grade >= 0).any():
        raise ValueError("Grade manifest contains no verified registered image matches")
    return result


def pair_eye(row, extractor, opts, cuts, cap, seed):
    """Locations are frozen before scoring perturbed images. Both arms use the same Gaussian."""
    photo, masks = canonical(row, "red", opts.canvas)
    source = np.asarray(photo)
    clean, enc = extractor.maps(photo, row.path)
    field = source.max(2) > 12
    border = ndimage.distance_transform_edt(np.pad(field, 1))[1:-1, 1:-1]
    away = ndimage.distance_transform_edt(~masks.any(0))
    radius = round(photo.width / 32)
    blurred = {level: np.asarray(degrade(photo, "defocus", level, np.random.default_rng(
        seed_for(seed, row.image, level)))) for level in (2, 5)}
    rng = np.random.default_rng(seed_for(seed, row.image, "paired_attention"))
    rows, tiles, images = [], [], []
    for lesion_index, lesion in enumerate(LESIONS[:2]):
        mask = masks[lesion_index]
        labels, _ = ndimage.label(mask)
        accepted = matched_ids(clean[lesion], mask, cuts[lesion])
        used = 0
        for component in rng.permutation(sorted(accepted)):
            coords = np.argwhere(labels == component)
            center = tuple(map(int, coords[((coords-coords.mean(0))**2).sum(1).argmin()]))
            if border[center] <= radius:
                continue
            control = control_center(border, away, center, radius)
            if control is None:
                continue
            used += 1
            tile = GRID * grid_cell(center[0], photo.height) + grid_cell(center[1], photo.width)
            for level, blur in blurred.items():
                for arm, position in (("target", center), ("control", control)):
                    view = apply_disk(source, blur, position, radius)
                    maps, features = extractor.maps(view, row.path, (position, radius, level))
                    rows.append((row.patient, row.image, int(component), lesion, level, arm,
                                 int(component in matched_ids(maps[lesion], mask, cuts[lesion]))))
                    tiles.append((lesion_index, tile, raster_tokens(view, maps, features)))
                    images.append(np.asarray(view.resize((opts.size, opts.size), Image.Resampling.LANCZOS)))
            if used >= cap:
                break
    clean_raster = raster_tokens(photo, clean, enc)
    clean_rgb = np.asarray(photo.resize((opts.size, opts.size), Image.Resampling.LANCZOS))
    return rows, tiles, images, clean_raster, clean_rgb


class RenderedPairs(torch.utils.data.Dataset):
    def __init__(self, rgb, rows):
        self.rgb, self.rows = rgb, rows

    def __len__(self):
        return len(self.rgb)

    def __getitem__(self, i):
        row = self.rows[i]
        return dict(x=tensor(Image.fromarray(self.rgb[i])), image=str(row["image"]),
                    patient=str(row["patient"]), grade=int(row["grade"]), quality=int(row["quality"]),
                    split="select", family="defocus", variant=str(row["arm"]))


def pair_cache(rows, args, opts, paths, native, root, signature, cuts):
    rows = rows.sort_values("image").reset_index(drop=True)
    root = checked_cache(root, dict(**signature, masks=records_hash(rows, LESIONS[:2]), cuts={k: str(v) for k, v in cuts.items()},
                                    cap=args.pair_cap, seed=args.pair_seed))
    archive = root / "data.npz"
    if archive.exists():
        return read_cache(archive), pd.read_csv(root / "paired_views.csv")
    device = torch.device(opts.device)
    profile = Profile(device)
    extractor = None
    views, meta, arrays, clean_lookup = [], [], {}, {}
    for i, row in rows.iterrows():
        piece = root / f"{i:05d}.npz"
        if not piece.exists():
            if extractor is None:
                extractor = Extractor(paths, native, device, args.patch_batch, opts.canvas)
            records, tiles, rgb, clean, clean_rgb = pair_eye(row, extractor, opts, cuts, args.pair_cap, args.pair_seed)
            values = {key: np.asarray([x[2][key] for x in tiles]) for key in clean}
            atomic_npz(piece, **values, record=np.asarray(records, dtype=str).reshape(-1, len(PAIR_COLUMNS)),
                       lesion_index=np.asarray([x[0] for x in tiles], dtype=int),
                       tile=np.asarray([x[1] for x in tiles], dtype=int),
                       rgb=np.asarray(rgb, dtype=np.uint8), clean_rgb=clean_rgb, clean_deg=clean["deg"])
            print(f"Paired views: {row.image} {len(tiles)}", flush=True)
        value = read_cache(piece)
        if not len(value["record"]):
            continue
        clean_lookup[row.image] = (len(views), value["clean_deg"])
        views.append(value["clean_rgb"])
        meta.append(dict(image=row.image, patient=row.patient, grade=row.grade, quality=row.quality, arm="clean"))
        for record, rgb in zip(value["record"], value["rgb"], strict=True):
            item = dict(zip(PAIR_COLUMNS, record))
            item.update(grade=row.grade, quality=row.quality)
            meta.append(item)
            views.append(rgb)
        for key in ("bio", "deg", "field", "lesion_index", "tile"):
            arrays.setdefault(key, []).append(value[key])
    if not arrays:
        raise ValueError("No eligible clean-detected lesion pairs at the frozen cuts")
    table, _ = collect(RenderedPairs(views, meta), opts)
    pair_ids = [i for i, record in enumerate(meta) if record["arm"] != "clean"]
    paired = pd.DataFrame([meta[i] for i in pair_ids]).astype(
        {"component": int, "level": int, "retained": int})
    clean_ids = [clean_lookup[entry][0] for entry in paired.image]
    clean = table.iloc[clean_ids].reset_index(drop=True)
    degraded = table.iloc[pair_ids].reset_index(drop=True)
    grade = paired.grade.to_numpy(int)
    known = grade >= 0
    true_prob = lambda t: t[PROBS].to_numpy()[np.arange(len(t)), np.maximum(0, grade)]
    paired["true_grade_probability_change"] = np.where(known, true_prob(degraded)-true_prob(clean), np.nan)
    for key in ("prediction", "ref_probability", "unc_max"):
        paired[key+"_change"] = degraded[key]-clean[key]
    paired["confidence_change"] = -paired["unc_max_change"]
    paired["clean_grade_correct"] = known & (clean.prediction == grade)
    paired["new_grade_error"] = paired.clean_grade_correct & (degraded.prediction != grade)
    paired["clean_referral_correct"] = known & ((clean.ref_probability >= .5) == (grade >= 2))
    paired["new_referral_error"] = paired.clean_referral_correct & ((degraded.ref_probability >= .5) != (grade >= 2))
    paired["quality_good"] = degraded.q_good
    paired["global_damage"] = degraded[D].max(axis=1)
    packed = {k: np.concatenate(v) for k, v in arrays.items()}
    packed.update(global_features=degraded[GLOBAL].to_numpy(np.float32), retained=paired.retained.to_numpy(int))
    paired["whole_field_laplacian_change"] = packed["deg"][:, :, 0].mean(1) - np.asarray(
        [clean_lookup[im][1][:, 0].mean() for im in paired.image])
    paired.to_csv(root / "paired_views.csv", index=False)
    wide = paired.pivot(index=["image", "patient", "lesion", "component", "level"], columns="arm", values="retained")
    summary = summarize(wide.rename(columns={"target": "target_detected", "control": "control_detected"})
                        .reset_index().assign(clean_detected=True), args.bootstrap, args.pair_seed)
    summary.to_csv(root / "retention.csv", index=False)
    atomic_json(root / "profile.json", dict(**profile.finish(), images=len(rows), views=len(paired),
                                            verified_grade_views=int(known.sum())))
    atomic_npz(archive, **packed)
    return packed, paired
