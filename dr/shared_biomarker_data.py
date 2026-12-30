"""Native retinal patches and partially annotated biomarker masks."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
import torch
from torch.utils.data import Dataset

from .images import seed_for
from .ma_native import native_photo, pad_array, prepare_input
from .shared_biomarker import CHANNELS


def annotations(files, allowed=("train", "select"), default_split=None):
    frames = []
    keys = ["image", "patient", "path", "split"]
    for csv in files:
        base = Path(csv).resolve().parent
        data = pd.read_csv(csv, dtype=str, keep_default_na=False)
        if "split" not in data and default_split is not None:
            data["split"] = default_split
        if set(keys) - set(data):
            raise ValueError(f"{csv} needs {keys}")
        for channel in CHANNELS:
            if channel not in data:
                data[channel] = ""
        data = data[keys + list(CHANNELS)].copy()
        if (data[keys] == "").any().any() or not set(data.split).issubset(allowed):
            raise ValueError(f"{csv} has missing identifiers or unsupported split names")
        for name in ["path", *CHANNELS]:
            data[name] = [str((base / p).resolve()) if p not in ("", "-") else p for p in data[name]]
        if (data.path == "-").any():
            raise ValueError(f"{csv} has an empty image path")
        frames.append(data[(data[list(CHANNELS)] != "").any(axis=1)])
    table = pd.concat(frames, ignore_index=True)
    # Merge complementary masks only for exactly the same registered source.
    merged = []
    for path, same in table.groupby("path", sort=False):
        joined = dict(path=path)
        for name in ["image", "patient", "split", *CHANNELS]:
            values = same[name].unique()
            values = [s for s in values if s != ""]
            if len(values) > 1:
                raise ValueError(f"Conflicting {name} for {path}")
            joined[name] = values[0] if values else ""
        merged.append(joined)
    table = pd.DataFrame(merged, columns=keys+list(CHANNELS))
    if (table.empty or table.image.duplicated().any() or
            table.groupby("patient").split.nunique().max() > 1):
        raise ValueError("Annotation splits are empty or share image IDs or patient groups")
    return table


@lru_cache(maxsize=3)
def registered_masks(path, masks):
    photo, size, box = native_photo(path)
    rgb = np.asarray(photo)
    targets = np.zeros((len(CHANNELS), *rgb.shape[:2]), dtype=bool)
    known = np.asarray([name != "" for name in masks], dtype=bool)
    for k, path in enumerate(masks):
        if path in ("", "-"):
            continue
        with Image.open(path) as mask:
            if mask.size != size:
                raise ValueError(f"Mask geometry does not match the original image: {path}")
            raw = mask.convert("L")
            cropped = np.asarray(raw.crop(box)) > 0
            # Confirm all annotated pixels survived the native crop.
            if cropped.sum() != np.count_nonzero(np.asarray(raw)):
                raise ValueError(f"The retinal crop excludes annotated pixels: {path}")
            targets[k] = cropped
    return rgb, targets, known


def green_plane(rgb, mode):
    if mode == "green-clahe":
        # CLAHE always operates on the original green plane, including its background mask.
        green = np.repeat(rgb[..., 1:2], 3, axis=-1)
        return prepare_input(green, mode)[..., :1]
    return rgb[..., 1:2]


def tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)).copy()).float().div_(255)


@lru_cache(maxsize=2)
def patch_source(path, masks, patch, mode):
    rgb, targets, known = registered_masks(path, masks)
    green = pad_array(green_plane(rgb, mode), patch)
    rgb = pad_array(rgb, patch)
    targets = np.stack([pad_array(mask, patch) for mask in targets])
    components = []
    for k, mask in enumerate(targets):
        if k == len(CHANNELS)-1:
            coords = np.argwhere(mask)[::128]
        else:
            labels, count = ndimage.label(mask)
            coords = np.asarray(ndimage.center_of_mass(mask, labels, range(1, count+1)), dtype=float)
        components.append(np.rint(coords).astype(int).reshape(-1, 2))
    return rgb, green, targets, known, components, rgb.max(axis=2) > 12


class SegmentationPatches(Dataset):
    def __init__(self, rows, patch, count, seed, mode, augment):
        self.rows = list(rows.itertuples(index=False))
        self.patch, self.count, self.seed, self.mode = patch, count, seed, mode
        self.augment = augment
        self.epoch = 0
        self.order = np.arange(len(self.rows))
        if not self.rows:
            raise ValueError("No eligible annotation rows")

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.order = np.random.default_rng(seed_for(self.seed, epoch, "eye-order")).permutation(len(self.rows))

    def __len__(self):
        return len(self.rows)*self.count

    def __getitem__(self, i):
        row = self.rows[self.order[i//self.count]]
        masks = tuple(getattr(row, name) for name in CHANNELS)
        rgb, green, targets, known, components, field = patch_source(row.path, masks, self.patch, self.mode)
        rng = np.random.default_rng(seed_for(self.seed, self.epoch if self.augment else 0, row.image, i))
        p = self.patch
        h, w = field.shape
        present = [k for k, coords in enumerate(components) if len(coords)]
        if present and i%self.count%2 == 0:
            k = present[(i%self.count//2) % len(present)]
            center = components[k][rng.integers(len(components[k]))]
            y, x = np.clip(center-rng.integers(p//4, 3*p//4, size=2), 0, (h-p, w-p))
            if not targets[k, y:y+p, x:x+p].any():
                y, x = np.clip(center-p//2, 0, (h-p, w-p))
            if not targets[k, y:y+p, x:x+p].any():
                raise ValueError(f"Empty positive sample for {row.image} {CHANNELS[k]}")
        else:
            for _ in range(48):
                y, x = rng.integers((h-p+1, w-p+1))
                if field[y:y+p,x:x+p].mean() > .5:
                    break
            else:
                y, x = np.clip(np.rint(np.argwhere(field).mean(axis=0)).astype(int)-p//2, 0, (h-p,w-p))
        r, g = rgb[y:y+p, x:x+p], green[y:y+p, x:x+p]
        t = targets[:, y:y+p, x:x+p]
        if self.augment and rng.random() < .5:
            r, g, t = r[:, ::-1], g[:, ::-1], t[:, :, ::-1]
        if self.augment and rng.random() < .5:
            r, g, t = r[::-1], g[::-1], t[:, ::-1]
        return tensor(r), tensor(g), torch.from_numpy(t.copy()).float(), torch.from_numpy(known.copy())
