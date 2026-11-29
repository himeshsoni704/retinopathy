"""Spatially registered token extraction from frozen heatmaps and CNN layers."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

from .attention_model import GRID, LESIONS, TILES
from .ma_native import infer_replacement, native_photo, restore_ma
from .specialists import CHANNELS, Specialist, heatmaps

GROUPS = 8


def grid_cell(position, size):
    # Match numpy.array_split, including canvases with non-divisible dimensions.
    return np.searchsorted(np.cumsum([len(p) for p in np.array_split(np.arange(size), GRID)]),
                           position, side="right").clip(0, GRID - 1)


class EncoderPool:
    """Pool shallow and deep feature samples into the common square field."""

    def __init__(self, layers, side, height, width, stack):
        self.side = side
        self.height, self.width = height, width
        self.values = {}
        self.sums = np.zeros((len(layers), TILES, GROUPS), np.float64)
        self.counts = np.zeros((len(layers), TILES), np.int64)
        for index, layer in enumerate(layers):
            def capture(_module, _args, out, index=index):
                # Channel groups preserve distinctions without retaining large activation maps.
                out = out.float().movedim(1, -1)
                self.values[index] = torch.nn.functional.adaptive_avg_pool1d(
                    out.reshape(-1, 1, out.shape[-1]), GROUPS
                ).reshape(*out.shape[:-1], GROUPS).cpu().numpy()
            handle = layer.register_forward_hook(capture)
            stack.callback(handle.remove)

    def __call__(self, locations, patch):
        for index, value in self.values.items():
            _, h, w, _ = value.shape
            dy = (np.arange(h) + .5) * patch / h
            dx = (np.arange(w) + .5) * patch / w
            for (y, x), activation in zip(locations, value, strict=True):
                yy, xx = y + dy, x + dx
                valid = (yy[:, None] < self.height) & (xx[None, :] < self.width)
                rows = grid_cell(yy + (self.side-self.height)//2, self.side)
                cols = grid_cell(xx + (self.side-self.width)//2, self.side)
                cell = (rows[:, None]*GRID + cols)[valid]
                np.add.at(self.sums[index], cell, activation[valid])
                np.add.at(self.counts[index], cell, 1)
        self.values.clear()

    def output(self):
        return (self.sums / self.counts.clip(1)[..., None]).transpose(1, 0, 2).reshape(TILES, -1)


def raster_tokens(image, maps, features):
    image = np.asarray(image)
    field = image.max(axis=2) > 12
    rgb = image.astype(np.float32) / 255
    gray = rgb @ np.array([.299, .587, .114], np.float32)
    valid_interior = ndimage.binary_erosion(field)
    laplace = ndimage.laplace(gray)
    gradient = np.hypot(ndimage.sobel(gray, axis=0), ndimage.sobel(gray, axis=1))
    residual = gray - ndimage.median_filter(gray, size=3)
    saturation = (rgb.max(-1)-rgb.min(-1)) / rgb.max(-1).clip(1e-6)
    bios = np.zeros((len(LESIONS), TILES, 4 + 2*GROUPS), np.float32)
    degradation = np.zeros((TILES, 9), np.float32)
    fractions = np.zeros(TILES, np.float32)
    bounds = [np.r_[0, np.cumsum([len(p) for p in np.array_split(np.arange(n), GRID)])]
              for n in gray.shape]
    for cell in range(TILES):
        y, x = divmod(cell, GRID)
        tile = np.s_[bounds[0][y]:bounds[0][y+1], bounds[1][x]:bounds[1][x+1]]
        support = field[tile]
        fractions[cell] = support.mean()
        if not support.any():
            continue
        interior = valid_interior[tile]
        if not interior.any():
            interior = support
        intensity = gray[tile][support]
        degradation[cell] = (
            laplace[tile][interior].var(), gradient[tile][interior].mean(),
            intensity.std(), intensity.mean(), (intensity < .15).mean(),
            (intensity > .85).mean(), saturation[tile][support].mean(),
            np.median(np.abs(residual[tile][interior])), fractions[cell],
        )
        for index, lesion in enumerate(LESIONS):
            heat = maps[lesion][tile]
            values = heat[support]
            peaks = (heat == ndimage.maximum_filter(heat, size=5)) & (heat >= .5) & support
            bios[index, cell, :4] = (values.max(), values.mean(), (values >= .5).mean(), peaks.mean())
            bios[index, cell, 4:] = features[lesion][cell]
    if not all(np.isfinite(a).all() for a in (bios, degradation, fractions)):
        raise FloatingPointError("Nonfinite regional features")
    return dict(bio=bios, deg=degradation, field=fractions)


class Extractor:
    def __init__(self, paths, native, device, batch, canvas):
        self.device, self.batch, self.canvas = device, batch, canvas
        self.models = {}
        for path in paths:
            ck = torch.load(Path(path), map_location="cpu", weights_only=True)
            kind = ck["kind"]
            if kind in self.models or ck["canvas"] != canvas:
                raise ValueError("Duplicate specialist or specialist canvas mismatch")
            model = Specialist(kind, ck["arch"])
            model.load_state_dict(ck.pop("state"))
            self.models[kind] = model.eval(), ck["patch"]
        if set(self.models) != {"red", "bright", "vessel"}:
            raise ValueError("The pipeline requires frozen red, bright and vessel specialists")
        self.native = restore_ma(native, torch.device("cpu")) if native else None

    def maps(self, photo, path, perturbation=None, *, features=True, red_only=False):
        maps, pooled = {}, {}
        for kind, (model, patch) in self.models.items():
            if red_only and kind != "red":
                continue
            model.to(self.device)
            try:
                with ExitStack() as stack:
                    pool = (EncoderPool((model.encoder[0], model.encoder[-1]), self.canvas,
                                        self.canvas, self.canvas, stack) if features else None)
                    values = heatmaps(model, photo, patch, self.batch, self.device, observe=pool)
                    for lesion, score in zip(CHANNELS[kind], values, strict=True):
                        maps[lesion] = score
                        if pool is not None:
                            pooled[lesion] = pool.output()
            finally:
                model.to("cpu")
        if self.native is not None:
            model, ck = self.native
            model.to(self.device)
            try:
                with ExitStack() as stack:
                    native, _, _ = native_photo(path)
                    w, h = native.size
                    pool = (EncoderPool((model.detail, model.stages[-1]), max(w, h),
                                        h, w, stack) if features else None)
                    maps["ma"] = infer_replacement(model, ck, photo, self.device, self.batch,
                                                   path, perturbation, observe=pool)
                    if pool is not None:
                        pooled["ma"] = pool.output()
            finally:
                model.to("cpu")
        if not all(np.isfinite(x).all() for x in maps.values()):
            raise FloatingPointError(f"Nonfinite biomarker heatmap for {path}")
        return maps, pooled
