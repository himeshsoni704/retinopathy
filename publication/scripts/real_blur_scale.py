#!/usr/bin/env python3
"""How strong are the synthetic degradations next to real failed photographs? Follows extension 2 of EXTERNAL_TEST_PROTOCOL.md.

Reads the 120 pairs of the Real Fundus set (a good and a failed photograph of the same eye, Deng et al. 2022).
At each point of a grid it finds the added Gaussian blur and the loss of contrast that turn the good photograph into
the failed one, in the sense of matching its texture in three frequency bands (blobs and lines of about 2, 4 and
8 pixels). Camera noise fills the finest band of a blurred photograph, so its level is read there and removed. No
detector is used.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import idrid  # noqa: F401  Puts the repository root on the import path.
from dr.images import field_box
from repeat_photographs import R, at, register, terms

SIGMAS = np.r_[0, .5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16]
BANDS = np.array([1, 2, 4, 8])


def canvas(file):
    im = Image.open(file).convert("RGB")
    im = im.crop(field_box(im, file))
    side = max(im.size)
    square = Image.new("RGB", (side, side))
    square.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return np.asarray(square.resize((1536, 1536), Image.Resampling.LANCZOS))


def texture(g, points):
    """Log rms of four band-pass images, relative to brightness, in a disk of 48 pixels at each point."""
    disk = np.float32(np.hypot(*np.mgrid[-R:R + 1:2, -R:R + 1:2]) <= R)
    disk /= disk.sum()
    mean = cv2.GaussianBlur(g, (0, 0), 24)
    out = []
    for s in BANDS:
        band = ((cv2.GaussianBlur(g, (0, 0), s) - cv2.GaussianBlur(g, (0, 0), 1.6 * s)) / np.maximum(mean, 1)) ** 2
        small = cv2.resize(band, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        rms = cv2.filter2D(small, -1, disk)
        out.append([at(rms, p / 2) for p in points])
    power = np.array(out).T
    noise = np.nanpercentile(power[:, 0], 5)      # the flattest places show only noise, which falls with the band width
    return .5 * np.log(np.maximum(power[:, 1:] - noise / BANDS[1:] ** 2, noise / BANDS[1:] ** 2 / 4))


def study(job):
    folder, name = job
    cv2.setNumThreads(1)
    return compare(canvas(folder / "gt" / name), canvas(folder / "input" / name), name)


def compare(good, poor, name):
    found = register(good, poor, smooth=8)     # both blurred, so that a sharp and a failed photograph give similar features
    if found is None:
        return [dict(pair=name, problem=True)]
    grid = np.stack(np.meshgrid(np.arange(96, 1536, 96), np.arange(96, 1536, 96)), -1).reshape(-1, 2).astype(float)
    moved = terms(grid) @ found[0]
    inside = [cv2.erode(np.uint8(x.max(2) > 12), np.ones((2 * R + 25,) * 2)) for x in (good, poor)]
    use = [i for i in range(len(grid)) if at(inside[0], grid[i]) == 1 and at(inside[1], moved[i]) == 1]
    g, p = (x[..., 1].astype(np.float32) for x in (good, poor))
    real = texture(p, moved[use])
    bank = np.stack([texture(cv2.GaussianBlur(g, (0, 0), s) if s else g, grid[use]) for s in SIGMAS])   # blur, point, band
    gap = real[None] - bank
    gain = np.minimum(gap.mean(2), 0)     # contrast can only be lost
    best = ((gap - gain[..., None]) ** 2).sum(2).argmin(0)
    return [dict(pair=name, x=grid[i][0], y=grid[i][1], sigma=SIGMAS[b], contrast=float(np.exp(gain[b, k])), residual=found[2]["residual"], fine=float(real[k, 0] - bank[0, k, 0])) for k, (i, b) in enumerate(zip(use, best))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="Folder Real_Fundus with gt/ and input/")
    p.add_argument("--points", type=Path, required=True, help="Private output: one row for each grid point")
    p.add_argument("--out", type=Path, required=True, help="Summary table")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    names = sorted(f.name for f in (a.data / "gt").iterdir())
    with ProcessPoolExecutor(a.workers) as pool:
        d = pd.DataFrame(sum(pool.map(study, [(a.data, n) for n in names]), []))
    d.to_csv(a.points, index=False)
    if "problem" in d:
        print("not registered:", int(d.problem.eq(True).sum()))
        d = d[~d.problem.eq(True)]
    each = d.groupby("pair")[["sigma", "contrast"]].median()
    rows = []
    for unit, t in (("location", d), ("photograph median", each)):
        for column, marks in (("sigma", (2, 6)), ("contrast", (.7, .25))):
            v = t[column]
            worse = [float((v >= m).mean() if column == "sigma" else (v <= m).mean()) for m in marks]
            rows.append(dict(unit=unit, measure=column, n=len(v), pairs=d.pair.nunique(), **{f"p{q}": float(np.percentile(v, q)) for q in (5, 25, 50, 75, 95)}, moderate=marks[0], severe=marks[1], share_at_least_moderate=worse[0], share_at_least_severe=worse[1]))
    spread = d.groupby("pair").sigma.quantile(.9) - d.groupby("pair").sigma.quantile(.1)
    rows.append(dict(unit="range within a photograph (10th to 90th percentile)", measure="sigma", n=len(spread), pairs=len(spread), **{f"p{q}": float(np.percentile(spread, q)) for q in (5, 25, 50, 75, 95)}))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    bins = [dict(measure="sigma", value=float(v), share=float((d.sigma == v).mean())) for v in SIGMAS]
    bins += [dict(measure="contrast", value=float(v), share=float(((d.contrast > v - .05) & (d.contrast <= v + .05)).mean())) for v in np.arange(.15, 1, .1)]
    pd.DataFrame(bins).to_csv(a.out.with_name(a.out.stem + "_histogram.csv"), index=False)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
