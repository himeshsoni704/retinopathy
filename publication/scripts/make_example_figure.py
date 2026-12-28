#!/usr/bin/env python3
"""Show one real haemorrhage under each matched pair of views (Figure 2).

Needs the IDRiD images, prepared as canvases (npz with `im` and `masks`), and the
study package `dr`. IDRiD is CC BY 4.0, so a published crop must credit it.
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle
from PIL import Image
from scipy import ndimage as ndi

from figstyle import FAMILY, FAMILIES, NAMES, plt, save
import idrid  # noqa: F401  Puts the repository root on the import path.
from dr.blur_evidence import spatial
from dr.images import degrade, seed_for
from dr.local_blur import apply_disk, control_center

RADIUS = 48


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canvases", type=Path, required=True)
    p.add_argument("--image", type=int, required=True)
    p.add_argument("--component", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    z = np.load(a.canvases / f"canvas_{a.image:02d}.npz")
    im, masks = z["im"], z["masks"].astype(bool)
    truth, _ = ndi.label(masks[1])
    target = spatial(np.argwhere(truth == a.component), RADIUS)[0]
    field = ndi.distance_transform_edt(np.pad(im.max(2) > 12, 1))[1:-1, 1:-1]
    nearby = control_center(field, ndi.distance_transform_edt(~masks.any(0)), target, RADIUS)
    middle = (np.array(target) + nearby) // 2
    half = int(np.abs(np.array(target) - nearby).max() / 2 + 58)
    y0, x0 = np.clip(middle - half, 0, im.shape[0] - 2 * half)
    crop = lambda v: v[y0:y0 + 2 * half, x0:x0 + 2 * half]
    low, high = np.percentile(crop(im)[..., 1], [.5, 99.5])
    # Green channel, one brightness stretch taken from the clean crop, so differences between panels are real.
    show = lambda v: np.clip((crop(v)[..., 1].astype(float) - low) / (high - low), 0, 1)
    outline = crop((truth == a.component).astype(float))
    fig, axes = plt.subplots(2, 7, figsize=(7.6, 2.55), gridspec_kw=dict(wspace=.04, hspace=.05))
    seed = seed_for("motion-v1", f"IDRID_{a.image}", a.component)
    for row, (arm, centre) in enumerate((("On target", target), ("Nearby control", nearby))):
        views = [("Clean", im, "#555555")]
        for f in FAMILIES:
            for level, word in ((2, "moderate"), (5, "severe")):
                altered = np.asarray(degrade(Image.fromarray(im), f, level, np.random.default_rng(seed)))
                views.append((f"{NAMES[f]}\n{word}", np.asarray(apply_disk(im, altered, centre, RADIUS)), FAMILY[f]))
        for ax, (title, view, color) in zip(axes[row], views):
            ax.imshow(show(view), cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            if title == "Clean":
                ax.contour(outline, [.5], colors="white", linewidths=.7)
            ax.add_patch(Circle((centre[1] - x0, centre[0] - y0), RADIUS, fill=False, ec="white", lw=1, ls="--"))
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            for side in ax.spines.values():
                side.set(visible=True, color=color, linewidth=1.6)
            if row == 0:
                ax.set_title(title, fontsize=7.8, loc="center", weight="normal")
        axes[row, 0].set_ylabel(arm, fontsize=7.6)
    save(fig, a.out, "figure2_examples")


if __name__ == "__main__":
    main()
