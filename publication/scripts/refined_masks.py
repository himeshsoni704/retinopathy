"""Align the refined IDRiD masks (Zenodo 10.5281/zenodo.18676805, CC BY 4.0) with the study canvas.

The release holds 1024-pixel crops. Each crop is registered to the canvas made from the original photograph
with matched image features and an affine transform, and the haemorrhage (label 127) and microaneurysm
(label 255) masks are moved with it. The canvases contain images, so keep the output private.
Needs opencv-python-headless.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from idrid import canvas, locate

HAEMORRHAGE, MICROANEURYSM = 127, 255


def index(folder, kind):
    """Map each photograph number to its file in the Images or Labels folders."""
    return {int(re.search(r"\d+", f.stem)[0]): f for part in ("Train", "Test") for f in sorted((Path(folder) / part / kind).iterdir())}


def transform(crop, target):
    """Affine transform from the crop to the canvas, number of agreeing points and their median error in pixels."""
    import cv2
    scale = target.shape[0] / crop.shape[0]
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    sift, even = cv2.SIFT_create(4000), cv2.createCLAHE(3, (16, 16))
    (p, d), (q, e) = (sift.detectAndCompute(even.apply(v[..., 1]), None) for v in (big, target))
    good = [a for a, b in cv2.BFMatcher().knnMatch(d, e, 2) if a.distance < .75 * b.distance]
    a, b = np.float32([p[m.queryIdx].pt for m in good]), np.float32([q[m.trainIdx].pt for m in good])
    t, keep = cv2.estimateAffine2D(a, b, ransacReprojThreshold=2)
    keep = keep[:, 0] > 0
    error = np.linalg.norm(a[keep] @ t[:, :2].T + t[:, 2] - b[keep], axis=1)
    return t @ np.diag([scale, scale, 1.]), int(keep.sum()), float(np.median(error))


def main():
    import cv2
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="Folder with the extracted IDRiD segmentation subset")
    p.add_argument("--release", required=True, help="Folder with the extracted Train and Test folders of the refined release")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    files, images, labels, log = locate(a.data), index(a.release, "Images"), index(a.release, "Labels"), []
    for k in sorted(images):
        photo, old = canvas(files[k], k)
        im, label = np.asarray(photo), cv2.imread(str(labels[k]), cv2.IMREAD_GRAYSCALE)
        t, points, error = transform(cv2.cvtColor(cv2.imread(str(images[k])), cv2.COLOR_BGR2RGB), im)
        masks = np.stack([cv2.warpAffine((label == v).astype(np.uint8) * 255, t, im.shape[1::-1], flags=cv2.INTER_LINEAR) > 127 for v in (MICROANEURYSM, HAEMORRHAGE)])
        np.savez_compressed(a.out / f"canvas_{k:02d}.npz", im=im, masks=masks)
        log.append(dict(photograph=k, points=points, median_error=error, original_pixels=int(np.asarray(old[1], bool).sum()), refined_pixels=int(masks[1].sum())))
    (a.out / "registration.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
