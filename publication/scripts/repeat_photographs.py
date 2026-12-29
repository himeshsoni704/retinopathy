#!/usr/bin/env python3
"""Real loss of detail: repeat photographs of the same eye. Follows extension 2 of EXTERNAL_TEST_PROTOCOL.md.

Step 1, `pairs`, uses no detector: it registers each candidate pair, links the haemorrhages that the annotators
marked in both photographs, and measures the fine detail around each of them in both.
Step 2, `detect`, runs one detector on every photograph of these pairs and records which haemorrhages it finds.
Both read the canvases of external_data.py. The outputs name photographs and stay private.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

R, LINK, INLIERS = 48, 15, 25


def features(im, smooth=0):
    """SIFT features of the contrast-normalized green channel at half the canvas size."""
    im = cv2.GaussianBlur(im, (0, 0), smooth) if smooth else im
    g = cv2.resize(im[..., 1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32)
    base = cv2.GaussianBlur(g, (0, 0), 14)
    level = np.sqrt(cv2.GaussianBlur((g - base) ** 2, (0, 0), 24)) + (.5 if smooth else 2)
    inside = cv2.erode(np.uint8(cv2.resize(im.max(2), g.shape[::-1], interpolation=cv2.INTER_AREA) > 12), np.ones((25, 25)))
    points, d = cv2.SIFT_create(3000, contrastThreshold=.015).detectAndCompute(np.uint8(np.clip(128 + 45 * (g - base) / level, 0, 255)), inside)
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6)).astype(np.float32)
    return np.float32([p.pt for p in points]) * 2 + .5, d


def terms(p):
    x, y = (np.atleast_2d(p) / 768 - 1).T
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)


def register(a, b, smooth=0):
    """Second-order polynomial maps between two photographs, from matched features. None if they cannot be registered."""
    (pa, da), (pb, db) = features(a, smooth), features(b, smooth)
    m = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < .75 * y.distance]
    if len(m) < INLIERS:
        return None
    p, q = pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]]
    h, good = cv2.findHomography(p, q, cv2.RANSAC, 12, maxIters=5000)
    if h is None or good.sum() < INLIERS:
        return None
    good = good.ravel() > 0
    for _ in range(3):
        c = np.linalg.lstsq(terms(p[good]), q[good], rcond=None)[0]
        error = np.linalg.norm(terms(p) @ c - q, axis=1)
        good = error < 8
        if good.sum() < INLIERS:
            return None
    back = np.linalg.lstsq(terms(q[good]), p[good], rcond=None)[0]
    scale = np.sqrt(abs(np.linalg.det(c[1:3])))
    return c, back, dict(inliers=int(good.sum()), residual=float(np.median(error[good])), scale=float(scale / 768))


def detail(im, masks):
    """Relative fine detail in a disk of 48 pixels, without lesions: rms of a 1 to 2.5 pixel band over the mean brightness."""
    g = im[..., 1].astype(np.float32)
    band = (cv2.GaussianBlur(g, (0, 0), 1) - cv2.GaussianBlur(g, (0, 0), 2.5)) ** 2
    use = np.float32((im.max(2) > 12) & (ndi.distance_transform_edt(~masks.any(0)) > 6))
    disk = np.float32(np.hypot(*np.mgrid[-R:R + 1, -R:R + 1]) <= R)
    n, e, s = (cv2.filter2D(v, -1, disk, borderType=cv2.BORDER_CONSTANT) for v in (use, band * use, g * use))
    ok = n > .3 * disk.sum()
    out = np.full(g.shape, np.nan, np.float32)
    out[ok] = np.log(np.sqrt(e[ok] / n[ok]) / (s[ok] / n[ok]))
    return out


def lesions(mask):
    truth, n = ndi.label(mask)
    return np.array(ndi.center_of_mass(truth > 0, truth, range(1, n + 1))).reshape(-1, 2)[:, ::-1], np.bincount(truth.ravel(), minlength=n + 1)[1:]


def at(m, p):
    x, y = np.round(p).astype(int)
    return float(m[y, x]) if 0 <= x < m.shape[1] and 0 <= y < m.shape[0] else float("nan")


def load(root, name):
    with np.load(root / f"{name}.npz") as z:
        return z["im"], z["masks"]


def pair(job):
    root, a, b = job
    cv2.setNumThreads(1)
    (ia, ma), (ib, mb) = load(root, a), load(root, b)
    found = register(ia, ib)
    if found is None:
        return dict(a=a, b=b, problem="not registered")
    c, back, info = found
    da, db = detail(ia, ma), detail(ib, mb)
    grid = np.stack(np.meshgrid(np.arange(96, 1536, 96), np.arange(96, 1536, 96)), -1).reshape(-1, 2).astype(float)
    field = np.array([at(db, t) - at(da, p) for p, t in zip(grid, terms(grid) @ c)])
    (pa, na), (pb, nb) = lesions(ma[1]), lesions(mb[1])
    links = []
    if len(pa) and len(pb):
        ab = np.linalg.norm((terms(pa) @ c)[:, None] - pb[None], axis=2)
        ba = np.linalg.norm(pa[:, None] - (terms(pb) @ back)[None], axis=2)
        d = np.maximum(ab, ba)
        for i in range(len(pa)):
            j = int(d[i].argmin())
            size = np.sqrt(max(na[i], nb[j]) / np.pi)
            if d[:, j].argmin() == i and d[i, j] <= max(LINK, size) and .25 <= na[i] / nb[j] <= 4:
                links.append(dict(a=i + 1, b=j + 1, area_a=int(na[i]), area_b=int(nb[j]), distance=float(d[i, j]), detail_a=at(da, pa[i]), detail_b=at(db, pb[j])))
    return dict(a=a, b=b, **info, field=float(np.nanmedian(field)), marked_a=len(pa), marked_b=len(pb), links=links)


def detect(job):
    from external_test import RULES, clean_pass, detector
    from converged_analysis import match
    root, name, arch, checkpoint, cuts, patch, out = job
    if (out / f"{name}.json").exists():
        return
    im, masks = load(root, name)
    maps, truth, found, pairs, area = clean_pass(detector(arch, checkpoint, patch), im, masks, patch)
    hits = {f"{label}/{rule}": sorted(int(k) for k in match(found, pairs, truth, area, cut, rule)) for label, cut in cuts.items() for rule in RULES}
    peak = ndi.maximum(maps.clean, truth, range(1, len(area))) if len(area) > 1 else []
    (out / f"{name}.json").write_text(json.dumps(dict(photograph=name, hits=hits, peak=[float(x) for x in peak])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["pairs", "detect"])
    p.add_argument("--canvases", type=Path, required=True, help="Folder with one .npz canvas for each photograph")
    p.add_argument("--pairs", type=Path, required=True, help="pairs: list of [name, name]. detect: the output of the first step")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arch", choices=["unet34", "fpn50"])
    p.add_argument("--checkpoint")
    p.add_argument("--cuts", type=Path, help="used_cuts.json of the external test of this detector")
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    pairs = json.loads(a.pairs.read_text())
    if a.step == "pairs":
        with ProcessPoolExecutor(a.workers) as pool:
            rows = list(pool.map(pair, [(a.canvases, *x) for x in pairs]))
        a.out.write_text(json.dumps(rows))
        return
    a.out.mkdir(parents=True, exist_ok=True)
    cuts = json.loads(a.cuts.read_text())
    (a.out / "used_cuts.json").write_text(json.dumps(cuts))
    names = sorted({x[k] for x in pairs if x.get("links") for k in "ab"})
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(detect, [(a.canvases, n, a.arch, a.checkpoint, cuts, a.patch, a.out) for n in names]))
    print("DONE", a.arch, len(names))


if __name__ == "__main__":
    main()
