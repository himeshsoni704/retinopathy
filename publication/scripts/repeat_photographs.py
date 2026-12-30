#!/usr/bin/env python3
"""Real loss of detail: repeat photographs of the same eye. Follows extension 2 of EXTERNAL_TEST_PROTOCOL.md.

Step 1, `pairs`, uses no detector: it registers each candidate pair, links the haemorrhages that the annotators
marked in both photographs, and measures the fine detail around each of them in both.
Step 2, `measure`, records the size of every marked haemorrhage and the fine detail on it and at the nearby location.
Step 3, `detect`, runs one detector and records which haemorrhages it finds: with --pairs on the photographs that
have linked haemorrhages, without it on every photograph with a marked haemorrhage.
All read the canvases of external_data.py. The outputs name photographs and stay private.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import idrid  # noqa: F401  Puts the repository root on the import path.
from safe_runs import digest, same_run, write

R, LINK, INLIERS = 48, 15, 25


def features(im, smooth=0):
    """SIFT features of the contrast-normalized green channel at half the canvas size."""
    im = cv2.GaussianBlur(im, (0, 0), smooth) if smooth else im
    g = cv2.resize(im[..., 1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32)
    base = cv2.GaussianBlur(g, (0, 0), 14)
    level = np.sqrt(cv2.GaussianBlur((g - base) ** 2, (0, 0), 24)) + (.5 if smooth else 2)
    inside = cv2.erode(np.uint8(cv2.resize(im.max(2), g.shape[::-1], interpolation=cv2.INTER_AREA) > 12), np.ones((25, 25)))
    points, d = cv2.SIFT_create(3000, contrastThreshold=.015).detectAndCompute(np.uint8(np.clip(128 + 45 * (g - base) / level, 0, 255)), inside)
    if d is None:
        return np.zeros((0, 2), np.float32), None
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6)).astype(np.float32)
    return np.float32([p.pt for p in points]) * 2 + .5, d


def terms(p):
    x, y = (np.atleast_2d(p) / 768 - 1).T
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)


def register(a, b, smooth=0):
    """Second-order polynomial maps between two photographs, from matched features. None if they cannot be registered."""
    (pa, da), (pb, db) = features(a, smooth), features(b, smooth)
    if min(len(pa), len(pb)) < INLIERS:
        return None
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


def measure(job):
    from dr.blur_evidence import spatial
    from dr.local_blur import control_center
    root, name = job
    cv2.setNumThreads(1)
    im, masks = load(root, name)
    truth, n = ndi.label(masks[1])
    if not n:
        return []
    fine = detail(im, masks)
    field = ndi.distance_transform_edt(np.pad(im.max(2) > 12, 1))[1:-1, 1:-1]
    clear = ndi.distance_transform_edt(~masks.any(0))
    area, boxes, rows = np.bincount(truth.ravel()), ndi.find_objects(truth), []
    for a in range(1, n + 1):
        s = boxes[a - 1]
        c = spatial(np.argwhere(truth[s] == a) + [q.start for q in s], R)[0]
        near = control_center(field, clear, c, R) if field[c] > R else None
        rows.append(dict(photograph=name, haemorrhage=a, area=int(area[a]), detail=at(fine, c[::-1]), nearby=at(fine, near[::-1]) if near is not None else float("nan")))
    return rows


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
    write(out / f"{name}.json", json.dumps(dict(photograph=name, hits=hits, peak=[float(x) for x in peak])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["pairs", "measure", "detect"])
    p.add_argument("--canvases", type=Path, required=True, help="Folder with one .npz canvas for each photograph")
    p.add_argument("--pairs", type=Path, help="pairs: list of [name, name]. detect: the output of that step")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arch", choices=["unet34", "fpn50"])
    p.add_argument("--checkpoint")
    p.add_argument("--cuts", type=Path, help="used_cuts.json of the external test of this detector")
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.step == "pairs" and not a.pairs:
        p.error("pairs needs --pairs")
    if a.step == "detect" and not (a.arch and a.checkpoint and a.cuts):
        p.error("detect needs --arch, --checkpoint and --cuts")
    pairs = json.loads(a.pairs.read_text()) if a.pairs else None
    every = sorted(f.stem for f in a.canvases.glob("*.npz"))
    if a.step == "measure":
        with ProcessPoolExecutor(a.workers) as pool:
            pd.DataFrame(sum(pool.map(measure, [(a.canvases, n) for n in every]), [])).to_csv(a.out, index=False)
        return
    if a.step == "pairs":
        with ProcessPoolExecutor(a.workers) as pool:
            rows = list(pool.map(pair, [(a.canvases, *x) for x in pairs]))
        a.out.write_text(json.dumps(rows))
        return
    cuts = json.loads(a.cuts.read_text())
    same_run(a.out, "*.json", arch=a.arch, checkpoint=digest(a.checkpoint), patch=a.patch, cuts=cuts, pairs=digest(a.pairs) if a.pairs else None)
    write(a.out / "used_cuts.json", json.dumps(cuts))
    names = sorted({x[k] for x in pairs if x.get("links") for k in "ab"}) if pairs else [n for n in every if load(a.canvases, n)[1][1].any()]
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(detect, [(a.canvases, n, a.arch, a.checkpoint, cuts, a.patch, a.out) for n in names]))
    print("DONE", a.arch, len(names))


if __name__ == "__main__":
    main()
