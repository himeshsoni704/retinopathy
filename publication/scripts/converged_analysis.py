#!/usr/bin/env python3
"""Local degradation test for the converged detectors (scripts/detectors.py).

A detection is a 4-connected region with probability of at least 0.5. Regions are ranked by their summed
probability, and the score cut for a false-positive limit is chosen on the 10 selection images. Each
eligible haemorrhage is tested with the degradation on it, at the original nearby location, and at up to three
nearby locations matched for brightness, contrast, dark structure (vessels) and bright structure (exudates).
"""
import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from idrid import SELECT, TEST, canvas, locate
from detectors import build
from dr import blur_replication as rep
from dr.blur_evidence import spatial
from dr.images import degrade, seed_for
from dr.local_blur import apply_disk, control_center
from safe_runs import digest, same_run, write

R, P, LIMITS = 48, rep.P, (1, 2, 4, 8)
TESTED = (1, 4)
RULES = ("overlap", "centroid", "iou10", "iou25")
FAMILIES, LEVELS = ("defocus", "motion", "contrast"), (2, 5)


class Maps:
    """Averaged tile probabilities. Only tiles that touch a changed disk are computed again."""

    def __init__(self, net, im, P=P):
        self.net, self.P, w = net, P, im.shape[0]
        starts = sorted({*range(0, w - P + 1, P * 3 // 4), w - P})
        self.pos = [(y, x) for y in starts for x in starts]
        self.den = np.zeros((w, w), np.float32)
        for y, x in self.pos:
            self.den[y:y + P, x:x + P] += 1
        self.cache = self.tiles(im, self.pos)
        self.total = np.zeros_like(self.den)
        for (y, x), m in zip(self.pos, self.cache):
            self.total[y:y + P, x:x + P] += m
        self.clean = self.total / self.den

    def tiles(self, im, pos):
        out, P = [], self.P
        with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
            for j in range(0, len(pos), 4):
                x = rep.tensor([im[y:y + P, x:x + P] for y, x in pos[j:j + 4]], "cpu").contiguous(memory_format=torch.channels_last)
                out.extend(self.net(x)[:, 0].float().sigmoid().numpy())
        return out

    def changed(self, im, center):
        P = self.P
        use = [i for i, (y, x) in enumerate(self.pos) if y <= center[0] + R and y + P > center[0] - R and x <= center[1] + R and x + P > center[1] - R]
        total = self.total.copy()
        for i, m in zip(use, self.tiles(im, [self.pos[i] for i in use])):
            y, x = self.pos[i]
            total[y:y + P, x:x + P] += m - self.cache[i]
        return total / self.den


def regions(prob):
    """Region labels, sizes, summed probabilities and centres at a pixel threshold of 0.5."""
    lab, n = ndi.label(prob >= .5)
    y, x = np.nonzero(lab)
    j = lab[y, x]
    size = np.bincount(j, minlength=n + 1)
    centre = np.stack([np.bincount(j, weights=c, minlength=n + 1) for c in (y, x)], 1) / np.maximum(size, 1)[:, None]
    return lab, size, np.bincount(j, weights=prob[y, x], minlength=n + 1), np.rint(centre).astype(int)


def overlaps(truth, lab):
    ok = (truth > 0) & (lab > 0)
    if not ok.any():
        return np.zeros((0, 3), int)
    width = int(lab.max()) + 1
    key, n = np.unique(truth[ok].astype(np.int64) * width + lab[ok], return_counts=True)
    return np.c_[key // width, key % width, n][np.argsort(-n, kind="stable")]


def match(found, pairs, truth, area, cut, rule):
    """Greedy one-to-one matching of regions above the cut. Returns matched haemorrhages and their region."""
    size, score, centre = found[1:]
    hits, used = {}, set()
    for k, j, v in pairs:
        if score[j] < cut or k in hits or j in used:
            continue
        if rule.startswith("iou") and v < int(rule[3:]) / 100 * (area[k] + size[j] - v):
            continue
        if rule == "centroid":
            if truth[tuple(centre[j])] != k:
                continue
        hits[int(k)] = int(j)
        used.add(j)
    return hits


def false_positives(found, hits, cut):
    return int((found[2][1:] >= cut).sum()) - len(hits)


def select_cuts(items):
    """Lowest score cut that meets each limit on the selection images (any overlap)."""
    grid = np.unique(np.concatenate([f[2][1:] for _, f, _, _ in items]))
    rows = []
    for cut in grid:
        hits = fp = n = 0
        for truth, found, pairs, area in items:
            h = match(found, pairs, truth, area, cut, "overlap")
            hits, fp, n = hits + len(h), fp + false_positives(found, h, cut), n + len(area) - 1
        rows.append((cut, hits / n, fp / len(items)))
    out = {}
    for limit in LIMITS:
        good = [r for r in rows if r[2] <= limit]
        best = max(good, key=lambda r: (r[1], -r[2]))
        out[str(limit)] = dict(cut=float(best[0]), sensitivity=best[1], fppi=best[2])
    return out


def structure(im):
    """Quarter-size maps of brightness, squared brightness, dark structure and bright structure (green channel)."""
    g = ndi.zoom(im[..., 1].astype(np.float32), .25, order=1)
    return np.stack([g, g ** 2, ndi.black_tophat(g, 5), ndi.white_tophat(g, 5)])


def matched_controls(im, red, field, clear, center, lesion, count=3):
    """Up to `count` separate disks, 2 to 4 radii away, whose tissue looks most like that around the haemorrhage."""
    maps, r = structure(im), R // 4
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    disk = (yy ** 2 + xx ** 2 <= r ** 2).astype(np.float32)
    keep = 1 - ndi.zoom(red.astype(np.float32), .25, order=1)     # red lesions do not count as background
    weight = np.maximum(fftconvolve(keep, disk, "same"), 1)
    f = np.stack([fftconvolve(m * keep, disk, "same") / weight for m in maps])
    f = np.stack([f[0], np.sqrt(np.maximum(f[1] - f[0] ** 2, 0)), f[2], f[3]])
    h = f.shape[1]
    gy, gx = np.mgrid[:h, :h] * 4
    d2 = (gy - center[0]) ** 2 + (gx - center[1]) ** 2
    ok = (d2 >= (2 * R) ** 2) & (d2 <= (4 * R) ** 2) & (field[::4, ::4] > R) & (clear[::4, ::4] > R)
    inside = field[::4, ::4] > R
    scale = f[:, inside].std(1)
    here = f[:, center[0] // 4, center[1] // 4]
    gap = (((f - here[:, None, None]) / scale[:, None, None]) ** 2).sum(0)
    gap[~ok] = np.inf
    chosen = []
    while len(chosen) < count and np.isfinite(gap.min()):
        y, x = np.unravel_index(gap.argmin(), gap.shape)
        chosen.append(((int(y * 4), int(x * 4)), float(np.sqrt(gap[y, x]))))
        gap[(gy - y * 4) ** 2 + (gx - x * 4) ** 2 < (2 * R) ** 2] = np.inf
    return chosen, lambda c: float(np.sqrt((((f[:, c[0] // 4, c[1] // 4] - here) / scale) ** 2).sum()))


def degraded_near(photo, im, family, level, seed, centers, whole):
    """The degraded photograph, correct in and around the given disks. Motion depends on the haemorrhage, so it is local."""
    if family != "motion":
        return whole[family, level]
    out = im.copy()
    for y, x in centers:
        a = np.s_[max(0, y - R - 24):y + R + 25, max(0, x - R - 24):x + R + 25]
        out[a] = np.asarray(degrade(Image.fromarray(im[a]), family, level, np.random.default_rng(seed)))
    return out


def study(job):
    k, files, arch, checkpoint, cuts, out, short = job
    target = out / f"photograph-{k}.json"
    if target.exists():
        return
    torch.set_num_threads(1)
    net = build(arch)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net = net.eval().to(memory_format=torch.channels_last)
    photo, masks = canvas(files, k) if isinstance(files, dict) else files(k)
    im, masks = np.asarray(photo), np.asarray(masks, bool)
    truth, n = ndi.label(masks[1])
    area, boxes = np.bincount(truth.ravel(), minlength=n + 1), ndi.find_objects(truth)
    maps = Maps(net, im)
    found = regions(maps.clean)
    pairs = overlaps(truth, found[0])
    clean, hit = [], {}
    for limit, c in cuts.items():
        for rule in RULES:
            h = match(found, pairs, truth, area, c["cut"], rule)
            clean.append(dict(limit=int(limit), rule=rule, hits=len(h), fp=false_positives(found, h, c["cut"]), annotated=n))
            if int(limit) in (TESTED[:1] if short else TESTED):
                hit[int(limit), rule] = h
    # Ranked regions for the precision-recall curve.
    ranked = []
    for rule in ("overlap", "iou25"):
        h = {j: a for a, j in match(found, pairs, truth, area, 0, rule).items()}
        ranked += [dict(rule=rule, score=float(found[2][j]), correct=j in h) for j in range(1, len(found[1]))]
    whole = {(f, l): np.asarray(degrade(photo, f, l, np.random.default_rng(seed_for("motion-whole", k)))) for f in FAMILIES for l in LEVELS}
    globals_ = []
    for (f, l), view in ({} if short else whole).items():
        g = regions(Maps(net, view).clean)
        gp = overlaps(truth, g[0])
        for (limit, rule), h in hit.items():
            now = match(g, gp, truth, area, cuts[str(limit)]["cut"], rule)
            globals_.append(dict(family=f, level=l, limit=limit, rule=rule, clean=len(h), kept=len(set(h) & set(now)), fp=false_positives(g, now, cuts[str(limit)]["cut"])))
    field = ndi.distance_transform_edt(np.pad(im.max(2) > 12, 1))[1:-1, 1:-1]
    clear = ndi.distance_transform_edt(~masks.any(0))
    views = []
    for a in sorted(set().union(*hit.values())):
        s = boxes[a - 1]
        points = np.argwhere(truth[s] == a) + [q.start for q in s]
        center = spatial(points, R)[0]
        near = control_center(field, clear, center, R) if field[center] > R else None
        if near is None:
            continue
        same, gap = matched_controls(im, masks.any(0), field, clear, center, a, 0 if short else 3)
        arms = [("target", center), ("nearby", near)] + [("matched", c) for c, _ in same]
        for f in FAMILIES:
            seed = seed_for("motion-v1", f"IDRID_{k}", a)
            for l in LEVELS:
                altered = degraded_near(photo, im, f, l, seed, [c for _, c in arms], whole)
                kept = {}
                for arm, c in arms:
                    g = regions(maps.changed(np.asarray(apply_disk(im, altered, c, R)), c))
                    gp = overlaps(truth, g[0])
                    for (limit, rule), h in hit.items():
                        if a in h:
                            now = match(g, gp, truth, area, cuts[str(limit)]["cut"], rule)
                            kept.setdefault((limit, rule), {}).setdefault(arm, []).append(int(a in now))
                for (limit, rule), v in kept.items():
                    views.append(dict(haemorrhage=int(a), area=int(area[a]), family=f, level=l, limit=limit, rule=rule, target=v["target"][0], nearby=v["nearby"][0],
                                      matched=float(np.mean(v["matched"])) if "matched" in v else None, matched_n=len(v.get("matched", [])),
                                      gap_nearby=gap(near), gap_matched=float(np.mean([d for _, d in same])) if same else None,
                                      score=float(found[2][hit[limit, rule][a]]), cut=cuts[str(limit)]["cut"]))
    write(target, json.dumps(dict(photograph=k, clean=clean, ranked=ranked, whole=globals_, views=views)))
    print(k, len(views), flush=True)


class Saved:
    """Photograph and masks written by refined_masks.py."""

    def __init__(self, folder, k):
        self.file = Path(folder) / f"canvas_{k:02d}.npz"

    def __call__(self, k):
        with np.load(self.file) as z:
            return Image.fromarray(z["im"]), z["masks"]


def selection_item(job):
    k, files, arch, checkpoint = job
    torch.set_num_threads(1)
    net = build(arch)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    photo, masks = canvas(files, k) if isinstance(files, dict) else files(k)
    truth, n = ndi.label(np.asarray(masks[1], bool))
    found = regions(Maps(net.eval().to(memory_format=torch.channels_last), np.asarray(photo)).clean)
    return truth, found, overlaps(truth, found[0]), np.bincount(truth.ravel(), minlength=n + 1)


def run(files, arch, checkpoint, out, workers, short=False):
    """A short run tests only the limit of 1 and the nearby control. It is used for the refined masks."""
    same_run(out, "photograph-*.json", arch=arch, checkpoint=digest(checkpoint), short=short)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        if not (out / "cuts.json").exists():
            items = list(pool.map(selection_item, [(k, files[k], arch, checkpoint) for k in sorted(SELECT)]))
            write(out / "cuts.json", json.dumps(select_cuts(items), indent=1))
        cuts = json.loads((out / "cuts.json").read_text())
        list(pool.map(study, [(k, files[k], arch, checkpoint, cuts, out, short) for k in TEST]))
    return cuts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="Folder with the extracted IDRiD segmentation subset")
    source.add_argument("--refined", help="Folder written by refined_masks.py. Runs the short version; copy cuts.json into --out first to keep the score cuts.")
    p.add_argument("--arch", choices=["unet34", "fpn50"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    print(json.dumps(run({k: Saved(a.refined, k) for k in SELECT | set(TEST)} if a.refined else locate(a.data), a.arch, a.checkpoint, a.out, a.workers, bool(a.refined)), indent=1))


if __name__ == "__main__":
    main()
