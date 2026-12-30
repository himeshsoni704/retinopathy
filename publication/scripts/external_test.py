#!/usr/bin/env python3
"""External test of the location effect. Follows EXTERNAL_TEST_PROTOCOL.md.

The detectors, their main score cut and every degradation come from the IDRiD study unchanged. Each photograph
gives at most 10 haemorrhages per score cut and matching rule, taken in a fixed random order.
"""
import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi

from converged_analysis import FAMILIES, LEVELS, R, Maps, degraded_near, false_positives, match, matched_controls, overlaps, regions, select_cuts
from detectors import Reduced, build
from dr.blur_evidence import spatial
from dr.images import degrade, seed_for
from dr.local_blur import apply_disk, control_center
from safe_runs import digest, same_run, write

RULES, MOST = ("overlap", "iou25"), 10
BINS = np.linspace(-14, 14, 2801)     # logit bins of the pixel-level precision-recall curve


def detector(arch, checkpoint, patch=256):
    torch.set_num_threads(1)
    net = build(arch)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net = net.eval().to(memory_format=torch.channels_last)
    return Reduced(net) if patch == 1536 else net


def load(file):
    with np.load(file) as z:
        return z["im"], z["masks"]


def pixel_counts(prob, mask, field):
    logit = np.log(np.clip(prob, 1e-7, 1 - 1e-7) / (1 - np.clip(prob, 1e-7, 1 - 1e-7))).astype(np.float32)
    b = np.clip(np.searchsorted(BINS, logit), 0, len(BINS)).ravel()
    n = len(BINS) + 1
    return np.stack([np.bincount(b[mask.ravel()], minlength=n), np.bincount(b[(~mask & field).ravel()], minlength=n)])


def clean_pass(net, im, masks, patch):
    truth, n = ndi.label(masks[1])
    maps = Maps(net, im, patch)
    found = regions(maps.clean)
    return maps, truth, found, overlaps(truth, found[0]), np.bincount(truth.ravel(), minlength=n + 1)


def validation_item(job):
    file, arch, checkpoint, patch = job
    im, masks = load(file)
    maps, truth, found, pairs, area = clean_pass(detector(arch, checkpoint, patch), im, masks, patch)
    # select_cuts needs only the region numbers at the matched pixels, so the label maps are dropped to save memory.
    return (None, (None, *found[1:]), pairs, area), pixel_counts(maps.clean, masks[1], im.max(2) > 12)


def measured_change(im, sigma, contrast):
    """Blur and loss of contrast of the strength measured in a real failed photograph (real_blur_scale.py)."""
    x = im.astype(np.float32)
    x = cv2.GaussianBlur(x, (0, 0), sigma) if sigma else x
    mean = x[im.max(2) > 12].mean(0)
    return np.clip(mean + contrast * (x - mean), 0, 255)


def study(job):
    file, arch, checkpoint, cuts, out, patch, measured = job
    name = file.stem
    target = out / f"{name}.json"
    if target.exists():
        return
    im, masks = load(file)
    photo = Image.fromarray(im)
    maps, truth, found, pairs, area = clean_pass(detector(arch, checkpoint, patch), im, masks, patch)
    n, boxes = len(area) - 1, ndi.find_objects(truth)
    np.save(out / f"{name}.npy", pixel_counts(maps.clean, masks[1], im.max(2) > 12))
    clean, hit, ranked = [], {}, []
    for label, cut in cuts.items():
        for rule in RULES:
            h = match(found, pairs, truth, area, cut, rule)
            hit[label, rule] = h
            clean.append(dict(cut=label, rule=rule, hits=len(h), fp=false_positives(found, h, cut), annotated=n))
    for rule in RULES:
        h = {j: a for a, j in match(found, pairs, truth, area, 0, rule).items()}
        ranked += [dict(rule=rule, score=float(found[2][j]), correct=j in h) for j in range(1, len(found[1]))]
    field = ndi.distance_transform_edt(np.pad(im.max(2) > 12, 1))[1:-1, 1:-1]
    clear = ndi.distance_transform_edt(~masks.any(0))
    whole = {} if measured is not None else {(f, l): np.asarray(degrade(photo, f, l, np.random.default_rng(0))) for f in FAMILIES if f != "motion" for l in LEVELS}

    places = {}

    def place(a):
        """Centre, nearby location and best tissue-matched location, or None without a valid control."""
        if a not in places:
            s = boxes[a - 1]
            centre = spatial(np.argwhere(truth[s] == a) + [q.start for q in s], R)[0]
            near = control_center(field, clear, centre, R) if field[centre] > R else None
            same = matched_controls(im, masks.any(0), field, clear, centre, a, 1)[0] if near is not None else []
            places[a] = dict(target=centre, nearby=near, matched=same[0][0]) if same else None
        return places[a]

    order = np.random.default_rng(seed_for("external-order", name)).permutation(n) + 1
    use = {}
    for key, h in hit.items():
        use[key] = []
        for a in order:
            if a in h and len(use[key]) < MOST and place(int(a)):
                use[key].append(int(a))
    views = []
    for a in sorted(set().union(*use.values())):
        arms = place(a)
        for f in FAMILIES if measured is None else ("measured",):
            seed = seed_for("motion-v1", name, a)
            for l in LEVELS if measured is None else (1,):
                if measured is None:
                    altered = degraded_near(photo, im, f, l, seed, arms.values(), whole)
                else:       # one real pair of blur and contrast, drawn once for each haemorrhage
                    altered = measured_change(im, *measured[np.random.default_rng(seed_for("measured-v1", name, a)).integers(len(measured))])
                kept = {}
                for arm, c in arms.items():
                    g = regions(maps.changed(np.asarray(apply_disk(im, altered, c, R)), c))
                    gp = overlaps(truth, g[0])
                    for (label, rule), chosen in use.items():
                        if a in chosen:
                            kept.setdefault((label, rule), {})[arm] = int(a in match(g, gp, truth, area, cuts[label], rule))
                views += [dict(haemorrhage=a, area=int(area[a]), family=f, level=l, cut=label, rule=rule, **v) for (label, rule), v in kept.items()]
    write(target, json.dumps(dict(photograph=name, clean=clean, ranked=ranked, views=views)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--canvases", type=Path, required=True, help="Folder written by external_data.py")
    p.add_argument("--set", required=True, choices=["ddr_valid", "ddr_test", "tjdr_test"], help="ddr_valid only sets the secondary score cuts")
    p.add_argument("--arch", choices=["unet34", "fpn50"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cuts", type=Path, help="cuts.json of the IDRiD run. Its cut for 1 false positive per image is the main cut. Without it, the main cut is the one set on ddr_valid.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--patch", type=int, default=256, help="Tile size. 1536 runs the whole photograph at two thirds of its size, as the detectors of part B do.")
    p.add_argument("--measured", type=Path, help="Points written by real_blur_scale.py. Uses blur and contrast of measured strength and only the main score cut.")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    files = sorted((a.canvases / a.set).glob("*.npz"))
    if not files:
        p.error(f"no canvases in {a.canvases / a.set}; run external_data.py first")
    if a.set != "ddr_valid" and not (a.out / "validation_cuts.json").exists():
        p.error("run --set ddr_valid with the same --out first; it sets the score cuts")
    same_run(a.out, "*.json", arch=a.arch, checkpoint=digest(a.checkpoint), patch=a.patch)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        if a.set == "ddr_valid":
            rows = list(pool.map(validation_item, [(f, a.arch, a.checkpoint, a.patch) for f in files]))
            write(a.out / "validation_cuts.json", json.dumps(select_cuts([r[0] for r in rows]), indent=1))
            np.save(a.out / "validation_pixels.npy", np.stack([r[1] for r in rows]))
            return
        extra = json.loads((a.out / "validation_cuts.json").read_text())
        cuts = {"validation1": extra["1"]["cut"], "validation4": extra["4"]["cut"]}
        if a.cuts:
            cuts = {"idrid1": json.loads(a.cuts.read_text())["1"]["cut"], **cuts}
        out, measured = a.out / (a.set + ("_measured" if a.measured else "")), None
        if a.measured:
            cuts = dict([next(iter(cuts.items()))])
            measured = pd.read_csv(a.measured)[["sigma", "contrast"]].dropna().to_numpy()
        same_run(out, "*.json", cuts=cuts, measured=digest(a.measured) if a.measured else None)
        write(out / "used_cuts.json", json.dumps(cuts, indent=1))
        list(pool.map(study, [(f, a.arch, a.checkpoint, cuts, out, a.patch, measured) for f in files]))
    print("DONE", a.set, len(files), flush=True)


if __name__ == "__main__":
    main()
