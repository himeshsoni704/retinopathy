#!/usr/bin/env python3
"""Why does a detector look weak? Same probability maps, two ways to turn them into ranked detections.

pixel threshold: raise the pixel threshold until few regions are left (the rule of the original study).
region score:    keep regions at a pixel threshold of 0.5 and rank them by summed probability.
Also reports the pixel-level area under the precision-recall curve and what the false positives lie on.
Needs a folder with one probability map per photograph (NN.npy) and the masks.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from converged_analysis import false_positives, match, overlaps, regions
from dr.blur_replication import CUTS
from dr.blur_extension import score_rules

RATES = (.5, 1, 2, 4, 8)


def pixel_ap(probability, truth, bins=20000):
    """Average precision from a histogram of the probabilities (step interpolation)."""
    b = np.minimum((np.concatenate([p.ravel() for p in probability]) * bins).astype(int), bins - 1)
    y = np.concatenate([t.ravel() for t in truth])
    pos, every = (np.bincount(v, minlength=bins)[::-1].cumsum() for v in (b[y], b))
    return float((np.diff(np.r_[0, pos]) / pos[-1] * pos / np.maximum(every, 1)).sum())


def photograph(item):
    masks, prob = item
    truth, n = ndi.label(masks[1])
    area = np.bincount(truth.ravel(), minlength=n + 1)
    pixel = []
    for tau in CUTS:
        (hits, fp) = score_rules(prob, truth, area, float(tau), ("overlap",))[0]["overlap"]
        pixel.append((len(hits), fp))
    found = regions(prob)
    pairs = overlaps(truth, found[0])
    hits = match(found, pairs, truth, area, 0, "overlap")
    used, touch = set(hits.values()), set(pairs[:, 1].tolist())
    micro = set(np.unique(found[0][masks[0]]).tolist())
    rows = [(float(found[2][j]), j in used, j in touch, j in micro) for j in range(1, len(found[1]))]
    return n, pixel, rows


def diagnose(items):
    with ThreadPoolExecutor(4) as pool:
        done = list(pool.map(photograph, items))
    images, total = len(items), sum(d[0] for d in done)
    out = [dict(measure="pixel_average_precision", value=pixel_ap([p for _, p in items], [m[1] for m, _ in items]))]
    pixel = np.array([d[1] for d in done]).sum(0)
    r = pd.DataFrame([x for d in done for x in d[2]], columns=["score", "hit", "touch", "micro"]).sort_values("score", ascending=False)
    tp, fp = r.hit.cumsum().to_numpy(), (~r.hit).cumsum().to_numpy()
    for rate in RATES:
        good = pixel[pixel[:, 1] <= rate * images]
        out += [dict(measure="sensitivity_pixel_threshold", rate=rate, value=good[:, 0].max() / total if len(good) else 0),
                dict(measure="sensitivity_region_score", rate=rate, value=max([0, *tp[fp <= rate * images]]) / total)]
    f = r[~r.hit]
    out += [dict(measure="regions_unmatched", value=len(f)), dict(measure="unmatched_on_haemorrhage", value=int(f.touch.sum())),
            dict(measure="unmatched_on_microaneurysm", value=int((f.micro & ~f.touch).sum())), dict(measure="regions_matched", value=int(r.hit.sum()))]
    return pd.DataFrame(out)


def main():
    from idrid import SELECT, TEST, canvas, locate
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--maps", type=Path, required=True, help="Folder with NN.npy probability maps")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    files, tables = locate(a.data), []
    for name, ids in (("selection", sorted(SELECT)), ("test", TEST)):
        items = [(np.asarray(canvas(files[k], k)[1], bool), np.load(a.maps / f"{k:02}.npy")) for k in ids]
        tables.append(diagnose(items).assign(partition=name))
    pd.concat(tables).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
