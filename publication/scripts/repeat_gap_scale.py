"""Size of the differences in local detail between repeat photographs, next to what the study's blur does to the same measure.

Descriptive check added after the result of the repeat photographs was known. For every linked haemorrhage, the photograph with
more local detail is blurred at the moderate and severe level of the study, and the change of the logarithm of local detail is read at the haemorrhage.

    python3 repeat_gap_scale.py --canvases <TJDR canvases> --pairs tj_pairs.json --out real_detail_gap.csv
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from repeat_photographs import at, detail, lesions, load

SIGMA = {"moderate": 2, "severe": 6}


def one(job):
    root, name, wanted = job
    cv2.setNumThreads(1)
    im, masks = load(root, name)
    p, _ = lesions(masks[1])
    maps = {k: detail(cv2.GaussianBlur(im, (0, 0), s) if s else im, masks) for k, s in dict(clean=0, **SIGMA).items()}
    return [dict(gap=g, **{k: at(maps["clean"], p[i - 1]) - at(maps[k], p[i - 1]) for k in SIGMA}) for i, g in wanted]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--canvases", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    jobs = {}
    for q in json.loads(a.pairs.read_text()):
        for l in q.get("links", []):
            g = l["detail_b"] - l["detail_a"]
            if g == g:
                jobs.setdefault(q["b"] if g > 0 else q["a"], []).append((l["b"] if g > 0 else l["a"], abs(g)))
    with ProcessPoolExecutor(a.workers) as pool:
        d = pd.DataFrame(sum(pool.map(one, [(a.canvases, n, w) for n, w in jobs.items()]), []))
    rows = []
    for label, e in (("all linked haemorrhages", d), ("gap of at least 0.1", d[d.gap >= .1])):
        names = dict(gap="gap between the two photographs", moderate="fall caused by moderate blur", severe="fall caused by severe blur")
        rows += [dict(subset=label, measure=t, n=len(e), **{f"p{q}": e[k].quantile(q / 100) for q in (5, 25, 50, 75, 95)}, share_reaching_moderate=float((e.gap >= e.moderate).mean()) if k == "gap" else np.nan) for k, t in names.items()]
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
