"""Compare the original and the refined IDRiD masks, and the paired effects scored with each.

--original and --refined take entries of the form arch:seed:folder. A folder holds the photograph-*.json files of
converged_analysis.py. --trained takes the same form for a detector that was also trained on the refined masks.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from converged_summary import effect
from idrid import DEVELOPMENT, SELECT, TEST


def agreement(original, refined):
    """Haemorrhage pixels, components and overlap of the two mask versions in each partition."""
    parts, rows = dict(training=[k for k in DEVELOPMENT if k not in SELECT], selection=sorted(SELECT), test=TEST), []
    for name, ids in parts.items():
        c = []
        for k in ids:
            a, b = (np.load(Path(d) / f"canvas_{k:02d}.npz")["masks"][1].astype(bool) for d in (original, refined))
            c.append((a.sum(), b.sum(), (a & b).sum(), ndi.label(a)[1], ndi.label(b)[1]))
        a, b, both, na, nb = np.array(c).T
        iou = both / (a + b - both)
        rows.append(dict(partition=name, images=len(ids), original_pixels=a.sum(), refined_pixels=b.sum(), pooled_iou=both.sum() / (a + b - both).sum(), median_iou=np.median(iou),
                         lowest_iou=iou.min(), original_components=na.sum(), refined_components=nb.sum(), images_with_equal_count=int((na == nb).sum())))
    return pd.DataFrame(rows)


def read(folder):
    done = [json.loads(f.read_text()) for f in sorted(Path(folder).glob("photograph-*.json"))]
    assert len(done) == len(TEST), (folder, len(done))
    views = pd.DataFrame([dict(x, photograph=d["photograph"]) for d in done for x in d["views"]])
    clean = pd.DataFrame([x for d in done for x in d["clean"]])
    return views[views.limit == 1], clean[clean.limit == 1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--masks", nargs=2, required=True, metavar=("ORIGINAL", "REFINED"), help="Folders with canvas files")
    p.add_argument("--original", nargs="+", required=True)
    p.add_argument("--refined", nargs="+", required=True)
    p.add_argument("--trained", nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    agreement(*a.masks).to_csv(a.out / "refined_mask_agreement.csv", index=False)
    rows = []
    for training, scoring, entries in (("original", "original", a.original), ("original", "refined", a.refined), ("refined", "refined", a.trained)):
        for entry in entries:
            arch, seed, folder = entry.split(":")
            views, clean = read(folder)
            for (rule, family, level), g in views.groupby(["rule", "family", "level"]):
                c = clean[clean.rule == rule]
                rows.append(dict(arch=arch, seed=int(seed), training_masks=training, scoring_masks=scoring, rule=rule, family=family, level=level, detected=int(c.hits.sum()),
                                 annotated=int(c.annotated.sum()), fppi=c.fp.sum() / len(TEST), target_kept=100 * g.target.mean(), nearby_kept=100 * g.nearby.mean(), **effect(g, "target", "nearby")))
    pd.DataFrame(rows).to_csv(a.out / "refined_effects.csv", index=False)


if __name__ == "__main__":
    main()
