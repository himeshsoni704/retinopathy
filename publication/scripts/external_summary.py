#!/usr/bin/env python3
"""Tables of the external test, from the local per-photograph files of external_test.py. Follows EXTERNAL_TEST_PROTOCOL.md."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from converged_summary import average_precision

DRAWS, SEED, FAMILY, FEWEST = 100_000, 28, 6, 10


@lru_cache(64)
def draws(images):
    """How often each photograph is drawn. The same draws serve every detector and endpoint."""
    return np.random.default_rng(SEED).multinomial(images, np.full(images, 1 / images), DRAWS).astype(np.uint8)


def interval(sums, counts, family=FAMILY):
    """sums, counts: (photographs, detectors). Mean over detectors of the pooled difference, in points."""
    estimate = float((sums.sum(0) / counts.sum(0)).mean())
    w = draws(len(sums)).astype(np.float32)
    boot = ((w @ sums) / np.maximum(w @ counts, 1e-9)).mean(1)
    a = .05 / family
    lo, hi, alo, ahi = np.quantile(boot, [.025, .975, a / 2, 1 - a / 2])
    return dict(estimate=estimate, ci_low=lo, ci_high=hi, adjusted_low=alo, adjusted_high=ahi)


def table(v, a, b):
    """Per photograph and detector, summed difference and number of haemorrhages."""
    d = v.assign(d=100.0 * (v[a] - v[b]) if b else 100.0 * v[a])
    return [d.pivot_table(index="photograph", columns="detector", values="d", aggfunc=f, fill_value=0).to_numpy(np.float32) for f in ("sum", "size")]


def pixel_ap(counts):
    pos, neg = (np.cumsum(c[::-1]).astype(float) for c in counts)
    recall, precision = pos / pos[-1], pos / np.maximum(pos + neg, 1)
    iou = pos / (pos[-1] + neg)
    return dict(pixel_ap=float((np.diff(np.r_[0, recall]) * precision).sum()), best_iou=float(iou.max()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True, help="Entries of the form arch:seed:folder")
    p.add_argument("--set", required=True, choices=["ddr_test", "tjdr_test", "ddr_test_measured", "tjdr_test_measured"])
    p.add_argument("--images", type=int, required=True, help="Number of photographs in the set")
    p.add_argument("--name", required=True, help="Start of the output file names")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    clean, views = [], []
    for entry in a.runs:
        arch, seed, folder = entry.split(":")
        key, folder = dict(arch=arch, seed=int(seed)), Path(folder) / a.set
        cuts = json.loads((folder / "used_cuts.json").read_text())
        first = next(iter(cuts))     # the main score cut is listed first
        done = [json.loads(f.read_text()) for f in sorted(folder.glob("*.json")) if f.name != "used_cuts.json"]
        assert len(done) == a.images, (entry, len(done))
        r = pd.DataFrame([x for d in done for x in d["ranked"]])
        total = sum(d["clean"][0]["annotated"] for d in done)
        lesion = {rule: average_precision(g, total)[0] for rule, g in r.groupby("rule")}
        pixel = pixel_ap(np.sum([np.load(folder / f"{d['photograph']}.npy") for d in done], 0))
        c = pd.DataFrame([dict(x, photograph=d["photograph"]) for d in done for x in d["clean"]])
        for (cut, rule), g in c.groupby(["cut", "rule"], sort=False):
            clean.append(dict(key, cut=cut, score_cut=cuts[cut], rule=rule, hits=int(g.hits.sum()), annotated=int(g.annotated.sum()), sensitivity=g.hits.sum() / g.annotated.sum(),
                              fppi=g.fp.sum() / len(g), precision=g.hits.sum() / max(1, g.hits.sum() + g.fp.sum()), lesion_ap=lesion[rule], **pixel))
        views += [dict(x, photograph=d["photograph"], detector=f"{arch}-{seed}") for d in done for x in d["views"]]
    v, main_rows, single = pd.DataFrame(views), [], []
    for (cut, rule, family, level), g in v.groupby(["cut", "rule", "family", "level"]):
        for control in ("matched", "nearby"):
            base = dict(cut=cut, rule=rule, family=family, level=int(level), control=control)
            fewest = int(g.groupby("detector").photograph.nunique().min())
            interpretable = fewest >= FEWEST and g.detector.nunique() == len(a.runs)
            row = dict(base, main=bool(cut == first and rule == "iou25" and control == "matched"), photographs=g.photograph.nunique(), fewest_photographs=fewest, tests=len(g), interpretable=interpretable,
                       target_kept=float(100 * g.groupby("detector").target.mean().mean()), control_kept=float(100 * g.groupby("detector")[control].mean().mean()))
            main_rows.append(dict(row, **interval(*table(g, "target", control), family=2 if a.set.endswith("measured") else FAMILY)))
            for name, h in g.groupby("detector"):
                e = interval(*table(h, "target", control))
                single.append(dict(base, detector=name, photographs=h.photograph.nunique(), haemorrhages=len(h), target_kept=100 * h.target.mean(), control_kept=100 * h[control].mean(), estimate=e["estimate"], ci_low=e["ci_low"], ci_high=e["ci_high"]))
    # Severe minus moderate, on the same haemorrhages.
    steps = []
    keys = ["cut", "rule", "family", "detector", "photograph", "haemorrhage"]
    w = v.assign(d=v.target - v.matched).pivot_table(index=keys, columns="level", values="d").reset_index()
    for (cut, rule, family), g in w.groupby(["cut", "rule", "family"]) if 5 in w else ():
        steps.append(dict(cut=cut, rule=rule, family=family, **interval(*table(g, 5, 2))))
    for name, rows in dict(clean=clean, effects=main_rows, single=single, severity=steps).items():
        if rows and not (a.set.endswith("measured") and name == "clean"):
            pd.DataFrame(rows).to_csv(a.out / f"{a.name}_{name}.csv", index=False)


if __name__ == "__main__":
    main()
