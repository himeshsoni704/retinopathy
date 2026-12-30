#!/usr/bin/env python3
"""Tables for the converged detectors, from the local per-photograph files of converged_analysis.py."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from robust_inference import jackknife_se
from scipy.stats import t as student

DRAWS = 10000


def effect(d, a, b=None):
    """Difference (or percentage, without b) in points, with image bootstrap and jackknife t intervals."""
    v = 100 * (d[a] - d[b]) if b else 100 * d[a]
    g = v.groupby(d.photograph).agg(["sum", "size"])
    s, n = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    out = dict(n=int(n.sum()), images=len(g), estimate=s.sum() / n.sum())
    if len(g) > 1:
        i = np.random.default_rng(11).integers(0, len(g), (DRAWS, len(g)))
        lo, hi = np.quantile(s[i].sum(1) / n[i].sum(1), [.025, .975])
        half = student.ppf(.975, len(g) - 1) * jackknife_se(s, n)
        out.update(ci_low=lo, ci_high=hi, jackknife_low=out["estimate"] - half, jackknife_high=out["estimate"] + half)
    return out


def average_precision(ranked, total):
    r = ranked.sort_values("score", ascending=False, kind="stable")
    tp = r.correct.cumsum().to_numpy()
    precision = tp / np.arange(1, len(r) + 1)
    best = np.maximum.accumulate(precision[::-1])[::-1]
    recall = np.r_[0, tp / total]
    return float((np.diff(recall) * best).sum()), precision, recall[1:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True, help="Entries of the form arch:seed:folder")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    clean, effects, ap, curve, whole, gaps = [], [], [], [], [], []
    for entry in a.runs:
        arch, seed, folder = entry.split(":")
        key = dict(arch=arch, seed=int(seed))
        cuts = json.loads((Path(folder) / "cuts.json").read_text())
        done = [json.loads(f.read_text()) for f in sorted(Path(folder).glob("photograph-*.json"))]
        assert len(done) == 27, (entry, len(done))
        c = pd.DataFrame([dict(r, photograph=d["photograph"]) for d in done for r in d["clean"]])
        for (limit, rule), g in c.groupby(["limit", "rule"]):
            s = cuts[str(limit)]
            clean.append(dict(key, limit=limit, rule=rule, cut=s["cut"], selection_sensitivity=s["sensitivity"], selection_fppi=s["fppi"], hits=int(g.hits.sum()),
                              annotated=int(g.annotated.sum()), sensitivity=g.hits.sum() / g.annotated.sum(), precision=g.hits.sum() / (g.hits.sum() + g.fp.sum()), fppi=g.fp.sum() / len(g)))
        total = sum(d["clean"][0]["annotated"] for d in done)
        r = pd.DataFrame([x for d in done for x in d["ranked"]])
        for rule, g in r.groupby("rule"):
            value, precision, recall = average_precision(g, total)
            ap.append(dict(key, rule=rule, average_precision=value, max_recall=float(recall.max())))
            for q in np.linspace(.02, .8, 40):
                if recall.max() >= q:
                    curve.append(dict(key, rule=rule, recall=round(float(q), 2), precision=float(precision[recall >= q].max())))
        v = pd.DataFrame([dict(x, photograph=d["photograph"]) for d in done for x in d["views"]])
        for (limit, rule, family, level), g in v.groupby(["limit", "rule", "family", "level"]):
            base = dict(key, limit=limit, rule=rule, family=family, level=level)
            for control in ("nearby", "matched"):
                e = g.dropna(subset=[control])
                effects.append(dict(base, control=control, target_kept=100 * e.target.mean(), control_kept=100 * e[control].mean(), **effect(e, "target", control)))
        one = v[(v.rule == "overlap") & (v.family == "defocus") & (v.level == 5) & (v.limit == 4)]
        gaps.append(dict(key, n=len(one), with_matched=int(one.matched_n.gt(0).sum()), mean_locations=one.matched_n.mean(), gap_nearby=one.gap_nearby.median(), gap_matched=one.gap_matched.median()))
        w = pd.DataFrame([x for d in done for x in d["whole"]])
        for (limit, rule, family, level), g in w.groupby(["limit", "rule", "family", "level"]):
            whole.append(dict(key, limit=limit, rule=rule, family=family, level=level, clean=int(g.clean.sum()), kept=int(g.kept.sum()), percent=100 * g.kept.sum() / g.clean.sum(), fppi=g.fp.mean()))
    for name, rows in dict(clean=clean, effects=effects, average_precision=ap, precision_recall=curve, whole_image=whole, control_match=gaps).items():
        pd.DataFrame(rows).to_csv(a.out / f"converged_{name}.csv", index=False)


if __name__ == "__main__":
    main()
