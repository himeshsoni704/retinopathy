#!/usr/bin/env python3
"""Write the aggregate tables behind the baseline, margin, size and history results.

Needs the private run directories. --areas is a JSON list of {image, areas} giving the
canvas area of every annotated test component, in label order.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from export_public_tables import KEY, SEEDS


def bootstrap(images, values, draws=20000, seed=20261227):
    """Mean with a 95% percentile interval from resampling whole images."""
    values = np.asarray(values, float)
    if not len(values):
        return dict(n=0, images=0)
    names, i = np.unique(np.asarray(images, str), return_inverse=True)
    out = dict(n=len(values), images=len(names), estimate=values.mean())
    if len(names) < 2:
        return out
    sums, counts = np.bincount(i, weights=values), np.bincount(i)
    index = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    low, high = np.quantile(sums[index].sum(1) / counts[index].sum(1), [.025, .975])
    return dict(out, ci_low=low, ci_high=high)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--areas", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rep = a.runs / "blur-replication-audit-v2"
    areas = {r["image"]: np.array(r["areas"]) for r in json.loads(a.areas.read_text())}
    test = [f"IDRID_{k}" for k in range(55, 82)]
    every = np.concatenate([areas[k] for k in test])
    cuts = np.quantile(every, [1 / 3, 2 / 3])
    cascade, size, margin, strata, froc, epochs, peak, controls, rules, points, loose = ([] for _ in range(11))
    for seed in SEEDS:
        folder = rep / f"seed-{seed}"
        clean = [(f.stem, c) for f in sorted(folder.glob("IDRID_*.json")) for c in json.loads(f.read_text())["clean_ids"]]
        found = np.array([areas[i][c - 1] for i, c in clean])
        v = pd.read_csv(a.runs / f"blur-extension-audit-v2/idrid/seed-{seed}/private_views.csv")
        for (rule, level), g in v[(v.budget == 1) & (v.family == "defocus")].groupby(["rule", "level"]):
            rules.append(dict(seed=seed, rule=rule, level=level, **bootstrap(g.image, 100 * (g.target - g.nearby))))
        wide = v[(v.rule == "overlap") & (v.family == "defocus")].assign(margin=lambda x: logit(x.clean_peak) - logit(x.tau))
        for (budget, level), g in wide.groupby(["budget", "level"]):
            middle = g.margin.median()
            points.append(dict(seed=seed, budget=budget, tau=g.tau.iloc[0], level=level, target_kept=int(g.target.sum()),
                               nearby_kept=int(g.nearby.sum()), median_margin=middle,
                               low_margin_kept_pct=100 * g.target[g.margin <= middle].mean(),
                               high_margin_kept_pct=100 * g.target[g.margin > middle].mean(),
                               **bootstrap(g.image, 100 * (g.target - g.nearby))))
            if budget == 8:
                bins = np.searchsorted(cuts, g.area)
                for k in range(3):
                    h = g[bins == k]
                    loose.append(dict(seed=seed, level=level, tertile=k + 1, target_kept=int(h.target.sum()),
                                      nearby_kept=int(h.nearby.sum()), **bootstrap(h.image, 100 * (h.target - h.nearby))))
        v = v[(v.budget == 1) & (v.rule == "overlap")].copy()
        eligible = v[KEY + ["area"]].drop_duplicates()
        cascade.append(dict(seed=seed, annotated=len(every), detected=len(clean), detected_images=len({i for i, _ in clean}),
                            eligible=len(eligible), eligible_images=eligible.image.nunique(), median_area_annotated=np.median(every),
                            median_area_detected=np.median(found), median_area_eligible=eligible.area.median()))
        for k in range(3):
            inside = np.searchsorted(cuts, every) == k
            hit = np.searchsorted(cuts, found) == k
            size.append(dict(seed=seed, tertile=k + 1, annotated=int(inside.sum()), detected=int(hit.sum()),
                             sensitivity=hit.sum() / inside.sum(), lower=[0, *cuts][k], upper=[*cuts, every.max()][k]))
        v["margin"] = logit(v.clean_peak) - logit(v.tau)
        for (family, level), g in v.groupby(["family", "level"]):
            low = g.margin <= g.margin.median()
            for name, h in (("low", g[low]), ("high", g[~low])):
                margin.append(dict(seed=seed, family=family, level=level, half=name, median_margin=g.margin.median(),
                                   lesions=len(h), retained=int(h.target.sum()), retained_pct=100 * h.target.mean()))
            peak.append(dict(seed=seed, family=family, level=level, **bootstrap(g.image, g.target_peak - g.nearby_peak)))
            bins = np.searchsorted(cuts, g.area)
            for k in range(3):
                h = g[bins == k]
                strata.append(dict(seed=seed, family=family, level=level, tertile=k + 1, **bootstrap(h.image, 100 * (h.target - h.nearby))))
        froc.append(pd.read_csv(folder / "test_froc.csv").assign(seed=seed))
        epochs.append(pd.read_csv(folder / "epochs.csv").assign(seed=seed))
        w = pd.read_csv(folder / "private_views.csv")
        for kind in ("fixed", "multiple"):
            for level, g in w[w.kind == kind].groupby("level"):
                t = g[g.control == 0].set_index(KEY).kept.sort_index()
                c = g[g.control > 0].groupby(KEY).kept.mean().reindex(t.index)
                controls.append(dict(seed=seed, control=kind, level=level, **bootstrap(t.index.get_level_values(0), 100 * (t - c))))
    older = []
    for seed in SEEDS:
        v = pd.read_csv(a.runs / f"blur-extension-v1/idrid/seed-{seed}/private_views.csv")
        v = v[(v.budget == 1) & (v.rule == "overlap")]
        for (family, level), g in v.groupby(["family", "level"]):
            older.append(dict(seed=seed, family=family, level=level, **bootstrap(g.image, 100 * (g.target - g.nearby))))
    h = pd.read_csv(a.runs / "deferral-retry-20261129-182905/paired_views.csv")
    h = h[h.lesion == "haemorrhage"].assign(r=lambda x: x.retained.astype(int))
    h = h.pivot(index=KEY, columns=["level", "arm"], values="r").sort_index()
    past = []
    for level in (2, 5):
        t, c = h[level, "target"], h[level, "control"]
        past.append(dict(level=level, target_retained=int(t.sum()), nearby_retained=int(c.sum()),
                         **bootstrap(h.index.get_level_values(0), 100 * (t - c))))
    for name, rows in dict(cohort_cascade=cascade, sensitivity_by_size=size, margin_split=margin, peak_probability=peak,
                           effects_by_size=strata, rule_effects=rules, operating_point_effects=points, size_effects_loose_limit=loose, control_count=controls, superseded_first_run=older, historical_resnet18=past).items():
        pd.DataFrame(rows).to_csv(a.out / f"{name}.csv", index=False)
    pd.concat(froc).to_csv(a.out / "test_froc.csv", index=False)
    pd.concat(epochs).to_csv(a.out / "training_epochs.csv", index=False)


if __name__ == "__main__":
    main()
