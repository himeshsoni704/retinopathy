#!/usr/bin/env python3
"""Turn the local per-lesion records into the de-identified tables in publication/results.

Needs the private run directories, so only the authors can run it. Each output row
holds a sum and a count for one source image. Image names are replaced by an index
in sorted order, and no coordinates, lesion identifiers or images are written.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (11, 17, 29)
RULES = ("overlap", "centroid", "iou10", "iou25", "coverage25")
ENDPOINTS = ("2", "5", "5m2")
KEY = ["image", "component"]


def endpoint_values(frame):
    """Per-lesion paired differences in percentage points at L2, L5 and L5-L2."""
    wide = frame.assign(d=100 * (frame.target - frame.nearby)).pivot(index=KEY, columns="level", values="d")
    wide = wide[[2, 5]].dropna().sort_index()
    return pd.DataFrame({"2": wide[2], "5": wide[5], "5m2": wide[5] - wide[2]})


def clusters(values, **labels):
    """Sum and count per source image, in sorted image order."""
    if not len(values):
        return pd.DataFrame()
    grouped = values.groupby(level=0).agg(["sum", "size"])
    grouped.columns = ["sum_pp", "lesions"]
    grouped.insert(0, "cluster", [f"C{i + 1:02d}" for i in range(len(grouped))])
    return grouped.reset_index(drop=True).assign(**labels)


def shared_labels(rows):
    """Relabel photographs so that one label means the same photograph in all detectors. The exchange test needs this."""
    d = pd.concat([v.groupby(level=0).agg(["sum", "size"]).set_axis(["sum_pp", "lesions"], axis=1).rename_axis("image").reset_index().assign(**k) for v, k in rows])
    names = {n: f"P{i + 1:02d}" for i, n in enumerate(sorted(d.image.unique()))}
    return d.assign(image=d.image.map(names))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    primary, pooled, cells, pairwise, radius, dose = [], [], [], [], [], []
    for seed in SEEDS:
        v = pd.read_csv(a.runs / f"blur-extension-audit-v2/idrid/seed-{seed}/private_views.csv")
        op = v[(v.budget == 1) & (v.rule == "overlap")]
        for family, g in op.groupby("family"):
            e = endpoint_values(g)
            primary += [clusters(e[k], seed=seed, family=family, endpoint=k) for k in ENDPOINTS]
            pooled += [(e[k], dict(seed=seed, family=family, endpoint=k)) for k in ENDPOINTS]
            for level, h in g.groupby("level"):
                cells.append(dict(seed=seed, family=family, level=level, lesions=len(h), images=h.image.nunique(),
                                  both=int((h.target & h.nearby).sum()), target_only=int((h.target & (1 - h.nearby)).sum()),
                                  nearby_only=int(((1 - h.target) & h.nearby).sum()), neither=int(((1 - h.target) & (1 - h.nearby)).sum()),
                                  target_fp_per_image=h.target_fp.mean(), nearby_fp_per_image=h.nearby_fp.mean(),
                                  target_mae=h.target_mae.mean(), nearby_mae=h.nearby_mae.mean(),
                                  clean_peak=h.clean_peak.mean(), target_peak=h.target_peak.mean(), nearby_peak=h.nearby_peak.mean()))
        d = v[v.family == "defocus"]
        for budget in sorted(d.budget.unique()):
            by_rule = {r: endpoint_values(d[(d.budget == budget) & (d.rule == r)]) if len(d[(d.budget == budget) & (d.rule == r)]) else None for r in RULES}
            for x, y in combinations(RULES, 2):
                if by_rule[x] is None or by_rule[y] is None:
                    continue
                shared = by_rule[x].index.intersection(by_rule[y].index).sort_values()
                for k in ENDPOINTS:
                    diff = by_rule[x].loc[shared, k] - by_rule[y].loc[shared, k]
                    pairwise.append(clusters(diff, seed=seed, budget=budget, rule_a=x, rule_b=y, endpoint=k))
        w = pd.read_csv(a.runs / f"blur-replication-audit-v2/seed-{seed}/private_views.csv")
        gap = {}
        for (kind, level), g in w.groupby(["kind", "level"]):
            t = g[g.control == 0].set_index(KEY).kept.sort_index()
            c = g[g.control > 0].groupby(KEY).kept.mean().reindex(t.index)
            gap[kind, level] = 100 * (t - c)
            dose.append(clusters(gap[kind, level], seed=seed, control=kind, level=level))
        for small, large in (("half", "equal"), ("half", "one_half"), ("equal", "one_half")):
            s = {k: gap[large, k] - gap[small, k] for k in (2, 5)}
            for k, x in (("2", s[2]), ("5", s[5]), ("5m2", s[5] - s[2])):
                radius.append(clusters(x, seed=seed, contrast=f"{large}_minus_{small}", endpoint=k))
    for name, rows in dict(clusters_primary=primary, clusters_pairwise_rules=pairwise, clusters_radius=radius, clusters_defocus_levels=dose).items():
        pd.concat(rows, ignore_index=True).to_csv(a.out / f"{name}.csv", index=False)
    shared_labels(pooled).to_csv(a.out / "clusters_primary_shared.csv", index=False)
    pd.DataFrame(cells).to_csv(a.out / "paired_outcomes.csv", index=False)


if __name__ == "__main__":
    main()
