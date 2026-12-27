#!/usr/bin/env python3
"""Recompute every primary and matching-rule interval from the public per-image totals.

Uses the archived bootstrap seeds, so estimates and intervals must equal the stored
tables. Runs on a CPU in under a minute and needs no images, weights or per-lesion file.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
RULES = ("overlap", "centroid", "iou10", "iou25", "coverage25")
FAMILIES = ("contrast", "defocus", "motion")
ENDPOINTS = ("2", "5", "5m2")
BUDGETS = (0.5, 1.0, 2.0, 4.0, 8.0)


def interval(sums, counts, rng_seed, family, draws=10000):
    """Percentile interval from resampling whole images. A lone cluster has no interval."""
    sums, counts = np.asarray(sums, float), np.asarray(counts, float)
    out = dict(n=int(counts.sum()), groups=len(sums), estimate=sums.sum() / counts.sum())
    if len(sums) < 2:
        return {**out, "status": "one_group"}
    index = np.random.default_rng(rng_seed).integers(0, len(sums), size=(draws, len(sums)))
    boot = sums[index].sum(1) / counts[index].sum(1)
    low, high, flow, fhigh = np.quantile(boot, [.025, .975, .025 / family, 1 - .025 / family])
    return {**out, "ci_low": low, "ci_high": high, "family_low": flow, "family_high": fhigh,
            "status": "few_clusters" if len(sums) < 10 else "ok"}


def small_sample(sums, counts, family):
    """Leave-one-image-out range and jackknife t interval, as checks on the bootstrap."""
    sums, counts = np.asarray(sums, float), np.asarray(counts, float)
    g = len(sums)
    left = (sums.sum() - sums) / (counts.sum() - counts)
    se = np.sqrt((g - 1) / g * ((left - left.mean()) ** 2).sum())
    k = student.ppf(1 - .025 / family, g - 1)
    est = sums.sum() / counts.sum()
    return dict(loo_min=left.min(), loo_max=left.max(), t_family_low=est - k * se, t_family_high=est + k * se)


def primary(results):
    data = pd.read_csv(results / "clusters_primary.csv")
    rows = []
    for (seed, family, endpoint), g in data.groupby(["seed", "family", "endpoint"]):
        rng_seed = 100000 * seed + 100 * FAMILIES.index(family) + ENDPOINTS.index(endpoint)
        rows.append(dict(seed=seed, family=family, endpoint=endpoint, **interval(g.sum_pp, g.lesions, rng_seed, 27),
                         **small_sample(g.sum_pp, g.lesions, 27)))
    return pd.DataFrame(rows)


def pairwise(results):
    data = pd.read_csv(results / "clusters_pairwise_rules.csv")
    pairs, rows = list(combinations(RULES, 2)), []
    for (seed, budget, a, b, endpoint), g in data.groupby(["seed", "budget", "rule_a", "rule_b", "endpoint"]):
        index = BUDGETS.index(budget) * len(pairs) + pairs.index((a, b))
        rng_seed = 1000000 * seed + 10000 * index + ENDPOINTS.index(endpoint)
        rows.append(dict(seed=seed, budget=budget, rule_a=a, rule_b=b, endpoint=endpoint,
                         **interval(g.sum_pp, g.lesions, rng_seed, 450)))
    return pd.DataFrame(rows)


def largest_difference(new, archived, keys):
    """Largest absolute gap between recomputed and archived values over all shared rows."""
    m = new.merge(archived, on=keys, suffixes=("", "_archived"), validate="one_to_one")
    if len(m) != len(new):
        raise SystemExit("Recomputed rows are missing from the archived table")
    cols = ["n", "groups", "estimate", "ci_low", "ci_high", "family_low", "family_high"]
    gaps = np.concatenate([(m[c] - m[c + "_archived"]).abs().fillna(0) for c in cols])
    if any((m[c].isna() != m[c + "_archived"].isna()).any() for c in cols):
        raise SystemExit("Recomputed and archived tables disagree about which rows have intervals")
    return len(m), gaps.max()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "recomputed")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, table, stored, keys in (
        ("primary", primary(a.results), "primary_effects_adjusted.csv", ["seed", "family", "endpoint"]),
        ("matching rules", pairwise(a.results), "rule_pairwise_adjusted.csv", ["seed", "budget", "rule_a", "rule_b", "endpoint"]),
    ):
        table.to_csv(a.out / stored, index=False)
        rows, gap = largest_difference(table, pd.read_csv(a.results / stored), keys)
        ok = gap < 1e-9
        failed |= not ok
        print(f"{name}: {rows} rows, largest difference from the archived table {gap:.1e} -> {'match' if ok else 'MISMATCH'}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
