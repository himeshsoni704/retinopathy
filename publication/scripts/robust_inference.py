#!/usr/bin/env python3
"""Small-cluster checks for the 27 main comparisons, from per-image totals only.

1. Percentile bootstrap with one million resamples, and the spread of the 10,000-draw limits.
2. Studentized cluster bootstrap (bootstrap-t).
3. Jackknife t interval.
4. Within-image exchange test: if location did not matter, the target and nearby results of an image could
   be swapped. All haemorrhages of an image are swapped together, and an image is swapped in all seeds and
   degradations at once. The largest statistic over the family gives adjusted p values (max-T).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["seed", "family", "endpoint"]
TAIL = .025 / 27


def ratio(s, n):
    return s.sum(-1) / n.sum(-1)


def jackknife_se(s, n):
    left = (s.sum(-1, keepdims=True) - s) / (n.sum(-1, keepdims=True) - n)
    g = s.shape[-1]
    return np.sqrt((g - 1) / g * ((left - left.mean(-1, keepdims=True)) ** 2).sum(-1))


def intervals(s, n, rng, draws, batch=50000):
    g, est, se = len(s), ratio(s, n), jackknife_se(s, n)
    boot, stud = [], []
    for _ in range(draws // batch):
        i = rng.integers(0, g, (batch, g))
        b = ratio(s[i], n[i])
        boot.append(b)
        if len(stud) < 4:
            e = jackknife_se(s[i], n[i])
            stud.append(np.divide(b - est, e, out=np.full(batch, np.nan), where=e > 1e-9))
    boot, stud = np.concatenate(boot), np.concatenate(stud)
    undefined = np.isnan(stud).mean()
    q = np.quantile(boot, [.025, .975, TAIL, 1 - TAIL])
    small = np.quantile(boot[:draws // 10000 * 10000].reshape(-1, 10000), [TAIL, 1 - TAIL], axis=1).std(1)
    k = student.ppf(1 - TAIL, g - 1)
    a = np.nanquantile(stud, [TAIL, 1 - TAIL])
    return dict(images=g, n=int(n.sum()), estimate=est, ci_low=q[0], ci_high=q[1], adjusted_low=q[2], adjusted_high=q[3],
                sd_low_10000=small[0], sd_high_10000=small[1], jackknife_low=est - k * se, jackknife_high=est + k * se,
                boot_t_low=est - a[1] * se, boot_t_high=est - a[0] * se, boot_t_undefined=undefined)


def exchange(data, rng, draws):
    """Raw and max-T adjusted p values. The statistic is the difference divided by its root sum of squares."""
    images = sorted(data.image.unique())
    groups = list(data.groupby(KEYS))
    m = np.zeros((len(groups), len(images)))
    for r, (_, g) in enumerate(groups):
        m[r, [images.index(i) for i in g.image]] = g.sum_pp / g.lesions.sum()
    scale = np.sqrt((m ** 2).sum(1))
    seen = np.abs(m.sum(1)) / scale
    raw, best = np.zeros(len(groups)), np.zeros(len(groups))
    for _ in range(draws // 50000):
        flip = rng.choice([-1., 1.], (50000, len(images)))
        t = np.abs(flip @ m.T) / scale
        raw += (t >= seen - 1e-12).sum(0)
        best += (t.max(1)[:, None] >= seen - 1e-12).sum(0)
    return pd.DataFrame([k for k, _ in groups], columns=KEYS).assign(p_exchange=(raw + 1) / (draws + 1), p_exchange_adjusted=(best + 1) / (draws + 1))


def analyse(data, draws):
    rng = np.random.default_rng(20261228)
    rows = [dict(zip(KEYS, k), **intervals(g.sum_pp.to_numpy(float), g.lesions.to_numpy(float), rng, draws)) for k, g in data.groupby(KEYS)]
    return pd.DataFrame(rows).merge(exchange(data, rng, draws), on=KEYS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--draws", type=int, default=1000000)
    p.add_argument("--out", type=Path, default=ROOT / "output" / "recomputed" / "robust_intervals.csv")
    a = p.parse_args()
    table = analyse(pd.read_csv(a.results / "clusters_primary_shared.csv", dtype={"endpoint": str}), a.draws)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    print(table.round(4).to_string())
    stored = pd.read_csv(a.results / "robust_intervals.csv", dtype={"endpoint": str})
    if a.draws == 1000000:
        both = table.merge(stored, on=KEYS, suffixes=("", "_stored"), validate="one_to_one")
        gap = max((both[c] - both[c + "_stored"]).abs().max() for c in stored.columns if c not in KEYS)
        same = len(both) == len(stored) == len(table) and gap < 1e-6
        print(f"small-cluster checks: {len(both)} rows, largest difference from the stored table {gap:.1e} -> {'match' if same else 'MISMATCH'}")
        if not same:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
