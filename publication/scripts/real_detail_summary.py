#!/usr/bin/env python3
"""Tables of extension 2 of EXTERNAL_TEST_PROTOCOL.md, from the local files of repeat_photographs.py."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from external_summary import draws, interval

GAP, RULES = .1, ("iou25", "overlap")


def eyes(pairs):
    """Photographs that could be registered with each other show the same eye."""
    parent = {}

    def top(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for p in pairs:
        if "links" in p:
            parent[top(p["a"])] = top(p["b"])
    return {x: top(x) for x in list(parent)}


def hits(folder, rule):
    cut = next(iter(json.loads((folder / "used_cuts.json").read_text())))     # the main score cut is listed first
    found = {}
    for f in folder.glob("*.json"):
        if f.name != "used_cuts.json":
            d = json.loads(f.read_text())
            found[d["photograph"]] = set(d["hits"][f"{cut}/{rule}"])
    return found


def difference(d, columns, equal=False):
    """Sharper minus other photograph, averaged over detectors, with whole eyes resampled."""
    s = d.groupby("eye")[[f"s_{c}" for c in columns]].sum().to_numpy(np.float32)
    o = d.groupby("eye")[[f"o_{c}" for c in columns]].sum().to_numpy(np.float32)
    n = np.repeat(d.groupby("eye").size().to_numpy(np.float32)[:, None], len(columns), 1)
    if equal:
        s, o, n = s / n, o / n, np.ones_like(n)
    e = interval(100 * (s - o), n)
    # Exchange test: without an effect of detail, the two photographs of an eye can be swapped.
    each = ((s - o) / n.sum(0)).mean(1)
    swaps = np.random.default_rng(29).choice([-1.0, 1.0], (100_000, len(each))) @ each
    p = (1 + (np.abs(swaps) >= abs(each.sum()) - 1e-9).sum()) / 100_001
    return dict(haemorrhages=len(d), pairs=d.pair.nunique(), eyes=len(s), found_sharper=float((100 * s.sum(0) / n.sum(0)).mean()), found_other=float((100 * o.sum(0) / n.sum(0)).mean()),
                **{k: e[k] for k in ("estimate", "ci_low", "ci_high")}, exchange_p=float(p))


def slopes(x, y, group, names):
    """Least squares without intercept, whole groups resampled. Slopes are points per doubling of detail."""
    code, k = pd.factorize(group)[0], x.shape[1]
    xx, xy = np.zeros((code.max() + 1, k, k)), np.zeros((code.max() + 1, k))
    np.add.at(xx, code, x[:, :, None] * x[:, None]), np.add.at(xy, code, x * y[:, None])
    fit = np.linalg.solve(xx.sum(0), xy.sum(0))
    w = draws(len(xx)).astype(float)
    a, b = np.einsum("dg,gij->dij", w, xx, optimize=True), w @ xy
    good = np.linalg.cond(a) < 1e8
    boot = np.linalg.solve(a[good], b[good][..., None])[..., 0]
    rows = [dict(term=n, estimate=fit[i], ci_low=np.quantile(boot[:, i], .025), ci_high=np.quantile(boot[:, i], .975)) for i, n in enumerate(names)]
    gap = boot[:, 0] - boot[:, 1]
    rows.append(dict(term=f"{names[0]} minus {names[1]}", estimate=fit[0] - fit[1], ci_low=np.quantile(gap, .025), ci_high=np.quantile(gap, .975)))
    return [dict(r, estimate=100 * np.log(2) * r["estimate"], ci_low=100 * np.log(2) * r["ci_low"], ci_high=100 * np.log(2) * r["ci_high"], groups=len(xx), haemorrhages=len(x)) for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True, help="Output of repeat_photographs.py pairs")
    p.add_argument("--measure", type=Path, required=True, help="Output of repeat_photographs.py measure")
    p.add_argument("--stronger", nargs="+", required=True, help="Entries of the form arch:seed:folder")
    p.add_argument("--first", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pairs, m = json.loads(a.pairs.read_text()), pd.read_csv(a.measure)
    eye, repeats, model = eyes(pairs), [], []
    links = pd.DataFrame([dict(l, pa=q["a"], pb=q["b"], pair=f"{q['a']}/{q['b']}", eye=eye[q["a"]], field=q["field"]) for q in pairs for l in q.get("links", [])])
    links["gap"] = links.detail_b - links.detail_a
    unmeasured = int(links.gap.isna().sum())
    links = links.dropna(subset=["gap"]).reset_index(drop=True)
    size = links.gap.abs()
    third = np.quantile(size, [1 / 3, 2 / 3])
    largest = links.pair.value_counts().index[0]
    for group, entries in (("stronger", a.stronger), ("first", a.first)):
        for rule in RULES:
            names = []
            for entry in entries:
                arch, seed, folder = entry.split(":")
                h, name = hits(Path(folder), rule), f"{arch}-{seed}"
                fa, fb = (np.array([k in h[n] for n, k in zip(links[pp], links[kk])], float) for pp, kk in (("pa", "a"), ("pb", "b")))
                links[f"s_{name}"], links[f"o_{name}"], links[f"d_{name}"] = np.where(links.gap > 0, fb, fa), np.where(links.gap > 0, fa, fb), fb - fa
                names.append(name)
            wide = size >= GAP
            sets = {"gap of at least 0.1": wide, "any gap": size >= 0, "smallest third of gaps": size <= third[0], "middle third of gaps": (size > third[0]) & (size <= third[1]), "largest third of gaps": size > third[1],
                    "gap of at least 0.1, without the largest pair": wide & (links.pair != largest)}
            for label, use in sets.items():
                repeats.append(dict(group=group, rule=rule, detectors="mean", subset=label, main=group == "stronger" and rule == "iou25" and label == "gap of at least 0.1", **difference(links[use], names)))
            repeats.append(dict(group=group, rule=rule, detectors="mean", subset="gap of at least 0.1, every eye with the same weight", main=False, **difference(links[wide], names, True)))
            repeats += [dict(group=group, rule=rule, detectors=n, subset="gap of at least 0.1", main=False, **difference(links[wide], [n])) for n in names]
            y = links[[f"d_{n}" for n in names]].mean(axis=1).to_numpy()
            model += [dict(analysis="repeat photographs", group=group, rule=rule, **r) for r in slopes(links[["gap", "field"]].to_numpy(), y, links.eye, ["detail on the haemorrhage", "detail over the photograph"])]
            if group == "stronger":
                d = m.dropna().copy()
                found = [hits(Path(e.split(":")[2]), rule) for e in entries]
                d["y"] = [np.mean([k in h[n] for h in found]) for n, k in zip(d.photograph, d.haemorrhage)]
                d["log_area"] = np.log(d.area)
                columns = ["detail", "nearby", "log_area", "y"]
                d = d[d.groupby("photograph").haemorrhage.transform("size") > 1]
                x = d[columns] - d.groupby("photograph")[columns].transform("mean")
                model += [dict(analysis="all marked haemorrhages", group=group, rule=rule, photographs=d.photograph.nunique(), **r) for r in slopes(x[columns[:3]].to_numpy(), x.y.to_numpy(), d.photograph.map(lambda n: eye.get(n, n)), ["detail on the haemorrhage", "detail nearby", "log area"])]
    pd.DataFrame(repeats).to_csv(a.out / "real_detail_repeats.csv", index=False)
    pd.DataFrame(model).to_csv(a.out / "real_detail_model.csv", index=False)
    print("without a measured gap:", unmeasured, "thirds:", third.round(3))


if __name__ == "__main__":
    main()
