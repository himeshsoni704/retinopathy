#!/usr/bin/env python3
"""Two checks of the external test that were added after its results: DDR photographs with a grey background left out,
and TJDR photographs of the same eye treated as one unit. Uses the local per-photograph files of external_test.py."""
import argparse
import json
from pathlib import Path

import pandas as pd

from external_summary import interval, table

CONFIG = Path(__file__).resolve().parents[1] / "configs/external_sensitivity.json"


def views(entries, name):
    out = []
    for entry in entries:
        arch, seed, folder = entry.split(":")
        main = next(iter(json.loads((Path(folder) / name / "used_cuts.json").read_text())))
        for f in sorted((Path(folder) / name).glob("*.json")):
            if f.name != "used_cuts.json":
                d = json.loads(f.read_text())
                out += [dict(x, photograph=d["photograph"], detector=f"{arch}-{seed}") for x in d["views"] if x["cut"] == main and x["rule"] == "iou25"]
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True, help="Entries of the form arch:seed:folder")
    p.add_argument("--name", required=True, help="Start of the output file name")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    c, rows = json.loads(CONFIG.read_text()), []
    ddr, tjdr = views(a.runs, "ddr_test"), views(a.runs, "tjdr_test")
    same = {n: pair[0] for pair in c["tjdr_test_same_eye"] for n in pair}
    for check, before, after in (("grey background left out", ddr, ddr[~ddr.photograph.isin(c["ddr_test_grey_background"])]),
                                 ("same eye as one unit", tjdr, tjdr.assign(photograph=tjdr.photograph.replace(same)))):
        for (family, level), g in after.groupby(["family", "level"]):
            b = before[(before.family == family) & (before.level == level)]
            rows.append(dict(set="DDR" if before is ddr else "TJDR", check=check, family=family, level=level, photographs_before=b.photograph.nunique(), photographs=g.photograph.nunique(),
                             estimate_before=interval(*table(b, "target", "matched"))["estimate"], **interval(*table(g, "target", "matched"))))
    pd.DataFrame(rows).to_csv(a.out / f"{a.name}_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
