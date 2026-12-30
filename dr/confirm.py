"""Evaluate the frozen biomarker winner on held-out eyes in a separate invocation."""
import argparse
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np

from .biomarker_fusion import GlobalViews, apply_fusion, local_table, make_views
from .data import read_manifest
from .evaluation import evaluate
from .features import collect
from .training import digest


def freeze_selection(root, arm, coverage):
    checker = joblib.load(arm/"checker.joblib")
    part = checker["targets"]["grade"]
    router = part.get("routing_model", "P6")
    files = [root/name for name in ("config.json", "development.csv", "winners.json",
                                    "quality.pt", "damage.pt", "policy_selection.csv")]
    files.extend([arm.parent/"grader.pt", arm/"checker.joblib"])
    specialists = {}
    if "fusion" in checker["meta"]:
        files.append(arm/"fusion.joblib")
        winners = json.loads((root/"winners.json").read_text())
        for kind, expected in checker["meta"]["specialists"].items():
            path = root/Path(winners[kind]["checkpoint"]).name
            if digest(path) != expected:
                raise ValueError(f"Selected specialist changed: {kind}")
            specialists[kind] = path.name
            files.append(path)
    manifest = dict(version=1, arm=str(arm.relative_to(root)), coverage=coverage,
                    router=router, cutoff=part["thresholds"][router][coverage],
                    specialists=specialists, files={str(p.relative_to(root)):digest(p) for p in files})
    with (root/"selection.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)


def confirm(root, device=None):
    root = Path(root).resolve()
    frozen = json.loads((root/"selection.json").read_text())
    if frozen["version"] != 1:
        raise ValueError("Unsupported frozen selection version")
    for name, expected in frozen["files"].items():
        if digest(root/name) != expected:
            raise ValueError(f"Frozen artifact changed: {name}")
    final = root/"confirmation"
    if final.exists():
        raise FileExistsError(f"Confirmation already published: {final}")
    opts = argparse.Namespace(**json.loads((root/"config.json").read_text())["options"])
    if device:
        opts.device = device
    arm = root/frozen["arm"]
    opts.graders = [arm.parent/"grader.pt"]
    opts.damage, opts.quality = root/"damage.pt", root/"quality.pt"
    frame = read_manifest(root/"development.csv")
    checker = joblib.load(arm/"checker.joblib")
    part = checker["targets"]["grade"]
    router = part.get("routing_model", "P6")
    if (router != frozen["router"] or
            part["thresholds"][router][frozen["coverage"]] != frozen["cutoff"]):
        raise ValueError("Frozen cutoff differs from the selected checker")
    views = make_views(frame, "test", opts)
    pooled = []
    fused = str((arm/"fusion.joblib").relative_to(root)) in frozen["files"]
    table, meta = collect(GlobalViews(views, opts.size), opts, pooled if fused else None)
    if fused:
        paths = [root/name for name in frozen["specialists"].values()]
        if paths:
            local = local_table(views, paths, opts)
            keys = ["image","variant"]
            if not table[keys].equals(local[keys]):
                raise ValueError("Local and global test views differ")
            table = table.merge(local, on=keys, validate="one_to_one", sort=False)
        table = apply_fusion(table, np.concatenate(pooled), joblib.load(arm/"fusion.joblib"))
        meta.update(fusion=digest(arm/"fusion.joblib"),
                    specialists={kind:frozen["files"][name] for kind,name in frozen["specialists"].items()})
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)/"confirmation"
        stage.mkdir()
        table.to_csv(stage/"test.csv", index=False)
        (stage/"test.meta.json").write_text(json.dumps(meta))
        evaluate(argparse.Namespace(features=stage/"test.csv",checker=arm/"checker.joblib",
                                    out=stage/"reports",bootstrap=opts.bootstrap))
        (stage/"selection.json").write_text(json.dumps(frozen, indent=2))
        stage.rename(final)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", help="Defaults to the development device")
    args = parser.parse_args()
    print(confirm(args.run, args.device))


if __name__ == "__main__":
    main()
