"""Compare old and replacement MA evidence with a fixed whole-retina grader."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .biomarker_fusion import GlobalViews, apply_fusion, fit_fusion, local_table
from .data import Photos, read_manifest
from .features import collect
from .frozen_comparison import grading_report
from .ma_study import compare_provenance
from .paper_benchmark import check_independence
from .training import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "annotations", "checkpoint", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fresh-natural", type=Path)
    mode.add_argument("--exploratory", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--patch-batch", type=int, default=4)
    args = parser.parse_args()
    if min(args.bootstrap,args.patch_batch) < 1:
        parser.error("Bootstrap and patch batch must be positive")
    opts = argparse.Namespace(**json.loads((args.study/"config.json").read_text())["options"])
    opts.device, opts.patch_batch = args.device, args.patch_batch
    manifest = args.study/"development.csv"
    development = read_manifest(manifest)
    compare_provenance(args.checkpoint, args, manifest)
    selection = json.loads((args.study/"selection.json").read_text())
    if any(digest(args.study/p)!=fingerprint for p,fingerprint in selection["files"].items()):
        raise ValueError("A frozen study artifact changed")
    opts.graders = [(args.study/selection["arm"]).parent/"grader.pt"]
    opts.quality, opts.damage = args.study/"quality.pt", args.study/"damage.pt"
    winners = json.loads((args.study/"winners.json").read_text())
    paths = [args.study/Path(winners[k]["checkpoint"]).name for k in ("red", "bright", "vessel")]
    for k,path in zip(("red", "bright", "vessel"), paths):
        if digest(path) != winners[k]["sha256"]:
            raise ValueError(f"Frozen {k} specialist changed")
    if args.exploratory:
        external = development.loc[development.split == "test"]
    else:
        external = read_manifest(args.fresh_natural)
        used = pd.read_csv(args.annotations,dtype=str,keep_default_na=False)
        used["path"] = [str((args.annotations.resolve().parent/p).resolve()) for p in used.path]
        prior = pd.concat([development, used], ignore_index=True)
        check_independence(external, prior, "External fusion cohort")
        seen = {digest(p) for p in prior.path.unique() if Path(p).is_file()}
        fresh = [digest(p) for p in external.path]
        if set(external.split)!={"external"} or len(set(fresh)) != len(fresh) or set(fresh) & seen:
            raise ValueError("Expected independent external originals")
    args.out.mkdir(parents=True, exist_ok=False)

    def extract(rows):
        r = rows.loc[rows.grade >= 0]
        if r.empty:
            raise ValueError("Empty graded split for fusion evaluation")
        photos = Photos(r, opts.canvas, opts.view_seed, "natural")
        z = []
        table, _ = collect(GlobalViews(photos, opts.size), opts, z)
        old = local_table(photos, paths, opts)
        replacement = local_table(photos, paths[:1], opts, ma_checkpoint=args.checkpoint)
        keys = ["image", "variant"]
        ma = [c for c in replacement if c.startswith("bio_red_") and "_ma_" in c]
        if not ma:
            raise ValueError("Replacement did not produce MA features")
        if not old[keys].equals(replacement[keys]):
            raise ValueError("Old and new crops do not identify the same views")
        new = old.drop(columns=ma).merge(replacement[keys+ma], on=keys, validate="one_to_one")
        return dict(old=table.merge(old,on=keys,validate="one_to_one"),
                    new=table.merge(new,on=keys,validate="one_to_one"),
                    global_only=table), np.concatenate(z)

    fit, z_fit = extract(development[development.split == "fusion"])
    cal, z_cal = extract(development[development.split == "cal"])
    cols = [c for c in fit["old"] if c.startswith("bio_")]
    models = {name: fit_fusion(fit[name], z_fit, cal[name], z_cal, cols if name != "global_only" else [], opts.seed)
              for name in ("old", "new", "global_only")}
    bundle = args.out/"fusion_comparators.joblib"
    joblib.dump(models, bundle)
    (args.out/"protocol.json").write_text(json.dumps(dict(
        benchmark="MA-only channel swap, refit logistic fusion on the same development folds",
        exploratory=args.exploratory, fusion_bundle_sha256=digest(bundle),
        checkpoints={str(p):digest(p) for p in [*paths,*opts.graders,opts.quality,opts.damage,args.checkpoint]}), indent=2))
    test, z_test = extract(external)
    arms = dict(global_raw=test["global_only"])
    arms.update({name:apply_fusion(test[name], z_test, model) for name,model in models.items()})
    # The common reporter expects the raw grader and the global fusion control under these keys.
    names = {"global_raw":"global","global_only":"global_fusion_control",
             "old":"red+bright+vessel","new":"native_ma+bright+vessel"}
    scores, deltas = grading_report({names[k]:v for k,v in arms.items()}, args.bootstrap, opts.seed,
                                    baselines={"native_ma+bright+vessel":"red+bright+vessel"})
    scores.to_csv(args.out/"grading.csv", index=False)
    deltas.to_csv(args.out/"grading_deltas.csv", index=False)
    print(scores.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
