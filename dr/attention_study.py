"""Freeze a spatial reliability study before scoring an external cohort."""
import argparse
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
import torch

from .attention_cache import atomic_json, attach_grades, checked_cache, natural_cache, pair_cache
from .attention_evaluation import COVERAGES, evaluate, labels
from .attention_fit import (apply_calibration, calibrate, fit_linear, fit_neural, grade_linkage,
                            linear_scores, lock_linkage, neural_scores, referral_control, train_old_probes)
from .attention_model import ARMS
from .data import read_manifest
from .ma_metrics import BUDGETS
from .ma_study import compare_provenance, lesion_manifest, setup
from .paper_benchmark import check_independence, clean_counts, lesion_threshold
from .prepare_independent import EYE
from .runtime import environment
from .training import device_for, digest


def frozen_inputs(args):
    manifest = args.study / "development.csv"
    opts = argparse.Namespace(**json.loads((args.study / "config.json").read_text())["options"])
    opts.device, opts.precision = args.device, "fp32"
    opts.batch, opts.workers = args.batch, args.workers
    selection = json.loads((args.study / "selection.json").read_text())
    for path, fingerprint in selection["files"].items():
        if digest(args.study / path) != fingerprint:
            raise ValueError(f"Frozen artifact changed: {path}")
    opts.graders = [(args.study / selection["arm"]).parent / "grader.pt"]
    opts.quality, opts.damage = args.study / "quality.pt", args.study / "damage.pt"
    winners = json.loads((args.study / "winners.json").read_text())
    paths = []
    for kind in ("red", "bright", "vessel"):
        candidate = winners[kind]
        ck = args.study / Path(candidate["checkpoint"]).name
        if digest(ck) != candidate["sha256"]:
            raise ValueError(f"Frozen {kind} specialist changed")
        paths.append(ck)
    compare_provenance(args.native, args, manifest)
    artifacts = [manifest, args.annotations, args.native, *opts.graders, opts.quality, opts.damage, *paths]
    code = sorted(Path(__file__).parent.glob("attention_*.py"))
    signature = dict(schema=1, checkpoints={str(path): digest(path) for path in artifacts},
                     code={path.name: digest(path) for path in code},
                     canvas=opts.canvas, size=opts.size, view_seed=opts.view_seed,
                     preprocessor_precision="fp32", environment=environment(torch.device(args.device)))
    return opts, paths, signature


def training_inputs(args, opts, paths, signature):
    dev, registered, _ = setup(args)
    select = registered[registered.split == "select"]
    paired_rows = attach_grades(select, args.grade_ledger)
    if args.require_grade_linkage and not (paired_rows.grade >= 0).any():
        raise ValueError("A verified IDRiD grade ledger is required for full-study lesion/error linkage")
    # Thresholds are fit once on specialist-selection eyes. The external cohort is never read here.
    thresholds = args.out / "lesion_thresholds.json"
    if not thresholds.exists():
        from .attention_tokens import Extractor
        extractor = Extractor(paths, None, torch.device(args.device), args.patch_batch, opts.canvas)
        def both(photo):
            maps, _ = extractor.maps(photo, None, features=False, red_only=True)
            return np.stack([maps[k] for k in ("ma", "haemorrhage")])
        counts = clean_counts(select, both, {k: [*np.linspace(.05, .95, 19), 1.01]
                                             for k in ("ma", "haemorrhage")}, opts.canvas)
        he = counts[counts.lesion == "haemorrhage"]
        state = torch.load(args.native, map_location="cpu", weights_only=True)
        ma = state["calibrated_thresholds"][BUDGETS.index(args.ma_budget)]
        atomic_json(thresholds, dict(ma=str(ma), haemorrhage=str(lesion_threshold(
            he.groupby("cut", as_index=False)[["hits", "fp"]].sum(), len(select)))))
    cuts = {k: float(v) for k, v in json.loads(thresholds.read_text()).items()}
    pairs, pair_table = pair_cache(paired_rows, args, opts, paths, args.native,
                                   args.out/"cache"/"pairs", signature, cuts)
    linkage = grade_linkage(pair_table)
    linkage.to_csv(args.out/"grade_linkage.csv", index=False)
    if args.require_grade_linkage and not (linkage.status == "development_group_held_out").any():
        raise ValueError("Insufficient verified paired grading outcomes for the required linkage stage")
    fit = natural_cache(dev[(dev.split == "fit") & (dev.grade >= 0)], args, opts, paths,
                        args.native, args.out/"cache"/"fit", signature)
    cal = natural_cache(dev[(dev.split == "policy") & (dev.grade >= 0)], args, opts, paths,
                        args.native, args.out/"cache"/"calibration", signature)
    if set(fit["patient"]) & set(cal["patient"]):
        raise ValueError("Development fit and calibration patients overlap")
    return fit, cal, pairs


def freeze(args, fit, cal, pairs):
    root = args.out / "models"
    root.mkdir(exist_ok=True)
    ledger = root / "locked.json"
    if ledger.exists():
        return
    for name, data in (("fit", fit), ("calibration", cal)):
        y = labels(data)[0]
        if any(np.unique(y[:, k]).size != 2 for k in range(2)):
            raise ValueError(f"{name} must include both outcomes for grade and referral errors")
    probes = train_old_probes(pairs)
    atomic_json(root / "retention_support.json", {
        "views": len(pairs["retained"]), "retained": int(pairs["retained"].sum()),
        "probes_supported": [i for i, model in enumerate(probes) if model is not None]})
    linkage_path = root / "linkage.joblib"
    paired_rows = pd.read_csv(args.out/"cache"/"pairs"/"paired_views.csv", dtype={"patient": str})
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as stage:
        joblib.dump(lock_linkage(paired_rows), stage)
    Path(stage.name).replace(linkage_path)
    hashes = {linkage_path.name: digest(linkage_path)}
    for seed in args.seeds:
        for arm in (*ARMS, "referral_score_only"):
            path = root / f"{seed}-{arm}.joblib"
            if not path.exists():
                stats = dict(parameters=0, seconds=0., gpu_peak_bytes=None)
                if arm.startswith("referral_score"):
                    model, norm = None, None
                    raw = referral_control(cal)
                    # This control is a ranker, not an estimated error probability.
                    calibrators = None
                    cutoffs = np.quantile(raw.T, COVERAGES, axis=1, method="inverted_cdf").T
                else:
                    if arm in ARMS[:5]:
                        model = fit_linear(arm, fit, probes)
                        norm = None
                        raw = linear_scores(arm, model, cal, probes)
                        stats["parameters"] = sum(m[-1].coef_.size + m[-1].intercept_.size for m in model)
                    else:
                        model, norm, stats = fit_neural(args, arm, fit, pairs, seed, path.with_suffix(".epochs.pt"))
                        raw, _, _ = neural_scores(model, norm, cal, args)
                    calibrators, cutoffs = calibrate(cal, raw)
                with tempfile.NamedTemporaryFile(dir=root, delete=False) as stage:
                    joblib.dump(dict(model=model, norm=norm, calibrators=calibrators, cutoffs=cutoffs,
                                     probes=probes, stats=stats), stage)
                Path(stage.name).replace(path)
                print(f"Locked {seed} {arm}", flush=True)
            path.with_suffix(".epochs.pt").unlink(missing_ok=True)
            hashes[path.name] = digest(path)
    atomic_json(ledger, hashes)


def external_data(args, opts, paths, signature):
    cohort = read_manifest(args.test)
    if (cohort.empty or set(cohort.split) != {"external"} or (cohort.grade < 0).any()
            or cohort.grade.ge(2).nunique() != 2):
        raise ValueError("External manifest needs labelled original images and both referral classes")
    dev, annotations, _ = setup(args)
    used = pd.concat([dev, annotations, *(read_manifest(p) for p in args.exclude_manifest)], ignore_index=True)
    if args.cohort == "untouched" and not (args.cohort_provenance and args.exclude_manifest):
        raise ValueError("Untouched evaluation requires provenance and prior cohort exclusion manifests")
    check_independence(cohort, used, "External cohort")
    def eye_ids(frame):
        return set(frame.image.map(lambda i: Path(str(i)).stem.casefold()).str.extract(EYE, expand=False).dropna())
    if eye_ids(cohort) & eye_ids(used):
        raise ValueError("External EyePACS IDs share patient stems with an earlier cohort")
    files = [digest(path) for path in cohort.path]
    known = {digest(path) for path in set(used.path) if Path(path).is_file()}
    if len(set(files)) != len(files) or set(files) & known:
        raise ValueError("External data contain exact duplicates or matches to prior cohorts")
    sig = dict(**signature, cohort=args.cohort, manifest=digest(args.test),
               prior_manifests={str(p): digest(p) for p in args.exclude_manifest},
               cohort_provenance=digest(args.cohort_provenance) if args.cohort_provenance else None)
    root = args.out / "evaluation" / (args.cohort + "-" + digest(args.test)[:12])
    return natural_cache(cohort, args, opts, paths, args.native, root/"features", sig), root


def report(args, opts, paths, signature):
    root = args.out / "models"
    locked = json.loads((root / "locked.json").read_text())
    if any(digest(root / p) != hash_ for p, hash_ in locked.items()):
        raise ValueError("A locked reliability checkpoint changed")
    data, out = external_data(args, opts, paths, signature)
    if args.confirm_lesions:
        confirmation = lesion_manifest(args.confirm_lesions)
        if "haemorrhage" not in confirmation:
            raise ValueError("Confirmation needs registered MA and haemorrhage masks")
        dev, annotations, _ = setup(args)
        used = pd.concat([dev, annotations], ignore_index=True)
        check_independence(confirmation, used, "Paired confirmation")
        seen = {digest(path) for path in set(used.path) if Path(path).is_file()}
        held = [digest(path) for path in confirmation.path]
        if len(set(held)) != len(held) or set(held) & seen:
            raise ValueError("Paired confirmation images duplicate development images")
        confirmation = attach_grades(confirmation, args.confirm_grades)
        cuts = {k: float(v) for k, v in json.loads((args.out/"lesion_thresholds.json").read_text()).items()}
        target = out / "paired_confirmation"
        _, paired = pair_cache(confirmation, args, opts, paths, args.native, target,
                               dict(**signature, scope="independent_or_held_out_declared_lesion_manifest"), cuts)
        grade_linkage(paired, joblib.load(root/"linkage.joblib")).to_csv(
            target/"locked_grade_linkage.csv", index=False)
    aggregate = []
    for seed in args.seeds:
        dest = out / f"seed-{seed}"
        dest.mkdir(exist_ok=True)
        if not (dest / "complete.json").exists():
            risks, cutoffs, ranks, resources = {}, {}, {}, []
            for arm in (*ARMS, "referral_score_only"):
                state = joblib.load(root / f"{seed}-{arm}.joblib")
                elapsed, peak = None, None
                if arm == "referral_score_only":
                    raw = referral_control(data)
                elif arm in ARMS[:5]:
                    raw = linear_scores(arm, state["model"], data, state["probes"])
                else:
                    raw, elapsed, peak = neural_scores(state["model"], state["norm"], data, args)
                risks[arm] = (apply_calibration(state["calibrators"], raw)
                              if state["calibrators"] is not None else raw)
                cutoffs[arm], ranks[arm] = state["cutoffs"], raw
                resources.append(dict(arm=arm, **state["stats"], head_eval_seconds=elapsed, head_eval_gpu_bytes=peak))
            results = evaluate(data, risks, cutoffs, args.bootstrap, seed, ranks)
            # A ranking control has no calibrated failure probabilities.
            ranking = results["ranking"]
            ranking.loc[ranking.arm == "referral_score_only", ["ece", "brier", "nll"]] = np.nan
            routes = []
            from .features import D
            for arm, value in risks.items():
                for target, probability, cutoff in zip(("grade","referral"), value.T, cutoffs[arm][:, 2]):
                    f = data["global_features"]
                    rejected_quality = f[:, 12] >= .5
                    acquisition = f[:, 13:][:, [D.index("d_" + x) for x in
                                                 ("defocus", "motion", "vignette", "exposure")]].max(1) >= .5
                    route = np.where(probability <= cutoff, "accept",
                                     np.where(rejected_quality & acquisition, "retake_candidate", "review"))
                    routes.extend(dict(image=image, arm=arm, target=target, route=decision)
                                  for image, decision in zip(data["image"], route))
            results["routing_fixed90"] = pd.DataFrame(routes)
            results["resources"] = pd.DataFrame(resources)
            for name, frame in results.items():
                frame.to_csv(dest / f"{name}.csv", index=False)
            atomic_json(dest/"complete.json", dict(seed=seed, rows=len(data["image"]),
                                                   patients=len(set(data["patient"])), bootstrap=args.bootstrap))
        aggregate.append(pd.read_csv(dest/"operating.csv").assign(seed=seed))
    table = pd.concat(aggregate, ignore_index=True)
    table.to_csv(out / "all_seeds.csv", index=False)
    columns = ["grade_risk", "referral_risk", "missed_rate", "false_referral_rate"]
    table.groupby(["target", "mode", "nominal_coverage", "arm"])[columns].agg(
        ["mean", "std"]).to_csv(out / "seed_summary.csv")
    atomic_json(out / "summary.json", dict(cohort=args.cohort, seeds=args.seeds, photos=len(data["image"]),
                                          patients=len(set(data["patient"])), coverages=COVERAGES,
                                          primary="I vs F and E, referral missed rate at 90% matched coverage",
                                          intervals="Per seed, patient paired; summary SD across trained seeds"))
    print(f"Reports: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "fit", "evaluate", "all"))
    for name in ("study", "annotations", "native", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    for name in ("grade-ledger", "test", "cohort-provenance", "confirm-lesions", "confirm-grades"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--exclude-manifest", action="append", type=Path, default=[])
    parser.add_argument("--cohort", choices=("historical", "untouched"), default="historical")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 17, 29])
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--patch-batch", type=int, default=2)
    parser.add_argument("--pair-cap", type=int, default=2)
    parser.add_argument("--pair-seed", type=int, default=11)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--layers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--ma-budget", choices=BUDGETS, type=float, default=1.)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--aux-weight", type=float, default=.5)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--require-grade-linkage", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.patch_batch, args.pair_cap, args.bootstrap, args.lr, args.aux_weight) <= 0 or args.workers < 0:
        parser.error("Invalid batch, optimiser or study counts")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds")
    if bool(args.confirm_lesions) != bool(args.confirm_grades):
        parser.error("Confirmation requires both registered lesions and verified grades")
    if args.stage in ("evaluate", "all") and not args.test:
        parser.error("An explicitly identified evaluation cohort is required")
    args.study, args.native, args.annotations = (p.resolve() for p in (args.study, args.native, args.annotations))
    args.device = str(device_for(args.device))
    opts, paths, signature = frozen_inputs(args)
    config = {k: v for k, v in vars(args).items()
              if k not in {"stage", "out", "test", "cohort", "exclude_manifest", "cohort_provenance", "confirm_lesions", "confirm_grades"}}
    config["grade_ledger"] = digest(args.grade_ledger) if args.grade_ledger else None
    checked_cache(args.out, dict(**signature, settings=config))
    if args.stage in ("cache", "fit", "all"):
        fit, cal, pairs = training_inputs(args, opts, paths, signature)
        if args.stage != "cache":
            freeze(args, fit, cal, pairs)
    if args.stage in ("all", "evaluate"):
        report(args, opts, paths, signature)


if __name__ == "__main__":
    main()
