"""Compare saved fusion arms and local-evidence error scores on original test photographs."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

GRADE_METRICS = ("qwk", "macro_f1", "grade1_recall", "referable_sensitivity", "ref_auroc")


def add_regional_terms(table):
    """Pair local red-lesion evidence with local contrast and field coverage."""
    table = table.copy()
    terms = []
    for q in range(4):
        prefix = f"bio_red_q{q}"
        usable = table[f"{prefix}_field_fraction"]
        contrast = table[f"{prefix}_contrast"]
        for lesion in ("ma", "haemorrhage"):
            peak = table[f"{prefix}_{lesion}_peak"]
            name = f"regional_{lesion}_q{q}"
            table[f"{name}_supported_detection"] = usable * contrast * peak
            table[f"{name}_low_contrast_no_detection"] = usable * (1 - 2 * contrast) * (1 - peak)
            terms.extend([f"{name}_supported_detection", f"{name}_low_contrast_no_detection"])
    return table, terms


def grading_report(arms, count, seed, *, baselines=None):
    from .evaluation import classifier_summary

    results, contrasts = [], []
    view = arms["global"]
    rng = np.random.default_rng(seed)
    for group, keep in (("all_originals", view.grade >= 0),
                        ("lower_quality_originals", (view.grade >= 0) & view.quality.isin([1, 2]))):
        if not keep.any():
            continue
        subset = {k: t.loc[keep].reset_index(drop=True) for k, t in arms.items()}
        blocks = list(subset["global"].groupby("patient", sort=False).indices.values())
        point = {k: classifier_summary(t) for k, t in subset.items()}
        results.extend(dict(group=group, arm=k, patients=len(blocks), **m) for k, m in point.items())
        samples = {k: [] for k in arms}
        for _ in range(count):
            positions = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
            for k, t in subset.items():
                metrics = classifier_summary(t.iloc[positions])
                samples[k].append([metrics[m] for m in GRADE_METRICS])
        for k in arms:
            if k == "global":
                continue
            baseline = (baselines[k] if baselines is not None and k in baselines
                        else "global" if k == "global_fusion_control" else "global_fusion_control")
            delta = np.asarray(samples[k]) - np.asarray(samples[baseline])
            for j, m in enumerate(GRADE_METRICS):
                valid = delta[:, j][np.isfinite(delta[:, j])]
                interval = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
                contrasts.append(dict(group=group, arm=k, baseline=baseline, metric=m,
                                      difference=point[k][m]-point[baseline][m],
                                      ci_low=interval[0], ci_high=interval[1], usable_bootstraps=len(valid)))
    return pd.DataFrame(results), pd.DataFrame(contrasts)


def run(args):
    import joblib

    from .biomarker_fusion import GlobalViews, apply_fusion, local_table, split_policy
    from .data import Photos, read_manifest
    from .evaluation import augrc
    from .features import D, Q, U, collect
    from .lesion_visibility import compare
    from .policy import errors, fit_one
    from .training import digest

    root, out = args.run.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    frozen = json.loads((root / "selection.json").read_text())
    for name, expected in frozen["files"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Frozen artifact changed: {name}")
    opts = argparse.Namespace(**json.loads((root / "config.json").read_text())["options"])
    if args.device:
        opts.device = args.device
    experiment = (root / frozen["arm"]).parent
    grader = experiment / "grader.pt"
    opts.graders = [grader]
    opts.quality, opts.damage = root / "quality.pt", root / "damage.pt"
    frame = read_manifest(root / "development.csv")
    winners = json.loads((root / "winners.json").read_text())
    kinds = [k for k in ("red", "bright", "vessel") if k in winners]
    if "red" not in kinds:
        raise ValueError("A saved red specialist is required")
    paths = []
    for kind in kinds:
        winner = winners[kind]
        path = root / Path(winner["checkpoint"]).name
        if digest(path) != winner["sha256"]:
            raise ValueError(f"Specialist checkpoint changed: {kind}")
        paths.append(path)

    photos = Photos(frame.loc[frame.split == "test"], opts.canvas, opts.view_seed, "natural",
                    cache_dir=getattr(opts, "cache_dir", None))
    embeddings = []
    test, meta = collect(GlobalViews(photos, opts.size), opts, embeddings)
    local = local_table(photos, paths, opts)
    keys = ["image", "variant"]
    if not test[keys].equals(local[keys]):
        raise ValueError("Global and local test views differ")
    test = test.merge(local, on=keys, validate="one_to_one", sort=False)
    arm_names = list(dict.fromkeys(["global_fusion_control", "red", "+".join(kinds)]))
    arms = {"global": test}
    artifacts = {"grader": digest(grader), "quality": digest(opts.quality), "damage": digest(opts.damage)}
    artifacts.update({f"specialist_{k}": winners[k]["sha256"] for k in kinds})
    for name in arm_names:
        path = experiment / name / "fusion.joblib"
        bundle = joblib.load(path)
        old = joblib.load(path.parent / "checker.joblib")["meta"]
        expected = dict(meta, fusion=digest(path), specialists={
            k: winners[k]["sha256"] for k in kinds if k in name.split("+")})
        if old != expected:
            raise ValueError(f"Model or fusion metadata mismatch for {name}")
        arms[name] = apply_fusion(test, np.concatenate(embeddings), bundle)
        artifacts[name] = expected["fusion"]
    grading, deltas = grading_report(arms, args.bootstrap, opts.seed)

    def originals(split):
        path = experiment / f"{split}.inputs.csv"
        t = pd.read_csv(path, dtype={"image": str, "patient": str})
        t = t.loc[(t.variant == "original") & (t.grade >= 0)].copy()
        if t.empty or set(t.split) != {split}:
            raise ValueError(f"No labelled original {split} rows")
        artifacts[split] = digest(path)
        return t

    fit = originals("fit").reset_index(drop=True)
    policy, _ = split_policy(originals("policy"), opts.split_seed)
    risk_test = test.loc[(test.grade >= 0) & test.quality.isin([1, 2])].sort_values("image").reset_index(drop=True)
    if risk_test.empty or policy.empty:
        raise ValueError("The risk comparison needs lower-quality test rows and policy rows")
    if (set(fit.patient) & set(policy.patient) or set(fit.patient) & set(risk_test.patient)
            or set(policy.patient) & set(risk_test.patient)):
        raise ValueError("Risk fitting, threshold calibration and test patients must be disjoint")
    fit, regional = add_regional_terms(fit)
    policy, _ = add_regional_terms(policy)
    risk_test, _ = add_regional_terms(risk_test)
    red = [c for c in fit if c.startswith("bio_red_")]
    base = U + Q + D
    columns = {"confidence": U, "confidence_quality": U + Q, "global_damage": base,
               "local_red_evidence": base + red, "regional_red_interactions": base + red + regional}
    risks, thresholds = {}, {}
    label = errors(fit, "grade")
    for name, cols in columns.items():
        model = fit_one(fit, cols, label, False, opts.seed)
        risks[name] = model.predict_proba(risk_test[cols])[:, 1]
        thresholds[name] = float(np.quantile(model.predict_proba(policy[cols])[:, 1],
                                             args.coverage, method="inverted_cdf"))
    risk = pd.DataFrame(compare(risk_test, risks, thresholds, args.coverage, args.bootstrap, opts.seed))
    ranking = pd.DataFrame([dict(method=name, augrc=augrc(errors(risk_test, "grade"), score))
                            for name, score in risks.items()])
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        for name, table in (("grading", grading), ("grading_deltas", deltas),
                            ("deferral", risk), ("risk_ranking", ranking)):
            table.to_csv(stage / f"{name}.csv", index=False)
        (stage / "settings.json").write_text(json.dumps(dict(
            experiment=experiment.name, coverage=args.coverage, bootstrap=args.bootstrap,
            artifacts=artifacts, columns=columns, thresholds=thresholds,
            cohort="Previously inspected holdout, exploratory",
            regional="Hand-designed contrast/evidence interactions, not supervised visibility probabilities"),
            indent=2))
        stage.rename(out)
    print(f"Results: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device")
    parser.add_argument("--coverage", default=.9, type=float, choices=[.8, .9])
    parser.add_argument("--bootstrap", default=1000, type=int)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    run(args)


if __name__ == "__main__":
    main()
