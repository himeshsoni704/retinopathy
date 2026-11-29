"""Evaluate frozen lesion detectors and a mask-free regional deferral model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

LESIONS = ("ma", "haemorrhage")
IMAGE_COLS = ["sharpness", "contrast", "field_fraction"]
HEAT_COLS = ["peak", "mean", "high_fraction"]


def tiles(photo, maps):
    """Extract identical mask-free features for synthetic and natural views."""
    field = np.asarray(photo).max(axis=2) > 12
    grey = np.asarray(photo.convert("L"), dtype=float) / 255
    sharpness = ndimage.laplace(grey)
    valid = ndimage.binary_erosion(field)
    if not valid.any():
        valid = field
    rows = []
    for y, ys in enumerate(np.array_split(np.arange(grey.shape[0]), 8)):
        for x, xs in enumerate(np.array_split(np.arange(grey.shape[1]), 8)):
            ix = np.ix_(ys, xs)
            inside = valid[ix]
            for k, name in enumerate(LESIONS):
                scores = maps[k][ix][inside]
                rows.append(dict(lesion=name, tile_y=y, tile_x=x,
                                 field_fraction=float(inside.mean()),
                                 contrast=grey[ix][inside].std() if len(scores) else 0.,
                                 sharpness=sharpness[ix][inside].var() if len(scores) else 0.,
                                 peak=scores.max() if len(scores) else 0.,
                                 mean=scores.mean() if len(scores) else 0.,
                                 high_fraction=(scores >= .5).mean() if len(scores) else 0.))
    return pd.DataFrame(rows)


def lesion_threshold(counts, images):
    """Choose highest clean sensitivity at at most 1 FP/image on development."""
    viable = counts.loc[counts.fp <= images]
    return float(viable.sort_values(["hits", "fp", "cut"],
                                   ascending=[False, True, True]).iloc[0].cut)


def check_independence(fresh, used, label):
    for key in ("patient", "image", "path"):
        if set(fresh[key]) & set(used[key]):
            raise ValueError(f"{label} overlaps development or the inspected holdout by {key}")


def load_annotated(path):
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    fields = ["image", "patient", "path", *LESIONS]
    if not set(fields) <= set(rows) or rows.empty or (rows[fields] == "").any().any():
        raise ValueError("External annotation CSV needs image,patient,path,ma,haemorrhage. Use - for reviewed empty masks.")
    optional = [k for k in ("hard_exudate", "soft_exudate") if k in rows]
    rows = rows[fields + optional].copy()
    for key in ("path", *LESIONS, *optional):
        rows[key] = rows[key].map(lambda p: str((path.resolve().parent / p).resolve()) if p != "-" else p)
    if rows.image.duplicated().any() or rows.path.duplicated().any() or "-" in set(rows.path):
        raise ValueError("Expected unique external images and valid image paths")
    return rows


def clean_counts(examples, predict, cuts, canvas, kind="red", *, source_predict=None):
    from .specialists import CHANNELS, _match_components, canonical
    records = []
    for _, row in examples.iterrows():
        photo, masks = canonical(row, kind, canvas)
        maps = predict(photo) if source_predict is None else source_predict(photo, row.path)
        for i, lesion in enumerate(CHANNELS[kind]):
            gt, n = ndimage.label(masks[i])
            for cut in cuts[lesion]:
                hits, fp, _ = _match_components(maps[i], cut, gt, n)
                records.append(dict(lesion=lesion, patient=row.patient, image=row.image,
                                    cut=cut, annotated=n, hits=hits, fp=fp))
    return pd.DataFrame(records)


def clean_deltas(clean, bootstrap, seed):
    """Patient-paired MA sensitivity difference at the locked thresholds."""
    cells = clean.loc[clean.lesion == "ma"].groupby(["patient", "model"])[["hits", "annotated"]].sum()
    hits = cells["hits"].unstack()
    annotated = cells["annotated"].unstack()
    if not annotated["original"].equals(annotated["ma_replacement"]):
        raise ValueError("Clean comparison did not use identical annotations")
    n = annotated.original.to_numpy()
    delta = (hits.ma_replacement - hits.original).to_numpy()
    rng = np.random.default_rng(seed)
    ids = rng.integers(len(n), size=(bootstrap, len(n)))
    denominator = n[ids].sum(axis=1)
    valid = denominator > 0
    distribution = delta[ids[valid]].sum(axis=1) / denominator[valid]
    bounds = np.quantile(distribution, [.025, .975]) if valid.any() else [np.nan, np.nan]
    return pd.DataFrame([dict(lesion="ma", patients=len(n), annotated=n.sum(),
                              sensitivity_delta=delta.sum()/n.sum() if n.sum() else np.nan,
                              ci_low=bounds[0], ci_high=bounds[1], valid_bootstraps=int(valid.sum()))])


def paired(examples, predict, thresholds, canvas, seed, cap, *, source_predict=None):
    from .images import degrade, seed_for
    from .lesion_visibility import matched_components
    from .local_blur import apply_disk, control_center
    from .specialists import canonical

    result = []
    radius = round(canvas / 32)
    grid = np.searchsorted(np.cumsum([len(x) for x in np.array_split(np.arange(canvas), 8)]),
                           np.arange(canvas), side="right")
    for _, row in examples.iterrows():
        photo, masks = canonical(row, "red", canvas)
        source = np.asarray(photo)
        field = source.max(axis=2) > 12
        border = ndimage.distance_transform_edt(np.pad(field, 1))[1:-1, 1:-1]
        away = ndimage.distance_transform_edt(~masks.any(axis=0))
        clean = predict(photo) if source_predict is None else source_predict(photo, row.path)
        rng = np.random.default_rng(seed_for(seed, row.image))
        degraded = {level: np.asarray(degrade(photo, "defocus", level, rng)) for level in (2, 5)}
        for i, lesion in enumerate(LESIONS):
            cut = thresholds[lesion]
            ids = matched_components(clean[i], masks[i], cut)
            labels, _ = ndimage.label(masks[i])
            tested = 0
            for idx in rng.permutation(sorted(ids)):
                if tested >= cap:
                    break
                points = np.argwhere(labels == idx)
                center = tuple(map(int, points[np.argmin(((points - points.mean(axis=0))**2).sum(axis=1))]))
                if border[center] <= radius:
                    continue
                control = control_center(border, away, center, radius)
                if control is None:
                    continue
                tested += 1
                y, x = (grid[v] for v in center)
                for level, blurred in degraded.items():
                    retained = {}
                    for arm, pos in (("target", center), ("control", control)):
                        view = apply_disk(source, blurred, pos, radius)
                        maps = (predict(view) if source_predict is None
                                else source_predict(view, row.path, perturbation=(pos, radius, level)))
                        retained[arm] = idx in matched_components(maps[i], masks[i], cut)
                        features = tiles(view, maps)
                        local = features.loc[(features.lesion == lesion) & (features.tile_y == y)
                                             & (features.tile_x == x)].iloc[0].to_dict()
                        result.append(dict(**local, image=row.image, patient=row.patient,
                                           component=int(idx), level=level, arm=arm, retained=retained[arm]))
        print(f"Paired blur: {row.image}", flush=True)
    return pd.DataFrame(result)


def train_probes(dev):
    probes = {}
    if dev.empty:
        return probes
    for lesion, frame in dev.groupby("lesion"):
        if frame.patient.nunique() < 2 or frame.retained.nunique() != 2:
            continue
        for name, cols in (("local_image", IMAGE_COLS), ("heatmap", HEAT_COLS),
                           ("learned_detectability", IMAGE_COLS + HEAT_COLS)):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.1))
            model.fit(frame[cols], frame.retained, logisticregression__sample_weight=
                      1 / frame.groupby("patient").patient.transform("size"))
            probes[lesion, name] = (model, cols)
    return probes


def predict_probes(pairs, probes):
    predictions = []
    if not pairs.empty:
        for (lesion, name), (model, cols) in probes.items():
            subset = pairs.loc[pairs.lesion == lesion, ["image", "patient", "retained"]].copy()
            if subset.empty:
                continue
            subset["probability"] = model.predict_proba(pairs.loc[subset.index, cols])[:, 1]
            predictions.append(subset.assign(lesion=lesion, method=name))
    if not predictions:
        return pd.DataFrame(columns=["image", "patient", "retained", "probability", "lesion", "method"])
    return pd.concat(predictions, ignore_index=True)


def crossfit_probes(pairs):
    """Score each specialist-selection patient using a probe fit on the other patients."""
    predictions = []
    if not pairs.empty:
        for patient, held in pairs.groupby("patient", sort=False):
            probes = train_probes(pairs.loc[pairs.patient != patient])
            predictions.append(predict_probes(held, probes))
    nonempty = [table for table in predictions if not table.empty]
    return pd.concat(nonempty, ignore_index=True) if nonempty else predict_probes(pairs, {})


def paired_probe_report(predictions):
    records = []
    for (lesion, name), subset in predictions.groupby(["lesion", "method"]):
        probability = subset.probability
        records.append(dict(lesion=lesion, method=name, photos=subset.image.nunique(),
                            patients=subset.patient.nunique(), views=len(subset),
                            brier=float(np.mean((probability-subset.retained)**2)),
                            auroc=roc_auc_score(subset.retained, probability)
                            if subset.retained.nunique() == 2 else np.nan))
    return pd.DataFrame(records, columns=["lesion", "method", "photos", "patients", "views", "brier", "auroc"])


def regional_features(photos, predict, probes, *, source_predict=None):
    records = []
    for i in range(len(photos)):
        photo, row = photos.view(i)
        maps = (predict(photo) if source_predict is None
                else source_predict(photo, photos.frame.iloc[photos.items[i][0]].path))
        features = tiles(photo, maps)
        values = {"image": row["image"]}
        supported = features.field_fraction >= .5
        status = "standard"
        if not supported.any():
            supported = features.field_fraction > 0
            status = "partial" if supported.any() else "empty"
        values["regional_tile_status"] = status
        for name in LESIONS:
            t = features.loc[(features.lesion == name) & supported]
            for col in IMAGE_COLS + HEAT_COLS:
                values[f"local_{name}_{col}_mean"] = t[col].mean() if not t.empty else 0.
                values[f"local_{name}_{col}_p10"] = t[col].quantile(.1) if not t.empty else 0.
            if (name, "learned_detectability") in probes:
                model, cols = probes[name, "learned_detectability"]
                probability = model.predict_proba(t[cols])[:, 1] if not t.empty else np.zeros(1)
                values[f"visibility_{name}_mean"] = probability.mean()
                values[f"visibility_{name}_p10"] = np.quantile(probability, .1)
        records.append(values)
    return pd.DataFrame(records)


def run(args):
    import joblib
    from torch import load
    from .biomarker_fusion import GlobalViews, local_table, split_policy
    from .data import Photos, read_manifest
    from .features import D, Q, U, collect
    from .lesion_visibility import compare
    from .local_blur import summarize
    from .ma_ablation import build_model
    from .policy import errors, fit_one
    from .specialists import Specialist, annotation_rows, heatmaps
    from .training import device_for, digest

    root, out = args.study.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    opts = argparse.Namespace(**json.loads((root/"config.json").read_text())["options"])
    opts.device = args.device
    opts.precision = "fp32"
    frozen = json.loads((root/"selection.json").read_text())
    for name, expected in frozen["files"].items():
        if digest(root/name) != expected:
            raise ValueError(f"Frozen study artifact changed: {name}")
    opts.graders = [(root/frozen["arm"]).parent/"grader.pt"]
    opts.damage, opts.quality = root/"damage.pt", root/"quality.pt"
    development = read_manifest(root/"development.csv")
    annotations = annotation_rows(args.annotations, "red", development)
    dev = annotations.loc[annotations.split == "select"]
    if args.exploratory_existing:
        external_masks = dev
        external = development.loc[(development.split == "test") &
                                   development.quality.isin([1, 2]) & (development.grade >= 0)]
        scope = "Exploratory: reused specialist-selection images and previously inspected natural test photos"
    else:
        used = pd.concat([development, annotations], ignore_index=True)
        external_masks = load_annotated(args.fresh_lesions)
        check_independence(external_masks, used, "External lesion cohort")
        external = None
        if not args.lesions_only:
            external = read_manifest(args.fresh_natural)
            check_independence(external, used, "External natural cohort")
            if (set(external.split) != {"external"} or not external.quality.isin([1, 2]).all()
                    or (external.grade < 0).any()):
                raise ValueError("Fresh natural CSV must contain labelled originals, quality 1/2, split external")
        seen = {digest(p) for p in set(used.path)}
        evaluation_paths = set(external_masks.path)
        if external is not None:
            evaluation_paths.update(external.path)
        if any(digest(p) in seen for p in evaluation_paths):
            raise ValueError("External image bytes duplicate previously used images")
        scope = "External evaluation, disjoint by manifest identifiers, paths and exact image bytes"
    if external is not None and set(external.grade >= 2) != {False, True}:
        raise ValueError("Natural evaluation needs both referable and nonreferable photos")

    winners = json.loads((root/"winners.json").read_text())
    winner = winners["red"]
    companion_paths = {}
    if args.all_specialists:
        for kind in ("bright", "vessel"):
            spec = winners[kind]
            path = root / Path(spec["checkpoint"]).name
            if digest(path) != spec["sha256"]:
                raise ValueError(f"Frozen specialist changed: {kind}")
            companion_paths[kind] = path
    red = root/Path(winner["checkpoint"]).name
    if digest(red) != winner["sha256"]:
        raise ValueError("Frozen red specialist changed")
    device = device_for(opts.device)
    original = load(red, map_location="cpu", weights_only=True)
    replacement = load(args.ma_checkpoint, map_location="cpu", weights_only=True)
    from .ma_native import ARCH
    native = replacement.get("ma_arch") == ARCH
    if original["kind"] != "red" or not (native or replacement.get("ma_ablation_arm") in {"ma_only", "unet"}):
        raise ValueError("Expected original red and dedicated MA checkpoints")
    metadata = json.loads((args.ma_checkpoint.parent/"run.json").read_text())
    if (metadata["config"]["annotations_sha256"] != digest(args.annotations)
            or metadata["config"]["development_sha256"] != digest(root/"development.csv")
            or metadata["training"]["sha256"] != digest(args.ma_checkpoint)):
        raise ValueError("Dedicated MA checkpoint provenance differs from this study")
    canvas = original["canvas"] if native else replacement["canvas"]
    baseline = Specialist("red", original["arch"]).to(device)
    if native:
        from .ma_native import MAUNet, infer_replacement
        candidate = MAUNet().to(device)
    else:
        candidate = build_model(replacement["ma_ablation_arm"]).to(device)
    baseline.load_state_dict(original["state"])
    candidate.load_state_dict(replacement["state"])
    baseline.eval()
    candidate.eval()

    def maps(model, ck, photo):
        native = photo if photo.width == ck["canvas"] else photo.resize((ck["canvas"],)*2, Image.Resampling.LANCZOS)
        p = heatmaps(model, native, ck["patch"], opts.patch_batch, device)
        if native.size != photo.size:
            p = np.stack([np.asarray(Image.fromarray(v).resize(photo.size, Image.Resampling.BILINEAR)) for v in p])
        return p

    def old(photo):
        return maps(baseline, original, photo)

    def new(photo, path=None, perturbation=None):
        probabilities = old(photo)
        probabilities[0] = (infer_replacement(candidate, replacement, photo, device, opts.patch_batch,
                                               path, perturbation)
                            if native else maps(candidate, replacement, photo)[0])
        return probabilities

    source_kwargs = {"source_predict": new} if native else {}
    grid = dict.fromkeys(LESIONS, [*np.linspace(.05, .95, 19), 1.01])
    if native:
        from .ma_metrics import CUTS
        grid["ma"] = [float(v) for v in CUTS if np.isfinite(v)] + [1.01]
    predictors = {"original": old, "ma_replacement": new}
    thresholds = {}
    for name, predict in predictors.items():
        counts = clean_counts(dev, predict, grid, canvas,
                              **(source_kwargs if name == "ma_replacement" else {}))
        thresholds[name] = {k: lesion_threshold(g.groupby("cut", as_index=False)[["hits", "fp"]].sum(), len(dev))
                            for k, g in counts.groupby("lesion")}
    # In the exploratory mode use a prespecified cutoff for all paired views.
    # No fitted tile probe or selection-derived detection threshold sees its scored patient.
    pair_thresholds = (dict.fromkeys(LESIONS, .5) if args.exploratory_existing
                       else thresholds["ma_replacement"])
    if native:
        pair_thresholds = dict(pair_thresholds, ma=thresholds["ma_replacement"]["ma"])
    dev_pairs = paired(dev, new, pair_thresholds, canvas, opts.seed, args.pair_cap, **source_kwargs)
    probes = train_probes(dev_pairs)
    if native and not args.lesions_only and ("ma", "learned_detectability") not in probes:
        raise ValueError("Native MA produced too few retained and lost development pairs for an MA visibility probe")
    if ("haemorrhage", "learned_detectability") not in probes:
        raise ValueError("Development pairs need retained and lost haemorrhages from at least two patients")

    def extract(frame):
        photos = Photos(frame, canvas, opts.view_seed, "natural")
        global_scores, _ = collect(GlobalViews(photos, opts.size), opts)
        table = global_scores.merge(regional_features(photos, new, probes, **source_kwargs), on="image",
                                   validate="one_to_one", sort=False)
        if companion_paths:
            companion_views = Photos(frame, opts.canvas, opts.view_seed, "natural")
            companion = local_table(companion_views, list(companion_paths.values()), opts)
            table = table.merge(companion, on=["image", "variant"], validate="one_to_one", sort=False)
        return table

    checkers, arms, cutoffs = {}, {}, {}
    if not args.lesions_only:
        fitted = extract(development.loc[(development.split == "fit") & (development.grade >= 0)])
        calibration, _ = split_policy(extract(development.loc[(development.split == "policy") &
                                                               (development.grade >= 0)]), opts.split_seed)
        if fitted.empty or calibration.empty or set(fitted.patient) & set(calibration.patient):
            raise ValueError("Need distinct labelled fitting and calibration patients")
        # The raw local control has the same tile inputs before the learned transformation.
        local = [c for c in fitted if c.startswith(("local_", "bio_bright_", "bio_vessel_"))]
        visibility = [c for c in fitted if c.startswith("visibility_")]
        base = U + Q + D
        arms = {"confidence": U, "confidence_quality": U+Q, "global_damage": base,
                "local_evidence": base+local, "regional_visibility": base+local+visibility}
        checkers = {name: fit_one(fitted, cols, errors(fitted, "grade"), False, opts.seed)
                    for name, cols in arms.items()}
        cutoffs = {name: float(np.quantile(checkers[name].predict_proba(calibration[cols])[:, 1],
                                          .9, method="inverted_cdf")) for name, cols in arms.items()}
    out.mkdir(parents=True, exist_ok=False)
    joblib.dump(dict(probes=probes, checkers=checkers, arms=arms, thresholds=cutoffs),
                out/"frozen_models.joblib")
    (out/"protocol.json").write_text(json.dumps(dict(
        primary="matched 90% coverage: regional_visibility minus local_evidence selective_risk",
        companion="missed referable rate; fixed calibration cutoffs also reported",
        canvas=canvas, ma_arch=replacement.get("ma_arch"), seed=opts.seed, pair_cap=args.pair_cap, bootstrap=args.bootstrap,
        specialist_thresholds=thresholds, paired_thresholds=pair_thresholds, scope=scope,
        deferral_evaluated=not args.lesions_only,
        regional_tile_rule="Prefer at least half field support; use nonempty tiles if none qualify; empty fields emit zero evidence without a probe prediction.",
        natural_provenance=(json.loads(args.fresh_natural.with_suffix(".provenance.json").read_text())
             if args.fresh_natural and args.fresh_natural.with_suffix(".provenance.json").is_file() else None),
        probe_evaluation=("leave-one-patient-out on specialist selection" if args.exploratory_existing
                          else "external"),
        cohorts={k: digest(getattr(args, k)) for k in
                 ("annotations", "fresh_lesions", "fresh_natural", "ma_checkpoint")
                 if getattr(args, k) is not None},
        artifacts={str(p): digest(p) for p in (red, *opts.graders, opts.damage, opts.quality, *companion_paths.values())},
        model_bundle_sha256=digest(out/"frozen_models.joblib")), indent=2))

    clean = pd.concat([clean_counts(external_masks, pred, {k: [v] for k, v in thresholds[name].items()},
                                   canvas, **(source_kwargs if name == "ma_replacement" else {}))
                       .assign(model=name) for name, pred in predictors.items()])
    clean.to_csv(out/"clean_by_image.csv", index=False)
    clean_totals = clean.groupby(["model", "lesion"], as_index=False).agg(
        annotated=("annotated", "sum"), detected=("hits", "sum"),
        false_positives=("fp", "sum"), images=("image", "nunique"), patients=("patient", "nunique"))
    clean_totals["sensitivity"] = clean_totals.detected / clean_totals.annotated
    clean_totals["fp_per_image"] = clean_totals.false_positives / clean_totals.images
    clean_totals.to_csv(out/"clean_summary.csv", index=False)
    clean_deltas(clean, args.bootstrap, opts.seed).to_csv(out/"clean_paired_delta.csv", index=False)
    if "bright" in companion_paths and {"hard_exudate", "soft_exudate"} <= set(external_masks):
        ck = load(companion_paths["bright"], map_location="cpu", weights_only=True)
        bright = Specialist("bright", ck["arch"]).to(device).eval()
        bright.load_state_dict(ck["state"])
        def bright_maps(photo):
            return maps(bright, ck, photo)
        names = ("hard_exudate", "soft_exudate")
        annotated_bright = annotation_rows(args.annotations, "bright", development)
        bright_dev = annotated_bright.loc[annotated_bright.split == "select"]
        counts = clean_counts(bright_dev, bright_maps, dict.fromkeys(names, grid["ma"]),
                              ck["canvas"], "bright")
        cuts = {k: [lesion_threshold(g.groupby("cut", as_index=False)[["hits", "fp"]].sum(),
                                    len(bright_dev))] for k,g in counts.groupby("lesion")}
        bright_test = clean_counts(external_masks, bright_maps, cuts, ck["canvas"], "bright")
        bright_test.to_csv(out/"bright_clean_by_image.csv", index=False)
        totals = bright_test.groupby(["lesion", "cut"], as_index=False).agg(
            annotated=("annotated", "sum"), detected=("hits", "sum"), fp=("fp", "sum"),
            eyes=("image", "nunique"))
        totals["sensitivity"] = totals.detected / totals.annotated
        totals["fp_per_image"] = totals.fp / totals.eyes
        totals.to_csv(out/"bright_clean_summary.csv", index=False)
        del bright

    test_pairs = (dev_pairs if args.exploratory_existing else
                  paired(external_masks, new, pair_thresholds, canvas, opts.seed, args.pair_cap, **source_kwargs))
    if not test_pairs.empty:
        wide = test_pairs.pivot(index=["image", "patient", "lesion", "component", "level"],
                                columns="arm", values="retained").reset_index()
        wide = wide.rename(columns={"target": "target_detected", "control": "control_detected"})
        summarize(wide.assign(clean_detected=True), args.bootstrap, opts.seed).to_csv(out/"blur_retention.csv", index=False)
        test_pairs.to_csv(out/"paired_views.csv", index=False)
    else:
        (out/"blur_status.txt").write_text("No eligible clean-detected lesion/control pairs.\n")
    predictions = (crossfit_probes(test_pairs) if args.exploratory_existing
                   else predict_probes(test_pairs, probes))
    paired_probe_report(predictions).to_csv(out/"probe_comparison.csv", index=False)

    if args.lesions_only:
        print(clean_totals.to_string(index=False))
        print(f"Lesion benchmark complete. Results: {out}")
        return

    test = extract(external).sort_values("image").reset_index(drop=True)
    support = test[["image", "regional_tile_status"]]
    support.to_csv(out/"regional_tile_support.csv", index=False)
    fallback_count = int((support.regional_tile_status != "standard").sum())
    print(f"Regional tile coverage fallback: {fallback_count}/{len(support)} images", flush=True)
    risks = {name: checkers[name].predict_proba(test[cols])[:, 1] for name, cols in arms.items()}
    results = pd.DataFrame(compare(test, risks, cutoffs, .9, args.bootstrap, opts.seed))
    filename = "exploratory_deferral.csv" if args.exploratory_existing else "external_deferral.csv"
    results.to_csv(out/filename, index=False)
    print(clean_totals.to_string(index=False))
    print(results.loc[(results["mode"] == "matched") & (results.baseline == "")].to_string(index=False))
    print(f"Results: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "annotations", "ma-checkpoint", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--fresh-lesions", type=Path)
    parser.add_argument("--fresh-natural", type=Path)
    parser.add_argument("--lesions-only", action="store_true")
    parser.add_argument("--exploratory-existing", action="store_true",
                        help="Reuse specialist selection and the previously inspected natural test split")
    parser.add_argument("--all-specialists", action="store_true",
                        help="Include frozen bright and vessel evidence in both local deferral arms")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--pair-cap", type=int, default=12)
    args = parser.parse_args()
    if args.exploratory_existing:
        if args.fresh_lesions or args.fresh_natural or args.lesions_only:
            parser.error("Choose either exploratory reuse or both fresh cohort manifests")
    elif args.lesions_only:
        if args.fresh_lesions is None or args.fresh_natural is not None:
            parser.error("--lesions-only requires --fresh-lesions and no --fresh-natural")
    elif args.fresh_lesions is None or args.fresh_natural is None:
        parser.error("Supply both fresh cohort manifests or explicitly select --exploratory-existing")
    if min(args.bootstrap, args.pair_cap) <= 0:
        parser.error("Bootstrap count and pair cap must be positive")
    run(args)


if __name__ == "__main__":
    main()
