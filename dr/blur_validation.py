"""Reproduce the archived placement experiment before frozen inference extensions."""
import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from . import blur_audit as audit
from .blur_audit import KEY, check, read, sha
from .local_blur import control_center, apply_disk
from .images import degrade

SIGMAS = {1: 1, 2: 2, 3: 3, 4: 4, 5: 6}
BASE = "original"
LEVELS = (2, 5)


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def lock(path, payload):
    if path.exists():
        check(load(path) == payload, f"Changed inputs at {path}. Choose a new RUN_DIR.")
    else:
        write(path, payload)


def analyse(run, out, *extra):
    if (out / "audit.json").is_file():
        return
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "report"
        audit.main([str(run), "--out", str(stage), *map(str, extra)])
        stage.rename(out)


def find_manifest(root, expected, override):
    paths = [override] if override else sorted(root.rglob("idrid_test.csv"))
    for path in paths:
        if path.is_file() and sha(path) == expected:
            return path.resolve()
    # Some historical jobs used a different name. Restrict fallback to small tables.
    if not override:
        for path in root.rglob("*.csv"):
            if path.stat().st_size < 512000 and sha(path) == expected:
                return path.resolve()
    raise FileNotFoundError(f"Restore original IDRiD manifest SHA256 {expected} under {root} "
                            "or set MANIFEST to its exact path. P0 tables remain available.")


def specs(study, variants, protocol):
    winner = load(study / "winners.json")["red"]
    path = study / Path(winner["checkpoint"]).name
    check(sha(path) == winner["sha256"] and winner["sha256"] in protocol["artifacts"].values(),
          "Original detector hash mismatch")
    tau = protocol["paired_thresholds"]["haemorrhage"]
    models = {BASE: dict(path=str(path), digest=winner["sha256"], tau=tau, arch=winner["arch"])}
    missing = []
    for arm in "ABCD":
        folder = variants / arm
        if not (folder / "red.pt").exists() and variants.is_dir():
            candidates = [p.parent for p in variants.rglob("red.pt")
                          if (p.parent/"run.json").is_file() and
                          load(p.parent/"run.json").get("config", {}).get("arm") == arm]
            check(len(candidates) <= 1, f"Ambiguous {arm} checkpoint under {variants}")
            if candidates:
                folder = candidates[0]
        files = [folder / f for f in ("red.pt", "run.json", "froc_at_one_fp.csv")]
        absent = [str(f) for f in files if not f.is_file()]
        if absent:
            missing.extend(absent)
            continue
        ck, meta, operating = files
        entry = load(meta)
        cfg = entry["config"]
        check(cfg["arm"] == arm and cfg["frozen_checkpoint_sha256"] == winner["sha256"]
              and cfg["annotations_sha256"] == protocol["cohorts"]["annotations"]
              and sha(ck) == entry["training"]["sha256"], f"Unverified variant {arm}")
        t = read(operating).query("lesion == 'haemorrhage'")
        check(len(t) == 1 and 0 < t.threshold.item() < 1 and t.fp_per_image.item() <= 1,
              f"Missing or invalid development threshold for {arm}")
        models[arm] = dict(path=str(ck), digest=sha(ck), tau=float(t.threshold.item()),
                           arch="r18", config=cfg, threshold_file_sha256=sha(operating))
    return models, missing


def detector(spec, device, batch):
    import torch
    from .specialists import Specialist, heatmaps
    ck = torch.load(spec["path"], map_location="cpu", weights_only=True)
    check(ck["kind"] == "red" and ck["arch"] == spec["arch"], "Unexpected detector")
    net = Specialist("red", ck["arch"])
    net.load_state_dict(ck["state"])
    net.to(device).eval()
    size, patch = ck["canvas"], ck["patch"]
    if "config" in spec:
        check((size, patch) == (spec["config"]["canvas"], spec["config"]["patch"]),
              "Red variant dimensions disagree with metadata")

    @torch.inference_mode()
    def predict(photo):
        image = photo if photo.width == size else photo.resize((size, size), Image.Resampling.LANCZOS)
        score = heatmaps(net, image, patch, batch, device)[1]
        if photo.size != image.size:
            score = np.asarray(Image.fromarray(score).resize(photo.size, Image.Resampling.BILINEAR))
        check(np.isfinite(score).all() and score.min() >= 0 and score.max() <= 1,
              "Invalid haemorrhage probabilities")
        return score
    return predict


def assignments(pred,gt,stable):
    sel=(pred>0)&(gt>0)
    # Match the repository's two implementations, including their ordering and tie behavior.
    a,b=(gt,pred) if stable else (pred,gt)
    pairs,areas=np.unique(np.column_stack([a[sel],b[sel]]),axis=0,return_counts=True)
    order=np.argsort(-areas,kind='stable') if stable else np.argsort(-areas)
    hit=set()
    used=set()
    for i in order:
        k,j=pairs[i] if stable else pairs[i,::-1]
        if k not in hit and j not in used:
            hit.add(int(k)); used.add(int(j))
    return hit


def matches(scores, truth, tau):
    pred, m = ndimage.label(scores >= tau)
    stable = assignments(pred, truth, True)
    other = assignments(pred, truth, False)
    return stable, other, int(m)


def alternatives(border, away, center, r, first):
    """Up to five separated controls and a centre valid at all three radii."""
    radii = (round(.75*r), r, round(1.25*r))
    y, x = center
    a, b = max(0, y-4*r), max(0, x-4*r)
    win = np.s_[a:y+4*r+1, b:x+4*r+1]
    yy, xx = np.indices(border[win].shape)
    yy += a
    xx += b
    ds = (yy-y)**2 + (xx-x)**2
    clearance = np.minimum(border[win], away[win])
    ok = (ds >= (2*r)**2) & (ds <= (4*r)**2) & (clearance > r)
    points = [first]
    for _ in range(4):
        cy, cx = points[-1]
        ok &= (yy-cy)**2 + (xx-cx)**2 >= (2*r)**2
        if not ok.any():
            break
        i = np.where(ok, ds, np.inf).argmin()
        points.append((int(yy.flat[i]), int(xx.flat[i])))
    # Fixed control centre isolates radius from a change in placement.
    common = ((ds >= (2*max(radii))**2) & (ds <= (4*min(radii))**2)
              & (clearance > max(radii)))
    anchor = None
    if common.any() and border[center] > max(radii):
        i = np.where(common, ds, np.inf).argmin()
        anchor = int(yy.flat[i]), int(xx.flat[i])
    return points, radii, anchor


def cuts(tau):
    return sorted({tau, *(round(tau+d, 8) for d in (-.1, -.05, .05, .1) if 0 < tau+d < 1)})


def evaluate_eye(photo, masks, predict, name, tau, archived, stage, reference=None):
    """One model and photo. Reuse inference across thresholds and overlapping analyses."""
    source = np.asarray(photo)
    r = round(photo.width / 32)
    truth, n = ndimage.label(masks[1])
    border = ndimage.distance_transform_edt(np.pad(source.max(axis=2) > 12, 1))[1:-1, 1:-1]
    away = ndimage.distance_transform_edt(~masks.any(axis=0))
    clean = predict(photo)
    primary = stage == "replay"
    thresholds = [tau] if primary or name != BASE else cuts(tau)
    eligible, counts, rows = {}, [], []
    for t in thresholds:
        stable, old, m = matches(clean, truth, t)
        eligible[t] = stable
        counts.append(dict(tau=t, annotated=int(n), clean_hits=len(stable), clean_fp=m-len(stable),
                           legacy_hits=len(old), legacy_fp=m-len(old), changed_ids=len(stable ^ old)))
        if primary:
            check([n, len(old), m-len(old)] == reference, f"Clean replay mismatch {counts[-1]}")
            check(set(archived) <= stable, "An archived component is no longer clean-detected")
    ids = sorted(archived if primary else set.union(*eligible.values()))
    blurred = {}
    for component in ids:
        points = np.argwhere(truth == component)
        center = tuple(map(int, points[np.argmin(((points - points.mean(axis=0))**2).sum(axis=1))]))
        nearest = control_center(border, away, center, r)
        if border[center] <= r or nearest is None:
            check(component not in archived or name != BASE, "Archived component no longer pairable")
            continue
        requests = {}

        def add(kind, levels, radius, controls, ts):
            for level in levels:
                for i, pos in enumerate([center, *controls]):
                    requests.setdefault((level, radius, pos), []).append((kind, i, ts))

        if primary:
            add("replay", LEVELS, r, [nearest], [tau])
        else:
            ts = [t for t in thresholds if component in eligible[t]]
            add("operating", LEVELS, r, [nearest], ts)
            if name == BASE and component in archived:
                check(tau in ts, "Inconsistent clean eligibility across stages")
                add("sigma", SIGMAS, r, [nearest], [tau])
                controls, radii, anchor = alternatives(border, away, center, r, nearest)
                add("multiple", LEVELS, r, controls, [tau])
                if anchor is not None:
                    for radius in radii:
                        add("radius", LEVELS, radius, [anchor], [tau])

        for (level, radius, pos), jobs in requests.items():
            if level not in blurred:
                blurred[level] = np.asarray(degrade(photo, "defocus", level, None))
            score = predict(apply_disk(source, blurred[level], pos, radius))
            results = {}
            for kind, i, ts in jobs:
                arm = "control" if i else "target"
                for t in ts:
                    if t not in results:
                        results[t] = matches(score, truth, t)
                    hit, old, m = results[t]
                    kept = int(component in hit)
                    if primary or kind == "sigma" and level in LEVELS:
                        check(kept == archived[component][level, arm],
                              f"Replay failed on component {component}, level {level}, {arm}")
                    rows.append(dict(component=component, area=len(points), level=level,
                                     sigma=SIGMAS[level], radius=radius, analysis=kind,
                                     arm=arm, control_index=i, y=pos[0], x=pos[1], tau=t,
                                     retained=kept, fp=m-len(hit), legacy_fp=m-len(old),
                                     changed_ids=len(hit ^ old), legacy_retained=int(component in old)))
    return dict(clean=counts, views=rows)


def stage_run(stage, folder, specs_by_model, images, width, p, clean, device, batch):
    from .specialists import canonical
    folder.mkdir(exist_ok=True)
    frames = {"clean": [], "views": []}
    for name, spec in specs_by_model.items():
        predict = None
        for i, (_, row) in enumerate(images.iterrows(), 1):
            path = folder / f"{name}-{i:02}.json"
            if not path.exists():
                if predict is None:
                    predict = detector(spec, device, batch)
                photo, masks = canonical(row, "red", width)
                archived = {int(k): v.to_dict() for (pid, img, k), v in p.iterrows()
                            if img == row.image and pid == row.patient}
                ref = clean.loc[row.image, ["annotated", "hits", "fp"]].tolist()
                try:
                    result = evaluate_eye(photo, masks, predict, name, spec["tau"], archived, stage, ref)
                except Exception as e:
                    raise RuntimeError(f"{stage} failed for {row.image}, {name}") from e
                write(path, dict(image=row.image, patient=row.patient, model=name, **result))
                print(f"{stage} {name} {i}/{len(images)} {row.image} rows={len(result['views'])}", flush=True)
            data = load(path)
            check((row.image, row.patient, name) == (data["image"], data["patient"], data["model"]),
                  "Different image or detector in cache")
            for key, rows in frames.items():
                rows.extend(dict(patient=row.patient, image=row.image, model=name, **r) for r in data[key])
        del predict
    return pd.DataFrame(frames["clean"]), pd.DataFrame(frames["views"])


def paired_summary(g, seed=11):
    """Average controls within component before taking a lesion-weighted difference."""
    if g.empty:
        return dict(lesions=0, eyes=0, draws=0)
    check(not g.duplicated(KEY+["control_index"]).any(), "Repeated intervention")
    targets = g[g.arm == "target"].set_index(KEY).retained
    controls = g[g.arm == "control"].groupby(KEY).retained.agg(["mean", "size"])
    pairs = pd.concat([targets.rename("target"), controls], axis=1)
    check(targets.index.is_unique and not pairs.isna().any().any(), "Incomplete comparison")
    pairs["delta"] = pairs.target - pairs["mean"]
    blocks = pairs.groupby(level="patient").delta.agg(["sum", "size"]).to_numpy()
    summary = dict(lesions=len(pairs), eyes=len(blocks), control_views=int(pairs["size"].sum()),
                   target_hits=int(targets.sum()), target_pct=100*targets.mean(),
                   control_pct=100*pairs["mean"].mean(), delta_pp=100*pairs.delta.mean(), draws=0)
    if len(blocks) > 1:
        sample = np.random.default_rng(seed).integers(len(blocks), size=(10000, len(blocks)))
        totals = blocks[sample].sum(axis=1)
        lo, hi = np.quantile(100*totals[:, 0]/totals[:, 1], [.025, .975])
        summary.update(ci_low=lo, ci_high=hi, draws=len(totals))
    return summary


def summarize_sweeps(views, models, radius):
    table = []
    for (kind, level, r), part in views[views.analysis != "operating"].groupby(
            ["analysis", "level", "radius"]):
        table.append(dict(analysis=kind, level=level, sigma=SIGMAS[level], radius=r, model=BASE,
                          tau=models[BASE]["tau"], cohort="archived_eligible", **paired_summary(part)))
    check(len(table) in (7, 13), "Incomplete perturbation series")
    if len(table) == 7:
        for r in (round(.75*radius), radius, round(1.25*radius)):
            for level in LEVELS:
                table.append(dict(analysis="radius", level=level, sigma=SIGMAS[level], radius=r,
                                  model=BASE, tau=models[BASE]["tau"], cohort="archived_eligible",
                                  lesions=0, eyes=0, draws=0))
    comparisons = {"threshold": [(BASE, t) for t in cuts(models[BASE]["tau"])]}
    if len(models) > 1:
        comparisons["detector"] = [(k, v["tau"]) for k, v in models.items()]
    operating = views[views.analysis == "operating"]
    for label, keys in comparisons.items():
        parts = {(m, t): operating[(operating.model == m) & (operating.tau == t)] for m, t in keys}
        common = set.intersection(*(set(v[KEY].itertuples(index=False, name=None)) for v in parts.values()))
        for (model, t), part in parts.items():
            matched = part[pd.MultiIndex.from_frame(part[KEY]).isin(list(common))] if common else part.iloc[:0]
            for cohort, subset in [("own", part), ("shared", matched)]:
                for level in LEVELS:
                    table.append(dict(analysis=label, level=level, sigma=SIGMAS[level], radius=radius,
                                      model=model, tau=t, cohort=cohort,
                                      **paired_summary(subset[subset.level == level])))
    return pd.DataFrame(table)


def dose_figure(table, path):
    """Plot original and exploratory sigma points on the same fixed cohort."""
    sigma = table[table.analysis == "sigma"].sort_values("sigma")
    check(list(sigma.sigma) == list(SIGMAS.values()), "Incomplete sigma series")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 410" width="640" height="410">',
           '<title>Retention on paired IDRiD haemorrhages by Gaussian sigma</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="16" fill="#182635">',
           '<text x="65" y="24">Haemorrhages retained (%)</text>']
    for y in range(0, 101, 20):
        h = 315 - y*2.5
        svg.append(f'<path d="M65 {h}H588" stroke="#d2dce2"/>')
        svg.append(f'<text x="54" y="{h+5}" text-anchor="end">{y}</text>')
    for s in SIGMAS.values():
        svg.append(f'<text x="{75+(s-1)*100}" y="342" text-anchor="middle">{s}</text>')
    for index, (metric, label, color) in enumerate([
            ("target_pct", "Lesion-centred", "#ac3426"), ("control_pct", "Nearby", "#14588a")]):
        start = 335 + index*158
        svg.append(f'<text x="{start}" y="24" fill="{color}">{label}</text>')
        pts = [(75+(row.sigma-1)*100, 315-getattr(row, metric)*2.5) for row in sigma.itertuples()]
        coords = " ".join(f"{x},{y:.2f}" for x, y in pts)
        svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2.5" fill="none"/>')
        for x, y in pts:
            if index:
                svg.append(f'<rect x="{x-5}" y="{y-5}" width="10" height="10" fill="{color}"/>')
            else:
                svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
    svg.extend(['<text x="325" y="371" text-anchor="middle">Gaussian σ (canvas pixels)</text>',
                '<text x="325" y="397" text-anchor="middle" font-size="14">114 paired lesions · 23 eye IDs · σ = 2 and 6 were the original settings</text>',
                '</g></svg>'])
    path.write_text("\n".join(svg), encoding="utf-8")


def reproducibility(out):
    audit_info = load(out/"p0/audit.json")
    info = load(out/"settings.json")
    source = load(out/"inputs.json")
    rows = []
    for group, data in [("original protocol", audit_info["protocol"]),
                        ("training", audit_info.get("parent_config", {})),
                        ("original detector", audit_info["red"]),
                        ("archives", {k:v for k,v in source.items() if k != "files"}),
                        ("validation", {k:v for k,v in info.items() if k not in ("models","unavailable")})]:
        rows.extend(dict(section=group, setting=k, value=v) for k, v in data.items())
    for name, model in info["models"].items():
        for key, value in model.items():
            if key != "path":
                rows.append(dict(section=name, setting=key, value=value))
    pd.DataFrame(rows).to_csv(out/"reproducibility.csv", index=False)


def run(args):
    start = time.monotonic()
    root, run, out = args.root.resolve(), args.run.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    check((run/"paired_views.csv").is_file(), f"Restore {run}/paired_views.csv before launch")
    sources = {f.name: sha(f) for f in Path(__file__).parent.glob("*.py")}
    lock(out/"source.json", dict(code=sources, pairs=sha(run/"paired_views.csv")))
    print("P0 | archived retention, discordances and paired severity contrast")
    analyse(run, out/"core")
    if args.core_only:
        return
    for f in (run/"protocol.json", run/"clean_by_image.csv"):
        check(f.is_file(), f"Missing {f}. Core audit is available.")
    protocol = load(run/"protocol.json")
    width = int(protocol["canvas"])
    manifest = find_manifest(root/"runs", protocol["cohorts"]["fresh_lesions"], args.manifest)
    print(f"Verified original manifest {manifest}")
    from .paper_benchmark import load_annotated
    images = load_annotated(manifest)
    check(set(images.image.str.upper()) == {f"IDRID_{i}" for i in range(55, 82)}
          and images.patient.nunique() == 27, "Expected official test IDs and 27 source eyes")
    paths = sorted({path for col in ["path", "ma", "haemorrhage"] for path in images[col] if path != "-"})
    missing = [p for p in paths if not Path(p).is_file()]
    check(not missing, f"Restore {len(missing)} missing image/mask files. First entries {missing[:3]}")
    lock(out/"inputs.json", dict(manifest=sha(manifest), protocol=sha(run/"protocol.json"),
                                clean=sha(run/"clean_by_image.csv"), files={p:sha(p) for p in paths}))
    analyse(run, out/"sizes", "--manifest", manifest)
    study = args.study.resolve()
    variants = args.variants.resolve()
    for f in (study/"winners.json", study/"config.json"):
        check(f.is_file(), f"Missing {f}. Core and size reports are available.")
    models, unavailable = specs(study, variants, protocol)
    if unavailable:
        print("INCOMPLETE variant inventory. Missing files:", *unavailable, sep="\n")
    opts = load(study/"config.json")["options"]
    import torch
    import scipy
    import PIL
    check(args.device != "cuda" or torch.cuda.is_available(), "CUDA unavailable. Set DEVICE=cpu for CPU replay.")
    lock(out/"settings.json", dict(models=models, unavailable=unavailable, width=width,
         patch_batch=opts["patch_batch"], seed=protocol["seed"], bootstrap_seed=11, draws=10000,
         sigmas=list(SIGMAS.values()), device=args.device, torch=str(torch.__version__),
         gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
         numpy=np.__version__, scipy=scipy.__version__, pillow=PIL.__version__, pandas=pd.__version__,
         config=sha(study/"config.json"), winners=sha(study/"winners.json")))
    analyse(run, out/"detector", "--study", study)
    p = audit.pivot(read(run/"paired_views.csv"))
    clean = read(run/"clean_by_image.csv").query(
        "model == 'ma_replacement' and lesion == 'haemorrhage'").set_index("image")
    print("P0 replay | checking original clean counts and 456 archived outcomes")
    counts, views = stage_run("replay", out/"replay", {BASE:models[BASE]}, images, width, p,
                              clean, args.device, opts["patch_batch"])
    check(audit.pivot(views).equals(p), "Replayed outcomes differ from archived pairs")
    counts.to_csv(out/"clean_replay.csv", index=False)
    views.to_csv(out/"view_replay.csv", index=False)
    analyse(run, out/"p0", "--study", study, "--manifest", manifest, "--fp", out/"view_replay.csv")
    reproducibility(out)
    print("Replay passed. Per-arm false positives", (out/"p0/fp_by_arm.csv").read_text(), sep="\n")
    if args.replay_only:
        return
    print("P1 | inference-only sweeps with fixed detectors", list(models))
    counts, views = stage_run("sweep", out/"sweep", models, images, width, p,
                              clean, args.device, opts["patch_batch"])
    counts.to_csv(out/"clean_by_image.csv", index=False)
    views.to_csv(out/"sweep_views.csv", index=False)
    summary = summarize_sweeps(views, models, round(width/32))
    for t in ["sigma", "multiple"]:
        sub = summary[summary.analysis == t]
        check((sub.lesions == 114).all() and (sub.eyes == 23).all(), f"{t} cohort changed")
    summary.to_csv(out/"sensitivity.csv", index=False)
    dose_figure(summary, out/"dose_response.svg")
    totals = counts.groupby(["model", "tau"], as_index=False).agg(
        images=("image", "size"), hits=("clean_hits", "sum"), annotated=("annotated", "sum"),
        false_positives=("clean_fp", "sum"), fp_per_image=("clean_fp", "mean"),
        changed_ids=("changed_ids", "sum"))
    totals["sensitivity"] = totals.hits / totals.annotated
    totals.to_csv(out/"clean_summary.csv", index=False)
    print(summary.to_string(index=False))
    status = "partial_missing_variants" if unavailable else "complete"
    write(out/"status.json", dict(status=status, available_models=list(models), missing=unavailable,
         seconds_this_invocation=time.monotonic()-start, replay_verified=True,
         scope="Historical IDRiD test reanalysis. Sensitivity analyses are exploratory."))
    print(f"{status} | reports in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    for key in ("run", "out", "study", "variants"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--replay-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
