"""Post hoc IDRiD analysis. No detector checkpoint or GPU required."""
import argparse
import json
import os
import platform
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
from PIL import Image
import scipy
from scipy import ndimage as ndi
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .blur_audit import KEY, VIEW, check, pivot, read, sha, summarize, verify_original
from .blur_validation import find_manifest
from .images import degrade, field_box
from .local_blur import apply_disk, control_center

DRAWS, SEED = 10000, 11
HASHES = {
    "paired_views.csv": "65e92323e0ec6b236e4e32f01f789a0a88e027fc352ca557e7f0a053c0a443c8",
    "clean_by_image.csv": "bac0d56392c08d992c1a9b8d0dd6d08a93966260d9fada5e1c512c0c50403177",
    "protocol.json": "07a93d59c834ec3bfac80ffc1791aa286a7b7985c9bafcf482e9146ac7b0dd8a",
}
LOCAL = ["sharpness", "contrast", "field_fraction"]
HEAT = ["peak", "mean", "high_fraction"]
GLOBAL = ["global_sharpness", "global_contrast", "global_field_fraction"]
MODELS = {
    "train_prevalence": [],
    "global": GLOBAL,
    "local": LOCAL,
    "heatmap": HEAT,
    "local_heatmap": LOCAL + HEAT,
    "global_local": GLOBAL + LOCAL,
    "known_severity": ["level"],
    "known_protocol": ["level", "target", "target_severe"],
    "protocol_area": ["level", "target", "target_severe", "log_area", "area_target", "area_severe"],
    "protocol_coverage": ["level", "target", "target_severe", "exposure", "exposure_severe"],
}


def spatial(points, radius):
    center = points[np.argmin(((points - points.mean(axis=0))**2).sum(axis=1))]
    d = np.linalg.norm(points-center, axis=1)
    alpha = np.clip((radius-d)/(.25*radius), 0, 1)
    return tuple(map(int, center)), float((d < radius).mean()), float(alpha.mean())


def canonical(row, directory, width, digests):
    def open_file(key, mode):
        f = directory / row[key]
        digests[row.image + "/" + key] = sha(f)
        with Image.open(f) as im:
            return im.convert(mode)

    image = open_file("path", "RGB")
    box = field_box(image, row.path)

    def resize(im, interp):
        check(im.size == image.size, f"Registration mismatch {row.image}")
        crop = im.crop(box)
        side = max(crop.size)
        canvas = Image.new(im.mode, (side, side))
        canvas.paste(crop, ((side-crop.width)//2, (side-crop.height)//2))
        return canvas.resize((width, width), interp)

    masks = []
    for key in ("ma", "haemorrhage"):
        if row[key] == "-":
            masks.append(np.zeros((width, width), bool))
        else:
            masks.append(np.asarray(resize(open_file(key, "L"), Image.Resampling.NEAREST)) > 0)
    return resize(image, Image.Resampling.LANCZOS), np.stack(masks)


def quality(view, tile):
    valid = np.asarray(view).max(axis=2) > 12
    eroded = ndi.binary_erosion(valid)
    if eroded.any():
        valid = eroded
    gray = np.asarray(view.convert("L"), dtype=float)/255
    lap = ndi.laplace(gray)
    out = {}
    for prefix, region in [("", tile), ("global_", np.s_[:, :])]:
        ok = valid[region]
        check(ok.any(), "Empty field in sampled region")
        out[prefix+"field_fraction"] = float(ok.mean())
        out[prefix+"sharpness"] = float(lap[region][ok].var())
        out[prefix+"contrast"] = float(gray[region][ok].std())
    return out


def reconstruct(manifest, width, clean, pairs, archive):
    images = read(manifest)
    check(len(images) == images.image.nunique() == images.patient.nunique() == 27, "Wrong cohort")
    check(set(images.image.str.upper()) == {f"IDRID_{i}" for i in range(55, 82)}, "Unexpected IDs")
    r = round(width/32)
    check(width % 8 == 0, "Require exact 8x8 grid")
    block = width//8
    geom, records, digests = [], [], {}
    indexed = archive.set_index(VIEW)
    for i, (_, row) in enumerate(images.iterrows(), 1):
        print(f"Geometry and quality {i}/27 {row.image}", flush=True)
        photo, masks = canonical(row, manifest.parent, width, digests)
        labels, n = ndi.label(masks[1])
        expected = clean[(clean.image == row.image) & (clean.patient == row.patient)]
        check(len(expected) == 1 and n == expected.annotated.item(), f"Annotation drift {row.image}")
        keys = [k for k in pairs.index if k[:2] == (row.patient, row.image)]
        check(len(keys) <= expected.hits.item(), "More eligible lesions than clean hits")
        if not keys:
            continue
        source = np.asarray(photo)
        border = ndi.distance_transform_edt(np.pad(source.max(axis=2) > 12, 1))[1:-1,1:-1]
        away = ndi.distance_transform_edt(~masks.any(axis=0))
        blurred = {s: np.asarray(degrade(photo, "defocus", s, None)) for s in (2, 5)}
        for key in keys:
            pts = np.argwhere(labels == key[2])
            check(len(pts) > 0, "Unknown reference component")
            center, covered, weighted = spatial(pts, r)
            ctrl = control_center(border, away, center, r)
            check(ctrl is not None and border[center] > r, f"Failed geometry {key}")
            ty, tx = (v//block for v in center)
            tile = np.s_[ty*block:(ty+1)*block, tx*block:(tx+1)*block]
            geom.append([*key, len(pts), covered, weighted, *center, *ctrl])
            for level, blur in blurred.items():
                for arm, pos in [("target", center), ("control", ctrl)]:
                    idx = (*key, level, arm)
                    saved = indexed.loc[idx]
                    check((ty, tx) == (saved.tile_y, saved.tile_x), f"Tile mismatch {idx}")
                    view = apply_disk(source, blur, pos, r)
                    q = quality(view, tile)
                    check(all(np.isclose(q[c], float(saved[c]), rtol=1e-5, atol=1e-9) for c in LOCAL),
                          f"Reconstructed image statistics disagree for {idx}. Stop and check source files.")
                    records.append([*idx, *[q[c] for c in GLOBAL]])
    geometry = pd.DataFrame(geom, columns=KEY+["area","fraction","alpha","y","x","cy","cx"])
    geometry = geometry.set_index(KEY).loc[pairs.index]
    geometry["bin"] = np.searchsorted([905,2183], geometry.area, side="left")
    check(np.bincount(geometry.bin).tolist() == [38]*3, "Size bins changed")
    return geometry, pd.DataFrame(records, columns=VIEW+GLOBAL), digests


def weights(groups, draws=DRAWS):
    # Each column is a lesion or view. Every observation in an eye gets the same multiplicity.
    ids, code = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(SEED)
    samp = rng.integers(len(ids), size=(draws, len(ids)))
    counts = np.array([np.bincount(s, minlength=len(ids)) for s in samp])
    return np.vstack([np.ones(len(groups)), counts[:, code]])


def interval(values, family=1):
    vals = values[1:][np.isfinite(values[1:])]
    result = dict(estimate=values[0], draws=len(vals))
    if len(vals) >= .95*(len(values)-1):
        for name, k in [("ci", 1), ("family_ci", family)]:
            if name == "family_ci" and k == 1:
                continue
            q = .025/k
            result[name+"_low"], result[name+"_high"] = np.quantile(vals, [q, 1-q])
    return result


def means(w, y, keep):
    den = w[:,keep].sum(axis=1)
    return np.divide(w[:,keep] @ y[keep], den, out=np.full(len(w), np.nan), where=den>0)


def slopes(w, x, y):
    # Weighted OLS with intercept via per-draw sufficient statistics.
    design = np.column_stack([np.ones(len(y)), x])
    k = design.shape[1]
    gram = (w @ (design[:,:,None]*design[:,None,:]).reshape(len(y),-1)).reshape(-1,k,k)
    rhs = w @ (design*y[:,None])
    ok = np.linalg.cond(gram) < 1e10
    beta = np.full_like(rhs, np.nan)
    beta[ok] = np.linalg.solve(gram[ok], rhs[ok,:,None])[:,:,0]
    return beta[:,1:]


def modifiers(p, geo):
    check(p.index.equals(geo.index), "Misaligned geometry")
    arr = p.to_numpy(float)
    w = weights(p.index.get_level_values("patient"))
    b = geo.bin.to_numpy()
    area = np.log2(geo.area.to_numpy())
    cov = geo.alpha.to_numpy()*10
    rows, coefficients = [], []
    moderate = 100*(arr[:,0]-arr[:,1])
    severe = 100*(arr[:,2]-arr[:,3])
    for level, y in [("moderate",moderate), ("severe",severe), ("severe_minus_moderate",severe-moderate)]:
        large = means(w,y,b==2)
        for name, group in [("small",b==0), ("medium",b==1), ("pooled_lower_two",b<2)]:
            vals = means(w,y,group)-large
            rows.append(dict(contrast=level, comparison=name+"_minus_large", **interval(vals,9)))
        for features, names in [([area],["area_doubling"]), ([cov],["coverage_10pp"]),
                                ([area,cov],["area_doubling","coverage_10pp"])]:
            x = np.column_stack(features)
            beta = slopes(w,x-x.mean(axis=0),y)
            for j, term in enumerate(names):
                coefficients.append(dict(contrast=level, term=term, adjusted=len(names)>1,
                                         **interval(beta[:,j],12)))
    desc = geo.groupby("bin").agg(n=("area","size"), min_area=("area","min"), max_area=("area","max"),
            mean_disk_fraction=("fraction","mean"), mean_alpha=("alpha","mean"),
            min_alpha=("alpha","min"), max_alpha=("alpha","max"), fully_blurred=("alpha",lambda x:int((x==1).sum())))
    return pd.DataFrame(rows), pd.DataFrame(coefficients), desc.reset_index()


def held_eye_predictions(frame, models=MODELS):
    y = frame.lost.to_numpy()
    group = frame.patient.to_numpy()
    preds = {}
    for label, cols in models.items():
        x = frame[cols].to_numpy(dtype=float)
        check(np.isfinite(x).all(), f"Invalid features in {label}")
        scores = np.full(len(y), np.nan)
        for eye in np.unique(group):
            train = group != eye
            check(len(np.unique(y[train])) == 2, "Single-class training fold")
            if not cols:
                scores[~train] = y[train].mean()
            else:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000))
                clf.fit(x[train], y[train])
                scores[~train] = clf.predict_proba(x[~train])[:,1]
        check(np.isfinite(scores).all(), "Incomplete predictions")
        preds[label] = scores
    return preds


def benchmark(frame):
    frame = frame.copy()
    frame["target"] = (frame.arm == "target").astype(float)
    frame["target_severe"] = frame.target * (frame.level == 5)
    frame["log_area"] = np.log2(frame.area)
    frame["area_target"] = frame.log_area * frame.target
    frame["area_severe"] = frame.log_area * frame.target_severe
    frame["exposure"] = frame.alpha * frame.target
    frame["exposure_severe"] = frame.alpha * frame.target_severe
    preds = held_eye_predictions(frame)
    metrics, differences = [], []
    w = weights(frame.patient)
    logits = frame[VIEW+["lost"]].copy()
    for name, score in preds.items():
        logits[name] = score
    targeted = frame.target.to_numpy() == 1
    for subset, mask in [("all", np.ones(len(frame),bool)), ("target_only", targeted),
                         ("target_moderate", targeted & (frame.level.to_numpy()==2)),
                         ("target_severe", targeted & (frame.level.to_numpy()==5))]:
        f = frame.loc[mask]
        y = f.lost.to_numpy()
        losses = {}
        for name, score in preds.items():
            s = score[mask]
            losses[name] = means(w, (score-frame.lost.to_numpy())**2, mask)
            metrics.append(dict(subset=subset, model=name, views=len(y), lost=int(y.sum()),
                                eyes=f.patient.nunique(), brier=losses[name][0],
                                auroc=roc_auc_score(y,s), average_precision=average_precision_score(y,s)))
        if subset in ("target_moderate", "target_severe"):
            continue  # Fixed-severity breakdowns are descriptive.
        comparisons = [("global","train_prevalence"), ("local","global"), ("heatmap","global"), ("local_heatmap","heatmap"),
                       ("global_local","global"), ("known_protocol","known_severity"),
                       ("protocol_area","known_protocol"), ("protocol_coverage","known_protocol")]
        for model, ref in comparisons:
            diff = losses[model]-losses[ref]
            differences.append(dict(subset=subset, model=model, baseline=ref, **interval(diff,16)))
    ranks = []
    for name in preds:
        wide = logits.pivot(index=KEY+["level"],columns="arm",values=[name,"lost"])
        for level in (2,5):
            g = wide.xs(level,level="level")
            diff = g["lost"]["target"]-g["lost"]["control"]
            margin = ((g[name]["target"]-g[name]["control"])*diff)[diff!=0]
            ranks.append(dict(model=name,level=level,discordant=len(margin),
                              correct=int((margin>0).sum()), ties=int((margin==0).sum()),
                              concordance=float(((margin>0)+.5*(margin==0)).mean())))
    return pd.DataFrame(metrics), pd.DataFrame(differences), pd.DataFrame(ranks), logits


def execute(root, source, out):
    out.mkdir(parents=True, exist_ok=False)
    for name, digest in HASHES.items():
        check(sha(source/name) == digest, f"{name} differs from the audited historical run")
    protocol = json.loads((source/"protocol.json").read_text())
    check(protocol["canvas"] == 1536 and protocol["pair_cap"] == 12 and
          np.isclose(protocol["paired_thresholds"]["haemorrhage"], .45), "Protocol changed")
    frame = read(source/"paired_views.csv").query("lesion == 'haemorrhage'").copy()
    pairs = pivot(frame)
    verify_original(pairs)
    check(len(frame) == 456, "Expected 456 perturbed views")
    cells, pooled, influence = summarize(pairs, SEED, DRAWS)
    check(cells.target_only.sum() == 0 and cells.nearby_only.tolist() == [25,78],
          "Unexpected discordance")
    clean = read(source/"clean_by_image.csv").query("lesion == 'haemorrhage' and model == 'ma_replacement'")
    check(len(clean) == 27 and clean[["annotated","hits","fp"]].sum().tolist() == [536,144,59],
          "Clean count mismatch")
    tables = dict(discordance=cells, placement=pooled, influence=influence)

    def save(name, data):
        data.to_csv(out/(name+".csv"), index=False)
        print("\n", name, "\n", data.round(5).to_string(index=False), flush=True)

    for name, table in tables.items():
        save(name,table)
    override = Path(os.environ["MANIFEST"]).resolve() if os.environ.get("MANIFEST") else None
    manifest = find_manifest(root/"runs", protocol["cohorts"]["fresh_lesions"], override)
    geo, q, digests = reconstruct(manifest, protocol["canvas"], clean, pairs, frame)
    geo.to_csv(out/"private_geometry.csv")
    effects, slopes_table, desc = modifiers(pairs, geo)
    for name, table in [("size_interactions",effects), ("continuous",slopes_table), ("coverage",desc)]:
        tables[name] = table
        save(name,table)
    print("Running leave-one-eye-out benchmarks",flush=True)
    truth = {(*k, level, arm): 1-int(v) for k, row in pairs.iterrows() for (level,arm),v in row.items()}
    frame["lost"] = [truth[k] for k in frame[VIEW].itertuples(index=False,name=None)]
    frame = frame.merge(q,on=VIEW,validate="one_to_one").merge(geo.reset_index(),on=KEY,validate="many_to_one")
    check(len(frame)==456 and frame.lost.sum()==111,"Incorrect prediction cohort")
    check(frame[HEAT].apply(lambda c: c.between(0,1)).all().all(),"Invalid heatmaps")
    perf, diff, ranking, predictions = benchmark(frame)
    predictions.to_csv(out/"private_predictions.csv",index=False)
    for name, table in [("benchmarks",perf), ("brier_differences",diff), ("paired_ranking",ranking)]:
        tables[name] = table
        save(name,table)
    metadata = dict(archive=HASHES, manifest=sha(manifest), seed=SEED, draws=DRAWS,
        code=os.environ.get("BLUR_REVISION","local"), module_sha256=sha(__file__),
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        sklearn=sklearn.__version__, scipy=scipy.__version__, pillow=PIL.__version__,
        models=MODELS, sha256_inputs=digests, cluster="source-eye proxy",
        scope="Exploratory archived detector outcomes on previously inspected IDRiD eyes",
        family_sizes=dict(size_interactions=9, continuous=12, brier_differences=16),
        area_alpha_correlation=float(geo.area.map(np.log2).corr(geo.alpha)) if geo.alpha.std()>0 else None,
        uncertainty="Brier intervals conditional on saved out-of-fold predictions, without refitting",
        image_checks="All archived component tile IDs, sharpness, field fraction and contrast checked")
    (out/"provenance.json").write_text(json.dumps(metadata,indent=2,allow_nan=False))
    with zipfile.ZipFile(out/"report.zip","w",zipfile.ZIP_DEFLATED) as z:
        for name in tables:
            z.write(out/(name+".csv"),name+".csv")
        z.write(out/"provenance.json","provenance.json")
        z.write(Path(__file__).resolve().parents[1]/"docs/BLUR_EVIDENCE.md","METHODS.md")
    (out/"complete.json").write_text(json.dumps(dict(complete=True,views=len(frame),
                                                  report_sha256=sha(out/"report.zip"))))
    print(f"COMPLETE | {out}/report.zip",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    execute(root, root/"runs/deferral-retry-20261129-182905", args.out.resolve())
