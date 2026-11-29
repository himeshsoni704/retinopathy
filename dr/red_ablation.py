"""Four-arm exploratory red-lesion screening experiment using a completed study."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import ndimage

ARMS = dict(A=(False, False), B=(True, False), C=(False, True), D=(True, True))


def negative_tiles(scores, masks, field, patch, limit=4):
    """Rank clean, annotated background tiles by the frozen microaneurysm response."""
    tiles = []
    side = field.shape[0]
    for y in range(0, side-patch+1, patch):
        for x in range(0, side-patch+1, patch):
            region = np.s_[y:y+patch, x:x+patch]
            if field[region].mean() >= .75 and not masks[:, region[0], region[1]].any():
                tiles.append((float(scores[region].max()), x, y))
    return [(x, y) for _, x, y in sorted(tiles, reverse=True)[:limit]]


def report(model, rows, canvas, patch, batch, device, out):
    from .specialists import CHANNELS, _match_components, canonical, heatmaps

    cuts = np.unique(np.r_[np.linspace(.01, .99, 50), .5])
    counts = np.zeros((2, len(cuts), 3), dtype=int)
    for _, row in rows.iterrows():
        image, masks = canonical(row, "red", canvas)
        scores = heatmaps(model, image, patch, batch, device)
        for channel, (score, mask) in enumerate(zip(scores, masks)):
            gt, n = ndimage.label(mask)
            for i, cut in enumerate(cuts):
                counts[channel, i] += _match_components(score, cut, gt, n)
    records = []
    for lesion, values in zip(CHANNELS["red"], counts):
        for cut, (hits, fp, n) in zip(cuts, values):
            records.append(dict(lesion=lesion, threshold=cut, annotated=n, detected=hits,
                                sensitivity=hits/n if n else np.nan, fp_per_image=fp/len(rows)))
    table = pd.DataFrame(records)
    table.to_csv(out / "froc.csv", index=False)
    selected = table.loc[table.fp_per_image <= 1].sort_values(
        ["sensitivity", "fp_per_image", "threshold"], ascending=[False, True, False])
    summary = selected.drop_duplicates("lesion")
    summary.to_csv(out / "froc_at_one_fp.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=[*ARMS, "diagnostic"], required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--high-canvas", type=int, default=1536)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--blur", action="store_true", help="Repeat the paired blur analysis after training")
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0:
        parser.error("Use positive epochs and nonnegative workers")

    from torch import load
    from .data import read_manifest
    from .local_blur import evaluate, summarize
    from .specialists import Specialist, annotation_rows, canonical, heatmaps, train_candidate
    from .training import device_for, digest

    root, out = args.run.resolve(), args.out.resolve()
    opts = json.loads((root / "config.json").read_text())["options"]
    opts.update(device=args.device, specialist_epochs=args.epochs, workers=args.workers)
    winner = json.loads((root / "winners.json").read_text())["red"]
    ck_path = root / Path(winner["checkpoint"]).name
    if digest(ck_path) != winner["sha256"]:
        raise ValueError("Frozen red checkpoint hash mismatch")
    if args.high_canvas <= opts["canvas"]:
        parser.error("--high-canvas must exceed the original canvas")
    rows = annotation_rows(args.annotations, "red", read_manifest(root / "development.csv"))
    selection = rows.loc[rows.split == "select"]
    device = device_for(args.device)

    def restore(path):
        ck = load(path, map_location="cpu", weights_only=True)
        model = Specialist("red", ck["arch"]).to(device).eval()
        model.load_state_dict(ck["state"])
        return model, ck

    out.mkdir(parents=True, exist_ok=False)
    if args.arm == "diagnostic":
        model, ck = restore(ck_path)
        report(model, selection, ck["canvas"], ck["patch"], opts["patch_batch"], device, out)
        mask_audit = []
        for canvas in (ck["canvas"], args.high_canvas):
            for _, row in selection.iterrows():
                _, masks = canonical(row, "red", canvas)
                for lesion, mask in zip(("ma", "haemorrhage"), masks):
                    labels, n = ndimage.label(mask)
                    areas = np.bincount(labels.ravel())[1:]
                    mask_audit.append(dict(image=row.image, lesion=lesion, canvas=canvas, components=n,
                                           mask_pixels=int(mask.sum()), single_pixel=int((areas == 1).sum())))
        pd.DataFrame(mask_audit).to_csv(out / "mask_audit.csv", index=False)
        return

    high, sampling = ARMS[args.arm]
    if high:
        opts["canvas"] = args.high_canvas
    if sampling:
        reference, _ = restore(ck_path)
        hard = {}
        for _, row in rows.loc[rows.split == "train"].iterrows():
            image, masks = canonical(row, "red", opts["canvas"])
            maps = heatmaps(reference, image, opts["patch"], opts["patch_batch"], device)
            hard[row.image] = negative_tiles(maps[0], masks, np.asarray(image).max(axis=2) > 12,
                                             opts["patch"])
        del reference
        (out / "hard_negatives.json").write_text(json.dumps(hard))
        opts["hard_negatives"] = hard

    checkpoint = out / "red.pt"
    os.environ["DR_STAGE_EPOCH_FILE"] = str(out / "epoch.pt")
    result = train_candidate(rows, "red", "r18", winner["tune"], SimpleNamespace(**opts), checkpoint)
    config = dict(arm=args.arm, canvas=opts["canvas"], patch=opts["patch"], seed=opts["seed"],
                  epochs=args.epochs, frozen_checkpoint_sha256=winner["sha256"],
                  annotations_sha256=digest(args.annotations), hard_negative_sampling=sampling,
                  cohort="Specialist selection split, exploratory")
    (out / "run.json").write_text(json.dumps(dict(config=config, training=result), indent=2))
    model, ck = restore(checkpoint)
    report(model, selection, ck["canvas"], ck["patch"], opts["patch_batch"], device, out)
    if args.blur:
        blur = SimpleNamespace(levels=[2, 5], all_clean_detected=True, threshold=.5, seed=opts["seed"],
                               radius=round(32 * opts["canvas"] / json.loads(
                                   (root / "config.json").read_text())["options"]["canvas"]))
        try:
            pairs, clean = evaluate(selection, model, ck, opts, blur, device)
        except ValueError as exc:
            if not str(exc).startswith("No eligible lesion/control pairs"):
                raise
            (out / "blur_status.txt").write_text(str(exc))
        else:
            pairs.to_csv(out / "blur_pairs.csv", index=False)
            clean.to_csv(out / "blur_clean.csv", index=False)
            summarize(pairs, 1000, blur.seed).to_csv(out / "blur_retention.csv", index=False)


if __name__ == "__main__":
    main()
