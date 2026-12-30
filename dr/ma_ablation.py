"""Compare joint, MA-only, and multiscale U-Net lesion segmentation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ARMS = ("joint", "ma_only", "unet")


def build_model(arm, pretrained=False, policy="late", last=2):
    from torch import nn, cat
    from torch.nn import functional as F

    from .specialists import Specialist

    class ResNetUNet(Specialist):
        def __init__(self):
            super().__init__("red", "r18", pretrained, policy, last, outputs=1)
            del self.context
            del self.decoder
            self.bridge = nn.Conv2d(512, 128, 1)
            widths = ((128+256, 128), (128+128, 96), (96+64, 64), (64+64, 32))
            self.blocks = nn.ModuleList(
                nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.ReLU(),
                              nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.ReLU())
                for a, b in widths
            )
            self.head = nn.Conv2d(32, 1, 1)

        def forward(self, x):
            h, features = x, []
            for stage in self.encoder:
                h = stage(h)
                features.append(h)
            h = self.bridge(features[-1])
            for skip, block in zip(reversed(features[:-1]), self.blocks):
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                h = block(cat((h, skip), dim=1))
            return F.interpolate(self.head(h), size=x.shape[-2:], mode="bilinear", align_corners=False)

    if arm == "unet":
        return ResNetUNet()
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    return Specialist("red", "r18", pretrained, policy, last, outputs=2 if arm == "joint" else 1)


def report(model, rows, opts, device, out):
    from .specialists import _match_components, canonical, heatmaps

    # Use the same grid as checkpoint selection and include rejecting all.
    thresholds = np.r_[np.linspace(.05, .95, 19), np.inf]
    records = []
    for _, row in rows.iterrows():
        image, masks = canonical(row, "red", opts.canvas)
        score = heatmaps(model, image, opts.patch, opts.patch_batch, device)[0]
        gt, n = ndimage.label(masks[0])
        for cut in thresholds:
            hits, false_positives, _ = _match_components(score, cut, gt, n)
            records.append(dict(image=row.image, patient=row.patient, threshold=cut,
                                annotated=n, detected=hits, false_positives=false_positives))
    by_image = pd.DataFrame(records)
    by_image.to_csv(out / "ma_froc_by_image.csv", index=False)
    totals = by_image.groupby("threshold", as_index=False)[
        ["annotated", "detected", "false_positives"]].sum()
    totals["sensitivity"] = totals.detected / totals.annotated
    totals["fp_per_image"] = totals.false_positives / len(rows)
    totals.to_csv(out / "ma_froc.csv", index=False)
    best = totals.loc[totals.fp_per_image <= 1].sort_values(
        ["sensitivity", "fp_per_image", "threshold"], ascending=[False, True, False]).iloc[:1]
    best.to_csv(out / "ma_at_one_fp.csv", index=False)
    print(best.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed study folder")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--canvas", type=int, default=1536)
    parser.add_argument("--patch", type=int, default=384)
    parser.add_argument("--patch-batch", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if (min(args.epochs, args.patch, args.patch_batch) < 1 or args.workers < 0
            or args.canvas < args.patch or args.patch % 32):
        parser.error("Use positive epochs and batch, nonnegative workers, and a patch divisible by 32 within the canvas")

    from torch import load
    from .data import read_manifest
    from .specialists import annotation_rows, train_candidate
    from .training import device_for, digest

    root, out = args.run.resolve(), args.out.resolve()
    opts = argparse.Namespace(**json.loads((root / "config.json").read_text())["options"])
    for name in ("canvas", "patch", "patch_batch", "device", "workers"):
        setattr(opts, name, getattr(args, name))
    opts.specialist_epochs = args.epochs
    winner = json.loads((root / "winners.json").read_text())["red"]
    policy = winner["tune"]
    rows = annotation_rows(args.annotations, "red", read_manifest(root / "development.csv"))
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out / "specialist.pt"
    result = train_candidate(
        rows, "red", "r18", policy, opts, checkpoint,
        model_factory=lambda: build_model(args.arm, not opts.scratch, policy, opts.last),
        target_channels=None if args.arm == "joint" else (0,), selection_channels=(0,),
        checkpoint_metadata={"ma_ablation_arm": args.arm})
    config = dict(vars(args), annotations_sha256=digest(args.annotations),
                  development_sha256=digest(root / "development.csv"),
                  cohort="Exploratory specialist selection split; threshold and checkpoint selected here")
    (out / "run.json").write_text(json.dumps(dict(config=config, training=result), default=str, indent=2))
    device = device_for(opts.device)
    model = build_model(args.arm)
    model.load_state_dict(load(checkpoint, map_location="cpu", weights_only=True)["state"])
    report(model.to(device).eval(), rows.loc[rows.split == "select"], opts, device, out)


if __name__ == "__main__":
    main()
