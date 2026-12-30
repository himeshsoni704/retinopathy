#!/usr/bin/env python3
"""Build the 1536-pixel canvases of the external data from local copies of DDR and TJDR.

DDR:  DDR-dataset/lesion_segmentation/{train,valid,test} with masks in label/ or "segmentation label/".
TJDR: test/image and test/annotation. The annotation is an index map: 1 hard exudate, 2 haemorrhage,
      3 microaneurysm, 4 soft exudate. The canvases hold photographs and must stay private.
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import idrid  # noqa: F401  Puts the repository root on the import path.
from dr.images import field_box

SIZE = 1536


def items(ddr, tjdr):
    out = []
    for split in ("train", "valid", "test") if ddr else ():
        folder = Path(ddr) / split
        label = next((p for p in (folder / "label", folder / "segmentation label") if p.exists()), None)
        if label is None:
            raise SystemExit(f"No label folder in {folder}")
        for f in sorted((folder / "image").iterdir()):
            out.append((f"ddr_{split}", f.stem, f, *[next((label / c).glob(f.stem + ".*"), label / c / f"{f.stem} (missing)") for c in ("MA", "HE")]))
    if tjdr:
        for f in sorted((Path(tjdr) / "image").iterdir()):
            out.append(("tjdr_test", f.stem, f, Path(tjdr) / "annotation" / f.name, None))
    return out


def prepare(job):
    (group, name, photo, ma, he), out = job
    try:
        image = Image.open(photo).convert("RGB")
        if he is None:
            index = np.asarray(Image.open(ma))
            masks = [Image.fromarray(np.uint8(index == c) * 255) for c in (3, 2)]
        else:
            masks = [Image.open(p).convert("L") for p in (ma, he)]
        assert all(m.size == image.size for m in masks), "mask size differs"
        box = field_box(image, photo)
    except Exception as e:
        return dict(group=group, name=name, problem=str(e))

    def square(im, how):
        crop = im.crop(box)
        side = max(crop.size)
        canvas = Image.new(im.mode, (side, side))
        canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
        return np.asarray(canvas.resize((SIZE, SIZE), how))

    im = square(image, Image.Resampling.LANCZOS)
    m = np.stack([square(x, Image.Resampling.NEAREST) > 0 for x in masks])
    (out / group).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / group / f"{name}.npz", im=im, masks=m)
    return dict(group=group, name=name, pixels=hashlib.sha256(np.asarray(image).tobytes()).hexdigest(), width=image.width, height=image.height,
                field=max(box[2] - box[0], box[3] - box[1]), scale=SIZE / max(box[2] - box[0], box[3] - box[1]), haemorrhages=idrid.components(m[1])[1], haemorrhage_pixels=int(m[1].sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ddr", help="Folder lesion_segmentation of the DDR data set")
    p.add_argument("--tjdr", help="Folder test of the TJDR data set")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if not (a.ddr or a.tjdr):
        p.error("give --ddr, --tjdr or both")
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(prepare, [(i, a.out) for i in items(a.ddr, a.tjdr)], chunksize=4))
    (a.out / "index.json").write_text(json.dumps(rows, indent=1))
    for g in sorted({r["group"] for r in rows}):
        q = [r for r in rows if r["group"] == g]
        good = [r for r in q if "problem" not in r]
        print(g, len(q), "problems", [(r["name"], r["problem"]) for r in q if "problem" in r], "with haemorrhage", sum(r["haemorrhages"] > 0 for r in good), "haemorrhages", sum(r["haemorrhages"] for r in good))


if __name__ == "__main__":
    main()
