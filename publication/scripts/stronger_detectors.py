#!/usr/bin/env python3
"""Train the detectors of part B of EXTERNAL_TEST_PROTOCOL.md on IDRiD and DDR training photographs.

The two architectures are those of detectors.py. Changes: 426 training photographs instead of 43, 384-pixel
patches, a longer schedule, random turns, flips and scaling (0.8 to 1.25), and averaged weights. No blur,
contrast or brightness augmentation is used. TJDR and all test photographs are never read.
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from detectors import build, loss_of
from dr import blur_replication as rep

PATCH, BATCH, DECAY = 384, 4, .999


def pack(files, folder):
    """One uncompressed array of photographs and one of labels (bit 1 haemorrhage, bit 2 microaneurysm), read through memory maps."""
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "ready.json").exists():
        im = np.lib.format.open_memmap(folder / "im.npy", "w+", np.uint8, (len(files), 1536, 1536, 3))
        lab = np.lib.format.open_memmap(folder / "lab.npy", "w+", np.uint8, (len(files), 1536, 1536))
        for i, f in enumerate(files):
            with np.load(f) as z:
                im[i], m = z["im"], z["masks"]
            lab[i] = m[1] + 2 * m[0].astype(np.uint8)
        im.flush(), lab.flush()
        (folder / "ready.json").write_text(json.dumps([f.stem for f in files]))
    return np.load(folder / "im.npy", mmap_mode="r"), np.load(folder / "lab.npy", mmap_mode="r")


def centres(lab):
    """For each photograph, one point per haemorrhage or microaneurysm, so that large lesions are not favoured."""
    out = []
    for m in lab:
        points = []
        for bit in (1, 2):
            n, _, _, c = cv2.connectedComponentsWithStats(np.uint8(m & bit > 0), connectivity=4)
            points.append(np.rint(c[1:n, ::-1]).astype(int))
        out.append(points)
    return out


def sample(rng, im, lab, points):
    """Half of the patches lie on a haemorrhage, a sixth on a microaneurysm and the rest anywhere in the field."""
    size, u = PATCH, rng.random()
    want = 0 if u < 1 / 2 else 1 if u < 2 / 3 else None
    pool = [i for i, p in enumerate(points) if want is None or len(p[want])]
    i = pool[rng.integers(len(pool))]
    scale = math.exp(rng.uniform(math.log(.8), math.log(1.25)))
    side = int(round(size / scale))
    if want is None:
        a, r = rng.uniform(0, 2 * math.pi), 700 * math.sqrt(rng.random())
        c = np.array([768 + r * math.sin(a), 768 + r * math.cos(a)])
    else:
        c = points[i][want][rng.integers(len(points[i][want]))] + rng.uniform(-.4, .4, 2) * side
    y, x = (int(np.clip(v - side / 2, 0, 1536 - side)) for v in c)
    p, m = np.asarray(im[i, y:y + side, x:x + side]), np.asarray(lab[i, y:y + side, x:x + side])
    p = cv2.resize(p, (size, size), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    k, flip = rng.integers(4), rng.random() < .5
    p, m = np.rot90(p, k), np.rot90(m, k)
    if flip:
        p, m = p[:, ::-1], m[:, ::-1]
    return p.copy(), np.stack([m & 1, m >> 1], -1).copy()


def train(arch, seed, im, lab, points, imagenet, out, steps, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    net = build(arch, imagenet).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=.01)
    mean = {k: v.detach().clone() for k, v in net.state_dict().items()}
    first, history, resume = 0, [], out / "resume.pt"
    if resume.exists():
        s = torch.load(resume, weights_only=True)
        net.load_state_dict(s["net"]), opt.load_state_dict(s["opt"])
        mean, first, history = s["mean"], s["step"], s["history"]
    net.train()
    begin, losses = time.time(), []
    for i in range(first, steps):
        rng = np.random.default_rng([seed, i])
        rate = min(1, (i + 1) / 300) * 2e-4 * (1 + math.cos(math.pi * i / steps))
        for g in opt.param_groups:
            g["lr"] = rate
        x, y = zip(*(sample(rng, im, lab, points) for _ in range(BATCH)))
        x = rep.tensor(x, "cpu").contiguous(memory_format=torch.channels_last)
        y = torch.from_numpy(np.stack(y)).permute(0, 3, 1, 2).float()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", torch.bfloat16):
            z = net(x)
        z = z.float()
        loss = loss_of(z, y[:, :z.shape[1]])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        d = min(DECAY, (1 + i) / (10 + i))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                mean[k].lerp_(v, 1 - d) if v.is_floating_point() else mean[k].copy_(v)
        losses.append(loss.item())
        if (i + 1) % 250 == 0 or i + 1 == steps:
            history.append(dict(step=i + 1, loss=float(np.mean(losses)), seconds=time.time() - begin))
            print(arch, seed, history[-1], flush=True)
            losses, begin = [], time.time()
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), mean=mean, step=i + 1, history=history), out / "partial.pt")
            (out / "partial.pt").replace(resume)
    torch.save(mean, out / "final.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ddr", type=Path, required=True, help="Folder ddr_train written by external_data.py")
    p.add_argument("--idrid", type=Path, required=True, help="Folder with canvas_NN.npz of the IDRiD photographs")
    p.add_argument("--pack", type=Path, required=True, help="Folder for the uncompressed training arrays (4 GB)")
    p.add_argument("--arch", choices=["unet34", "fpn50"], required=True)
    p.add_argument("--imagenet", required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--steps", type=int, default=9000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from idrid import DEVELOPMENT, SELECT
    files = [a.idrid / f"canvas_{k:02d}.npz" for k in DEVELOPMENT if k not in SELECT] + sorted(a.ddr.glob("*.npz"))
    im, lab = pack(files, a.pack)
    train(a.arch, a.seed, im, lab, centres(lab), a.imagenet, a.out, a.steps, a.threads)


if __name__ == "__main__":
    main()
