#!/usr/bin/env python3
"""Train the detectors of part B of EXTERNAL_TEST_PROTOCOL.md on IDRiD and DDR training photographs.

The two architectures are those of detectors.py. Each step uses one whole photograph at 1024 pixels, because
detectors that see small patches mistake dark peripheral retina for haemorrhage. Training starts from a detector
that was trained on training photographs only. Turns, flips, shifts and scaling (0.85 to 1.2) are used. There is
no blur, contrast or brightness augmentation. TJDR and all test photographs are never read.
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from detectors import build
from dr import blur_replication as rep
from safe_runs import digest, same_run

SIZE, DECAY = 1024, .998


def pack(files, folder):
    """Photographs and masks (haemorrhage, microaneurysm) at the training size, reduced in the same way as at inference."""
    folder.mkdir(parents=True, exist_ok=True)
    ready, names = folder / "ready.json", [f.stem for f in files]
    if ready.exists() and json.loads(ready.read_text()) != names:
        raise SystemExit(f"{folder} was packed from other photographs. Use a new --pack folder.")
    if not ready.exists():
        im = np.lib.format.open_memmap(folder / "im.npy", "w+", np.uint8, (len(files), SIZE, SIZE, 3))
        lab = np.lib.format.open_memmap(folder / "lab.npy", "w+", np.uint8, (len(files), SIZE, SIZE, 2))
        for i, f in enumerate(files):
            with np.load(f) as z:
                x, m = z["im"], z["masks"]
            both = torch.from_numpy(np.concatenate([x, np.uint8(m[[1, 0]]).transpose(1, 2, 0) * 255], -1)).permute(2, 0, 1)[None].float()
            both = F.interpolate(both, (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)[0].round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
            im[i], lab[i] = both[..., :3], both[..., 3:]
        im.flush(), lab.flush()
        ready.write_text(json.dumps(names))
    return np.load(folder / "im.npy", mmap_mode="r"), np.load(folder / "lab.npy", mmap_mode="r")


def sample(rng, im, lab):
    k, scale = rng.integers(4), math.exp(rng.uniform(math.log(.85), math.log(1.2)))
    p, m = np.rot90(im, k), np.rot90(lab, k)
    if rng.random() < .5:
        p, m = p[:, ::-1], m[:, ::-1]
    shift = rng.uniform(-60, 60, 2) + (1 - scale) * SIZE / 2
    a = np.array([[scale, 0, shift[0]], [0, scale, shift[1]]], np.float32)
    return [cv2.warpAffine(np.ascontiguousarray(v), a, (SIZE, SIZE), flags=cv2.INTER_LINEAR) for v in (p, m)]


def loss_of(logits, target):
    p = logits.sigmoid()
    cross = F.binary_cross_entropy_with_logits(logits, target)
    dice = (2 * (p * target).sum((0, 2, 3)) + 1) / ((p + target).sum((0, 2, 3)) + 1)
    present = target.amax((0, 2, 3)) > .5
    return 5 * cross + ((1 - dice) * present).sum() / logits.shape[1]


def train(arch, seed, im, lab, start, out, steps, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    net = build(arch)
    net.load_state_dict(torch.load(start, map_location="cpu", weights_only=True))
    net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=.01)
    mean = {k: v.detach().clone() for k, v in net.state_dict().items()}
    first, history, resume = 0, [], out / "resume.pt"
    if resume.exists():
        s = torch.load(resume, weights_only=True)
        net.load_state_dict(s["net"]), opt.load_state_dict(s["opt"])
        mean, first, history = s["mean"], s["step"], s["history"]
    net.train()
    for m in net.modules():     # one photograph per step is too few to update the batch statistics
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
    begin, losses = time.time(), []
    for i in range(first, steps):
        order = np.random.default_rng([seed, i // len(im)]).permutation(len(im))
        rng, n = np.random.default_rng([seed, 1, i]), order[i % len(im)]
        for g in opt.param_groups:
            g["lr"] = min(1, (i + 1) / 100) * 1e-4 * (1 + math.cos(math.pi * i / steps))
        x, y = sample(rng, im[n], lab[n])
        x = rep.tensor([x], "cpu").contiguous(memory_format=torch.channels_last)
        y = torch.from_numpy(y).permute(2, 0, 1)[None].float() / 255
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", torch.bfloat16):
            z = net(x)
        z = z.float()
        loss = loss_of(z, y[:, :z.shape[1]])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        d = min(DECAY, (1 + i) / (10 + i))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                mean[k].lerp_(v, 1 - d) if v.is_floating_point() else mean[k].copy_(v)
        losses.append(loss.item())
        if (i + 1) % 200 == 0 or i + 1 == steps:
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
    p.add_argument("--pack", type=Path, required=True, help="Folder for the uncompressed training arrays (2 GB)")
    p.add_argument("--arch", choices=["unet34", "fpn50"], required=True)
    p.add_argument("--start", required=True, help="Weights to start from, trained on training photographs only")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from idrid import DEVELOPMENT, SELECT
    files = [a.idrid / f"canvas_{k:02d}.npz" for k in DEVELOPMENT if k not in SELECT] + sorted(a.ddr.glob("*.npz"))
    im, lab = pack(files, a.pack)
    same_run(a.out, "*.pt", arch=a.arch, seed=a.seed, steps=a.steps, start=digest(a.start), photographs=[f.stem for f in files])
    train(a.arch, a.seed, im, lab, a.start, a.out, a.steps, a.threads)


if __name__ == "__main__":
    main()
