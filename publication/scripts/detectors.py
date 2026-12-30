"""Two detector architectures and their fixed-length training. Used by the converged-detector analysis.

unet34: the U-Net with a ResNet-34 encoder used in the study.
fpn50:  a feature pyramid network with a ResNeXt-50 encoder. It also learns the microaneurysm masks,
        because many false positives of the U-Net lie on annotated microaneurysms.
Both use the patches, sampler, loss and optimizer of dr.blur_replication, 16 epochs, a cosine learning
rate and the final weights. No blur, contrast or brightness augmentation is used.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import idrid  # noqa: F401  Puts the repository root on the import path.
from dr import blur_replication as rep

EPOCHS = 16


class FPN(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        import timm
        self.encoder = timm.create_model("resnext50_32x4d", pretrained=False, features_only=True)
        channels = self.encoder.feature_info.channels()
        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in channels])
        self.smooth = nn.Sequential(nn.Conv2d(width, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.ReLU(),
                                    nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.ReLU())
        self.head = nn.Conv2d(64, 2, 1)

    def forward(self, x):
        features = [f(v) for f, v in zip(self.lateral, self.encoder(x))]
        y = features[-1]
        for skip in reversed(features[:-1]):
            y = skip + F.interpolate(y, skip.shape[-2:], mode="bilinear", align_corners=False)
        return F.interpolate(self.head(self.smooth(y)), x.shape[-2:], mode="bilinear", align_corners=False)


class Reduced(nn.Module):
    """Runs a detector on the whole photograph at two thirds of the canvas size and returns the logits at full size."""

    def __init__(self, net, size=1024):
        super().__init__()
        self.net, self.size = net, size

    def forward(self, x):
        y = F.interpolate(x, (self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        return F.interpolate(self.net(y.contiguous(memory_format=torch.channels_last)).float(), x.shape[-2:], mode="bilinear", align_corners=False)


def build(arch, imagenet=None):
    if arch == "fpn50":
        net = FPN()
        if imagenet:
            weights = torch.load(imagenet, map_location="cpu", weights_only=True)
            missing, _ = net.encoder.load_state_dict({k: v for k, v in weights.items() if not k.startswith("fc.")}, strict=False)
            assert not missing, missing
        return net
    net = rep.build(False)
    if imagenet:
        from train_longer_detector import load_encoder
        load_encoder(net, imagenet)
    return net


def loss_of(logits, target):
    p = logits.sigmoid()
    focal = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * (p - target).square()
    dice = (2 * (p * target).sum((2, 3)) + 1) / ((p + target).sum((2, 3)) + 1)
    return focal.mean() + 1 - dice.mean()


def train(arch, seed, images, imagenet, out, device="cpu", threads=None):
    """images: list of (photograph, (2, H, W) masks ordered microaneurysm then haemorrhage, lesion points)."""
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    net = build(arch, imagenet).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    # The sampler only crops and flips, so both masks travel together as channels, haemorrhage first.
    data = [(im, np.stack([m[1], m[0]], -1), pts) for im, m, pts in images]
    steps, history = len(data) * 6, []
    resume = out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location=device, weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        history = state["history"]
    for epoch in range(len(history) + 1, EPOCHS + 1):
        net.train()
        begin, stream, losses = time.time(), rep.samples(data, seed, epoch), []
        for i in range(steps):
            for group in opt.param_groups:
                group["lr"] = 1.5e-4 * (1 + math.cos(math.pi * ((epoch - 1) * steps + i) / (steps * EPOCHS)))
            x, y = zip(*(next(stream) for _ in range(4)))
            x = rep.tensor(x, device).contiguous(memory_format=torch.channels_last)
            y = torch.from_numpy(np.stack(y)).permute(0, 3, 1, 2).float().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, torch.bfloat16):
                z = net(x)
            z = z.float()
            loss = loss_of(z, y[:, :z.shape[1]])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), seconds=time.time() - begin))
        print(arch, seed, history[-1], flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), history=history), out / "partial.pt")
        (out / "partial.pt").replace(resume)
    torch.save(net.state_dict(), out / "final.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1))
    print("DONE", arch, seed, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="Folder with the extracted IDRiD segmentation subset")
    p.add_argument("--refined", help="Folder written by refined_masks.py. Trains on the refined masks.")
    p.add_argument("--arch", choices=["unet34", "fpn50"], required=True)
    p.add_argument("--imagenet", required=True, help="ImageNet weights of the encoder")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = p.parse_args()
    from idrid import DEVELOPMENT, SELECT, canvas, components, locate, validate
    from safe_runs import digest, same_run
    from train_longer_detector import lesion_points
    problems = validate(a.data)
    if problems:
        raise SystemExit("IDRiD copy is incomplete: " + "; ".join(problems[:5]))
    files, images = locate(a.data), []
    for k in DEVELOPMENT:
        if k not in SELECT:
            photo, masks = canvas(files[k], k)
            if a.refined:
                masks = np.load(Path(a.refined) / f"canvas_{k:02d}.npz")["masks"]
            masks = np.asarray(masks, bool)
            images.append((np.asarray(photo), masks, lesion_points(*components(masks[1]))))
    same_run(a.out, "*.pt", arch=a.arch, seed=a.seed, imagenet=digest(a.imagenet), refined=bool(a.refined))
    train(a.arch, a.seed, images, a.imagenet, a.out, a.device)


if __name__ == "__main__":
    main()
