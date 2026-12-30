#!/usr/bin/env python3
"""Exploratory check: train one detector for a fixed number of epochs and keep the last weights.

Data, patches, loss, optimizer and architecture are those of dr.blur_replication. Only the length
of training and the stopping rule differ. About 4 minutes per epoch on 4 CPU cores. Resumes if interrupted.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from idrid import DEVELOPMENT, SELECT, canvas, components, locate, validate
from dr import blur_replication as rep
from safe_runs import digest, same_run


def load_encoder(net, path):
    from torchvision.models import resnet34
    r = resnet34()
    r.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    stages = [torch.nn.Sequential(r.conv1, r.bn1, r.relu), torch.nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3, r.layer4]
    for a, b in zip(net.encoder, stages):
        a.load_state_dict(b.state_dict())


def lesion_points(labels, n):
    points = []
    for j in range(1, n + 1):
        p = np.argwhere(labels == j)
        points.append(p[len(p) // 2])
    return np.array(points)


def step_loss(logits, target):
    p = logits.sigmoid()
    focal = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * (p - target).square()
    dice = (2 * (p * target).sum((1, 2, 3)) + 1) / ((p + target).sum((1, 2, 3)) + 1)
    return focal.mean() + 1 - dice.mean()


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", required=True)
    a.add_argument("--imagenet", required=True, help="torchvision-format ResNet-34 ImageNet weights")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--seed", type=int, default=11)
    a.add_argument("--epochs", type=int, default=16)
    a.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = a.parse_args()
    problems = validate(a.data)
    if problems:
        raise SystemExit("IDRiD copy is incomplete: " + "; ".join(problems[:5]))
    same_run(a.out, "*.pt", seed=a.seed, epochs=a.epochs, imagenet=digest(a.imagenet))
    torch.manual_seed(a.seed)
    files, train, select = locate(a.data), [], []
    for k in DEVELOPMENT:
        photo, masks = canvas(files[k], k)
        image, mask = np.asarray(photo), np.asarray(masks[1], bool)
        labels, n = components(mask)
        if k in SELECT:
            select.append((f"IDRID_{k:02}", image, labels))
        else:
            train.append((image, mask, lesion_points(labels, n)))
    net = rep.build(False)
    load_encoder(net, a.imagenet)
    net = net.to(a.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    steps, history = len(train) * 6, []
    resume = a.out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location=a.device, weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        history = state["history"]
    for epoch in range(len(history) + 1, a.epochs + 1):
        net.train()
        begin, stream, losses = time.time(), rep.samples(train, a.seed, epoch), []
        for i in range(steps):
            for group in opt.param_groups:
                group["lr"] = 1.5e-4 * (1 + math.cos(math.pi * ((epoch - 1) * steps + i) / (steps * a.epochs)))
            x, y = zip(*(next(stream) for _ in range(4)))
            x = rep.tensor(x, a.device).contiguous(memory_format=torch.channels_last)
            y = torch.from_numpy(np.stack(y)).float()[:, None].to(a.device)
            opt.zero_grad(set_to_none=True)
            loss = step_loss(net(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), seconds=time.time() - begin))
        print(history[-1], flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), history=history), a.out / "partial.pt")
        (a.out / "partial.pt").replace(resume)
    net.eval()
    rows = []
    for name, image, labels in select:
        rows.extend(rep.curve(rep.predict(net, image, a.device), labels, name))
    points = rep.choose(rep.totals(rows))
    torch.save(net.state_dict(), a.out / "final.pt")
    (a.out / "points.json").write_text(json.dumps(dict(history=history, points=points), indent=1, default=float))
    for p in points:
        print(f'Limit {p["budget"]:g}: threshold {p["tau"]:g}, selection sensitivity {p["sensitivity"]:.3f}')
    print("A threshold above 1 means that no grid value met the limit. The paper used the limits of 2 and 8 for this detector.")


if __name__ == "__main__":
    main()
