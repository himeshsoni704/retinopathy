#!/usr/bin/env python3
"""Run the paired degradation test on the 27 IDRiD test photographs with a supplied detector.

--checkpoint is a state dict for dr.blur_replication.build(False), or a stored checkpoint that
holds one under "model", "net" or "state". Use the threshold that was chosen on the selection photographs.
An interrupted run continues where it stopped. The output folder must not hold a run with other settings.
"""
import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from idrid import TEST, canvas, locate, validate
from safe_runs import digest, same_run, write


def plain(x):
    return x.item() if hasattr(x, "item") else str(x)


def load(path, device):
    import torch
    from dr import blur_replication as rep
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model", "net", "state"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    net = rep.build(False)
    net.load_state_dict(state)
    return net.eval().to(device)


def one(job):
    k, files, checkpoint, points, out, device = job
    target = out / f"photograph-{k}.json"
    if target.exists():
        return k
    import torch
    from dr import blur_extension as ext
    if device == "cpu":
        torch.set_num_threads(1)
    photo, masks = canvas(files, k)
    result = ext.evaluate_eye(photo, np.asarray(masks, bool), load(checkpoint, device), device, f"IDRID_{k}", f"IDRID_{k}", points, False)
    write(target, json.dumps(result, default=plain))
    return k


def bootstrap(images, values, seed=11, draws=10000):
    names, i = np.unique(np.asarray(images, str), return_inverse=True)
    values = np.asarray(values, float)
    row = dict(n=len(values), images=len(names), estimate=values.mean() if len(values) else np.nan)
    if len(names) > 1:
        sums, counts = np.bincount(i, weights=values), np.bincount(i)
        index = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
        row["ci_low"], row["ci_high"] = np.quantile(sums[index].sum(1) / counts[index].sum(1), [.025, .975])
    return row


def summarize(out):
    """Aggregate tables. The per-photograph files stay local."""
    done = [json.loads(p.read_text()) for p in sorted(out.glob("photograph-*.json"))]
    clean = pd.DataFrame([r for d in done for r in d["clean"]])
    views = pd.DataFrame([r for d in done for r in d["views"]])
    if views.empty:
        raise SystemExit("No haemorrhage was detected with a valid nearby location at this threshold, so there is no effect to estimate.")
    totals = clean.groupby(["budget", "rule", "tau"]).agg(images=("image", "nunique"), annotated=("annotated", "sum"),
                                                          hits=("hits", "sum"), fp=("fp", "sum")).reset_index()
    totals["sensitivity"], totals["fppi"] = totals.hits / totals.annotated, totals.fp / totals.images
    rows = []
    for (budget, rule, family), g in views.groupby(["budget", "rule", "family"]):
        d = g.assign(d=100 * (g.target.astype(float) - g.nearby.astype(float))).pivot(index=["image", "component"], columns="level", values="d")
        kept = g.pivot(index=["image", "component"], columns="level", values=["target", "nearby"]).astype(int)
        for name, v in (("2", d[2]), ("5", d[5]), ("5m2", d[5] - d[2])):
            row = dict(budget=budget, rule=rule, family=family, endpoint=name)
            if name != "5m2":
                row.update(target_kept=int(kept["target", int(name)].sum()), nearby_kept=int(kept["nearby", int(name)].sum()))
            rows.append({**row, **bootstrap(d.index.get_level_values(0), v)})
    return totals, pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="Folder with the extracted IDRiD segmentation subset")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--sha256", help="Expected hash of the checkpoint")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--workers", type=int, default=1, help="Processes; use 1 on a GPU")
    a = p.parse_args()
    problems = validate(a.data)
    if problems:
        raise SystemExit("IDRiD copy is incomplete: " + "; ".join(problems[:5]))
    checkpoint = digest(a.checkpoint)
    if a.sha256 and checkpoint != a.sha256.lower():
        raise SystemExit(f"Checkpoint hash {checkpoint} does not match")
    same_run(a.out, "photograph-*.json", checkpoint=checkpoint, threshold=a.threshold)
    points = [dict(budget=1.0, tau=a.threshold)]  # every matching rule is scored at this threshold
    files = locate(a.data)
    jobs = [(k, files[k], a.checkpoint, points, a.out, a.device) for k in TEST]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(one, jobs))
    else:
        list(map(one, jobs))
    clean, effects = summarize(a.out)
    clean.to_csv(a.out / "clean.csv", index=False)
    effects.to_csv(a.out / "effects.csv", index=False)
    (a.out / "run.json").write_text(json.dumps(dict(checkpoint_sha256=checkpoint, threshold=a.threshold, device=a.device), indent=1))
    print(effects.to_string(index=False))


if __name__ == "__main__":
    main()
