"""Opt-in epoch recovery for a single notebook training stage."""
import os
import random
from pathlib import Path

import numpy as np
import torch


def load_epoch(model, optimizer, scaler, device, scheduler=None, identity=None):
    filename = os.environ.get("DR_STAGE_EPOCH_FILE")
    if not filename or not Path(filename).is_file():
        return {}
    state = torch.load(filename, map_location="cpu", weights_only=True)
    # Files written before this check hold no identity and are accepted as they were.
    saved = state.pop("identity", None)
    if identity is not None and saved is not None and saved != identity:
        raise ValueError(f"Resume configuration or manifest differs from {filename}")
    model.load_state_dict(state.pop("model"))
    optimizer.load_state_dict(state.pop("optimizer"))
    scaler.load_state_dict(state.pop("scaler"))
    if scheduler is not None:
        scheduler.load_state_dict(state.pop("scheduler"))
    torch.set_rng_state(state.pop("torch_rng"))
    if device.type == "cuda":
        torch.cuda.set_rng_state(state.pop("cuda_rng"), device)
    random.setstate(state.pop("python_rng"))
    name, keys, pos, has_gauss, cached = state.pop("numpy_rng")
    np.random.set_state((name, keys.numpy().astype(np.uint32), pos, has_gauss, cached))
    print(f"Recovered {len(state['history'])} completed epochs from {filename}", flush=True)
    return state


def save_epoch(model, optimizer, scaler, device, progress, scheduler=None, identity=None):
    filename = os.environ.get("DR_STAGE_EPOCH_FILE")
    if not filename:
        return
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state = dict(progress, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scaler=scaler.state_dict(), torch_rng=torch.get_rng_state(),
                 python_rng=random.getstate(),
                 numpy_rng=(name,torch.from_numpy(keys.astype(np.int64)),pos,has_gauss,cached))
    if identity is not None:
        state["identity"] = identity
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(device)
    tmp = path.with_suffix(".tmp")
    torch.save(state,tmp)
    tmp.replace(path)
