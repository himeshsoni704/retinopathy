"""Fit development-only controls, spatial heads and auxiliary detectability."""
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from .attention_evaluation import COVERAGES, labels
from .attention_model import ARMS, LESIONS, Reliability

AUXILIARY = ("H", "I", "J", "heatmap", "image")


def features_for_e(data, models):
    result = []
    for k, model in enumerate(models):
        if model is None:
            result.append(np.zeros((len(data["bio"]), 2)))
            continue
        spatial = np.concatenate((data["bio"][:, k, :, :3], data["deg"][..., [0, 2, 8]]), axis=-1)
        predictions = model.predict_proba(spatial.reshape(-1, spatial.shape[-1]))[:, 1].reshape(spatial.shape[:2])
        result.append(pool(predictions[..., None], data["field"]))
    return np.concatenate(result, axis=1)


def pool(values, field):
    summaries = []
    for sample, support in zip(values, field > 0):
        valid = sample[..., support, :].reshape(-1, sample.shape[-1])
        summaries.append(np.r_[valid.mean(0), np.quantile(valid, .1, axis=0)] if len(valid)
                         else np.zeros(sample.shape[-1]*2))
    return np.asarray(summaries)


def linear_features(data, arm, probes):
    g = data["global_features"]
    stop = {"A": 10, "B": 13}.get(arm, g.shape[1])
    pieces = [g[:, 6:stop]]
    if arm in ("D", "E"):
        pieces.extend((pool(data["deg"], data["field"]), *(pool(data["bio"][:, k, :, :4], data["field"]) for k in range(len(LESIONS)))))
    if arm == "E":
        pieces.append(features_for_e(data, probes))
    return np.concatenate(pieces, axis=1)


def train_old_probes(pairs):
    models = []
    target = pairs["retained"]
    for k in range(len(LESIONS)):
        take = np.flatnonzero(pairs["lesion_index"] == k)
        if not len(take) or np.unique(target[take]).size < 2:
            models.append(None)
            continue
        tile = pairs["tile"][take]
        x = np.c_[pairs["bio"][take, k, tile, :3], pairs["deg"][take, tile][:, [0, 2, 8]]]
        models.append(make_pipeline(StandardScaler(), LogisticRegression(C=.1)).fit(x, target[take]))
    if not any(model is not None for model in models):
        raise ValueError("No lesion type has both retained and lost development examples")
    return models


def normalize_fit(data):
    variables = data["global_features"]
    embedding = data["embedding"]
    # Only natural fit data determines scaling. The last dimension is the feature axis.
    def scaler(x, valid=None):
        flat = x.reshape(-1, x.shape[-1]) if valid is None else x[valid]
        return flat.mean(0), flat.std(0).clip(1e-5)
    field = data["field"] > 0
    if not field.any():
        raise ValueError("Development cache contains no valid retinal field")
    return dict(bio=scaler(data["bio"], np.broadcast_to(field[:, None], data["bio"].shape[:-1])),
                deg=scaler(data["deg"], field), global_features=scaler(variables), embedding=scaler(embedding))


def inputs(data, norm, indices, device, *, auxiliary=False):
    def scale(k):
        center, spread = norm[k]
        return np.clip((data[k][indices]-center)/spread, -10, 10)
    g = scale("global_features")
    # Synthetic retention depends only on the regional module. No synthetic-image embedding is needed.
    z = np.zeros((len(g), len(norm["embedding"][0]))) if auxiliary else scale("embedding")
    return tuple(torch.as_tensor(a, dtype=torch.float32, device=device)
                 for a in (scale("bio"), scale("deg"), data["field"][indices], np.c_[g, z], g[:, :6]))


def fit_neural(args, arm, fit, pairs, seed, resume_path=None):
    torch.manual_seed(seed)
    device = torch.device(args.device)
    norm = normalize_fit(fit)
    model = Reliability(fit["bio"].shape[-1], fit["deg"].shape[-1],
                        fit["global_features"].shape[-1] + fit["embedding"].shape[-1], 6, arm,
                        layers=args.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001)
    mode = device.type == "cuda" and args.amp
    scaler = torch.amp.GradScaler("cuda", enabled=mode)
    y, _, _ = labels(fit)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    first, accrued = 0, 0.
    if resume_path is not None and resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        torch.set_rng_state(state["torch_rng"])
        first, accrued = state["epoch"], state["seconds"]
    for epoch in range(first, args.epochs):
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        model.train()
        order = rng.permutation(len(y))
        for offset in range(0, len(y), args.batch):
            ids = order[offset:offset+args.batch]
            targets = torch.as_tensor(y[ids], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=mode):
                logits, _ = model(*inputs(fit, norm, ids, device))
                loss = F.binary_cross_entropy_with_logits(logits.float(), targets)
                if arm in AUXILIARY:
                    ix = rng.integers(len(pairs["retained"]), size=len(ids))
                    _, retention = model(*inputs(pairs, norm, ix, device, auxiliary=True))
                    kind = torch.as_tensor(pairs["lesion_index"][ix], device=device)
                    tile = torch.as_tensor(pairs["tile"][ix], device=device)
                    values = retention[torch.arange(len(ix), device=device), kind, tile]
                    target = torch.as_tensor(pairs["retained"][ix], dtype=torch.float32, device=device)
                    loss = loss + args.aux_weight * F.binary_cross_entropy_with_logits(values.float(), target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss for arm {arm} seed {seed}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            if not torch.isfinite(grad) and not mode:
                raise FloatingPointError(f"Nonfinite gradient for arm {arm} seed {seed}")
            scaler.step(opt)
            scaler.update()
        if resume_path is not None:
            partial = resume_path.with_suffix(".partial")
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                            epoch=epoch+1, seconds=accrued+perf_counter()-start,
                            torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None), partial)
            partial.replace(resume_path)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    stats = dict(seconds=accrued+perf_counter()-start, parameters=sum(p.numel() for p in model.parameters()),
                 gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    return model.cpu().eval(), norm, stats


@torch.inference_mode()
def neural_scores(model, norm, data, args):
    device = torch.device(args.device)
    logits = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    model.to(device).eval()
    try:
        for offset in range(0, len(data["grade"]), args.batch):
            ix = np.arange(offset, min(len(data["grade"]), offset+args.batch))
            logit, _ = model(*inputs(data, norm, ix, device))
            logits.append(logit.float().cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    finally:
        model.cpu()
    return np.concatenate(logits), perf_counter()-start, peak


def calibrate(cal, raw):
    y, _, _ = labels(cal)
    models, probability = [], []
    for k in range(2):
        if np.unique(y[:, k]).size != 2:
            raise ValueError("Risk calibration requires both label classes for each endpoint")
        model = LogisticRegression().fit(raw[:, k:k+1], y[:, k])
        if model.coef_[0, 0] < 0:
            model.coef_[0, 0] = 0.
            rate = y[:, k].mean()
            model.intercept_[0] = np.log(rate / (1-rate))
        models.append(model)
        probability.append(model.predict_proba(raw[:, k:k+1])[:, 1])
    p = np.stack(probability, axis=0)
    return models, np.quantile(p, COVERAGES, axis=1, method="inverted_cdf").T


def apply_calibration(models, logits):
    return np.column_stack([model.predict_proba(logits[:, k:k+1])[:, 1] for k, model in enumerate(models)])


def referral_control(data):
    p = data["global_features"][:, 5]
    return np.column_stack((data["global_features"][:, 6], np.where(p < .5, p, 0.)))


def fit_linear(arm, fit, probes):
    y, _, _ = labels(fit)
    x = linear_features(fit, arm, probes)
    return [make_pipeline(StandardScaler(), LogisticRegression(C=.1)).fit(x, y[:, k]) for k in range(2)]


def linear_scores(arm, models, data, probes):
    x = linear_features(data, arm, probes)
    return np.column_stack([model.decision_function(x) for model in models])


LINKAGE_COLS = ["level", "target", "quality_good", "global_damage", "whole_field_laplacian_change"]


def linkage_cohort(pairs, endpoint, lens):
    subset = pairs.loc[pairs[f"clean_{endpoint}_correct"] & (pairs.grade >= 0)]
    if lens != "all":
        subset = subset.loc[subset.lesion == lens]
    return subset.assign(target=(subset.arm == "target").astype(int))


def linkage_models(x, y):
    return [make_pipeline(StandardScaler(), LogisticRegression(C=.1)).fit(x[cols], y)
            for cols in (LINKAGE_COLS, LINKAGE_COLS + ["retained"])]


def linkage_predict(x, models):
    return np.column_stack([model.predict_proba(x[cols])[:, 1]
                            for model, cols in zip(models, (LINKAGE_COLS, LINKAGE_COLS + ["retained"]))])


def lock_linkage(pairs):
    result = {}
    for endpoint in ("grade", "referral"):
        for lesion in ("all", *LESIONS[:2]):
            table = linkage_cohort(pairs, endpoint, lesion)
            y = table[f"new_{endpoint}_error"].to_numpy(bool)
            if table.patient.nunique() >= 3 and np.unique(y).size == 2:
                result[endpoint, lesion] = linkage_models(table, y)
    return result


def grade_linkage(pairs, locked=None):
    """Predictive association conditional on correct clean grading and eligible detected lesions."""
    records = []
    for endpoint in ("grade", "referral"):
        for lens in ("all", *LESIONS[:2]):
            x = linkage_cohort(pairs, endpoint, lens)
            y = x[f"new_{endpoint}_error"].to_numpy(bool)
            n = x.patient.nunique()
            result = dict(endpoint=endpoint, lesion=lens, groups=n, n=len(y), errors=int(y.sum()))
            if n < 3 or np.unique(y).size < 2:
                records.append(dict(**result, status="insufficient_verified_grade_outcomes"))
                continue
            if locked is not None:
                model = locked.get((endpoint, lens))
                if model is None:
                    records.append(dict(**result, status="no_locked_development_model"))
                    continue
                scores = linkage_predict(x, model)
            else:
                scores = np.full((len(y), 2), np.nan)
                for train, test in GroupKFold(min(n, 5)).split(x, y, groups=x.patient):
                    if np.unique(y[train]).size == 2:
                        scores[test] = linkage_predict(x.iloc[test], linkage_models(x.iloc[train], y[train]))
            keep = np.isfinite(scores).all(1)
            if np.unique(y[keep]).size != 2:
                records.append(dict(**result, status="insufficient_group_holdout_outcomes"))
                continue
            status = "development_group_held_out" if locked is None else "frozen_development_model"
            records.append(dict(**result, status=status, evaluated=int(keep.sum()),
                                base_ap=average_precision_score(y[keep], scores[keep, 0]),
                                plus_retention_ap=average_precision_score(y[keep], scores[keep, 1]),
                                base_brier=brier_score_loss(y[keep], scores[keep, 0]),
                                plus_retention_brier=brier_score_loss(y[keep], scores[keep, 1])))
    return pd.DataFrame(records)
