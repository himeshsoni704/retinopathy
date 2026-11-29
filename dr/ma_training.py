"""Development-only MA screening, sanity gate, and native-resolution model selection."""
from functools import lru_cache
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
from torch.utils.data import Dataset, DataLoader

from .epoch_resume import load_epoch, save_epoch
from .images import seed_for
from .ma_metrics import BUDGETS, CUTS, DEV_CUTS, component_counts, operating_indices, pixel_counts, pixel_summary
from .ma_native import (ARCH, MAUNet, focal_dice, load_eye, native_map, pad_array,
                        patch_tensor, prepare_input)
from .runtime import Profile, autocast, precision


@torch.no_grad()
def audit_masks(rows, output, old_canvas):
    """Audit legacy resampling separately from the native geometry and save overlays."""
    records = []
    preview = output/"overlays"
    preview.mkdir(exist_ok=True)
    for i, row in enumerate(rows.itertuples()):
        image, target, original = load_eye(row.path, row.ma)
        h, w = target.shape
        side = max(h, w)
        mask = Image.new("L", (side, side))
        mask.paste(Image.fromarray(target.astype(np.uint8)*255), ((side-w)//2, (side-h)//2))
        old = np.asarray(mask.resize((old_canvas, old_canvas), Image.Resampling.NEAREST)) > 0
        records.append(dict(image=row.image, split=row.split, native_width=w, native_height=h,
                            annotated_pixels=original, native_pixels=int(target.sum()),
                            native_components=ndimage.label(target)[1], legacy_pixels=int(old.sum()),
                            legacy_components=ndimage.label(old)[1], legacy_canvas=old_canvas))
        if i < 8 or (row.split == "select" and not any((preview).glob("select-*"))):
            photo = Image.fromarray(image)
            overlay = photo.copy()
            draw = ImageDraw.Draw(overlay)
            # Circles keep subpixel lesions visible in the thumbnail; the inset is 1:1.
            locations = ndimage.find_objects(ndimage.label(target)[0])
            for ys, xs in locations:
                x, y = (xs.start+xs.stop)//2, (ys.start+ys.stop)//2
                draw.ellipse((x-14, y-14, x+14, y+14), outline="#00f9e8", width=4)
            photo.thumbnail((800, 800))
            overlay.thumbnail((800, 800))
            panels = Image.new("RGB", (photo.width*2, photo.height), "black")
            panels.paste(photo, (0, 0))
            panels.paste(overlay, (photo.width, 0))
            panels.save(preview/f"{row.split}-{i:03d}.png")
            if locations:
                ys, xs = locations[0]
                x, y = xs.start, ys.start
                rect = (max(0, x-64), max(0, y-64), min(w, x+64), min(h, y+64))
                detail = image[rect[1]:rect[3], rect[0]:rect[2]].copy()
                detail_mask = target[rect[1]:rect[3], rect[0]:rect[2]]
                inset = np.concatenate([detail.copy(), detail, np.repeat(detail_mask[..., None], 3, -1)*255],
                                       axis=1).astype(np.uint8)
                view = inset[:, detail.shape[1]:2*detail.shape[1]]
                view[detail_mask] = [0, 255, 240]
                Image.fromarray(inset).save(preview/f"inset-{i:03d}.png")
    table = pd.DataFrame(records)
    for split in ("train", "select"):
        if not (table.loc[table.split == split, "native_components"] > 0).any():
            raise ValueError(f"No native MA targets in the {split} split")
    pending = output/"mask_audit.partial"
    table.to_csv(pending, index=False)
    pending.replace(output/"mask_audit.csv")
    return table


class EyePatches(Dataset):
    """Balanced within positive eyes; mine high-scoring MA-free retinal patches."""
    def __init__(self, rows, patch, count, seed, preprocessing):
        self.rows = list(rows.itertuples())
        self.patch, self.count, self.seed = patch, count, seed
        self.preprocessing = preprocessing
        self.hard = {}
        self.epoch = 0
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.order = np.random.default_rng(seed_for(self.seed, epoch)).permutation(len(self.rows))

    def __len__(self):
        return len(self.rows)*self.count

    @staticmethod
    @lru_cache(maxsize=3)
    def inputs(path, target_path, patch, preprocessing):
        photo, mask, _ = load_eye(path, target_path)
        image = pad_array(prepare_input(photo, preprocessing), patch)
        field = pad_array(photo.max(axis=2) > 12, patch)
        labels, n = ndimage.label(mask)
        centers = np.rint(ndimage.center_of_mass(mask, labels, np.arange(1, n+1))).astype(int)
        return image, pad_array(mask, patch), field, centers

    def load(self, row):
        return self.inputs(row.path, row.ma, self.patch, self.preprocessing)

    def background(self, mask, field, rng, attempts=40):
        p = self.patch
        h, w = mask.shape
        for _ in range(attempts):
            y, x = int(rng.integers(h-p+1)), int(rng.integers(w-p+1))
            if field[y:y+p, x:x+p].mean() >= .75 and not mask[y:y+p, x:x+p].any():
                return y, x
        return None

    def positive(self, mask, centers, rng):
        p = self.patch
        h, w = mask.shape
        center = centers[rng.integers(len(centers))]
        for shift in (rng.integers(p//4, 3*p//4, size=2), (p//2, p//2)):
            y, x = np.clip(center-shift, 0, (h-p, w-p))
            if mask[y:y+p, x:x+p].any():
                return int(y), int(x)
        raise ValueError("A labelled positive sampler produced an empty patch")

    def __getitem__(self, index):
        row = self.rows[self.order[index//self.count]]
        image, mask, field, centers = self.load(row)
        rng = np.random.default_rng(seed_for(self.seed, self.epoch, row.image, index))
        p = self.patch
        if len(centers) and index % self.count % 2 == 0:
            y, x = self.positive(mask, centers, rng)
        else:
            hard = self.hard.get(row.image, ())
            pos = hard[rng.integers(len(hard))] if hard and index % self.count % 4 == 1 else self.background(mask, field, rng)
            if pos is None and not len(centers):
                raise ValueError(f"No usable negative retinal patch: {row.image}")
            y, x = self.positive(mask, centers, rng) if pos is None else pos
        im, target = image[y:y+p, x:x+p], mask[y:y+p, x:x+p]
        if rng.random() < .5:
            im, target = im[:, ::-1], target[:, ::-1]
        if rng.random() < .5:
            im, target = im[::-1], target[::-1]
        return patch_tensor(im), torch.from_numpy(target.copy()).float()[None]

    @torch.inference_mode()
    def mine(self, model, device, batch, mode):
        p = self.patch
        model.eval()
        for row in self.rows:
            image, mask, field, _ = self.load(row)
            rng = np.random.default_rng(seed_for(self.seed, self.epoch, row.image, "mine"))
            coords = sorted({pos for _ in range(16)
                             if (pos := self.background(mask, field, rng)) is not None})
            ranked = []
            for first in range(0, len(coords), batch):
                part = coords[first:first+batch]
                tiles = torch.stack([patch_tensor(image[y:y+p, x:x+p]) for y, x in part]).to(device)
                with autocast(device, mode):
                    maxima = model(tiles).float().flatten(1).amax(1).tolist()
                ranked.extend(zip(maxima, part))
            self.hard[row.image] = [coord for _, coord in sorted(ranked, reverse=True)[:4]]


def init_model(device, scratch):
    model = MAUNet(pretrained=not scratch).to(device)
    # Keep pretrained running statistics fixed for small batches. Affine parameters still learn.
    return model


def set_train(model):
    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eval()


def optimizer(model):
    encoder = [*model.stem.parameters(), *model.stages.parameters()]
    others = [p for key,p in model.named_parameters() if not key.startswith(("stem.", "stages."))]
    return torch.optim.AdamW([{"params": encoder, "lr": 1e-4}, {"params": others, "lr": 3e-4}])


def sanity(dataset, device, args, out):
    """Overfit frozen patch coordinates before any full training; never save this model."""
    model = init_model(device, args.scratch)
    rng = np.random.default_rng(args.seed)
    samples = []
    for row in dataset.rows:
        image, mask, _, centers = dataset.load(row)
        if len(centers):
            y, x = dataset.positive(mask, centers, rng)
            p = dataset.patch
            samples.append((patch_tensor(image[y:y+p, x:x+p]), mask[y:y+p, x:x+p].copy()))
        if len(samples) == 4:
            break
    if len(samples) < 2 or any(not m.any() for _,m in samples):
        raise ValueError("Sanity check requires >=2 positive training-eye patches")
    x = torch.stack([a for a,_ in samples]).to(device)
    y = torch.from_numpy(np.stack([m for _,m in samples])).float()[:, None].to(device)
    opt = optimizer(model)
    set_train(model)

    def snapshot():
        with torch.inference_mode():
            return torch.cat([model(a).float().sigmoid() for a in x.split(args.batch)])

    initial = snapshot()
    grad_peak = 0.
    encoder_grad_peak = 0.
    history = []
    passed = False
    for step in range(args.sanity_steps):
        a = step % len(x)
        opt.zero_grad(set_to_none=True)
        loss = focal_dice(model(x[a:a+1]), y[a:a+1])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite sanity loss")
        loss.backward()
        grad_peak = max(grad_peak, float(model.out.weight.grad.detach().norm()))
        encoder_grad_peak = max(encoder_grad_peak, float(model.stem[0].weight.grad.detach().norm()))
        opt.step()
        history.append(float(loss.detach()))
        if (step+1)%20 == 0 or step+1 == args.sanity_steps:
            prob = snapshot()
            pred = prob >= .5
            dice = float(2*(pred*y).sum()/(pred.sum()+y.sum()))
            change = float((prob-initial).abs().max())
            hits = sum(component_counts(a[0], b[0] > 0, [.5])[0, 0]
                       for a,b in zip(prob.cpu().numpy(), y.cpu().numpy()))
            pos_mean = float(prob[y>0].mean())
            neg_mean = float(prob[y==0].mean())
            passed = (np.isfinite(grad_peak+encoder_grad_peak) and min(grad_peak,encoder_grad_peak) > 0
                      and change > .05 and dice >= .25 and hits >= 2 and pos_mean > neg_mean)
            if passed:
                break
    result = dict(passed=bool(passed), steps=len(history), patch_positive_counts=y.sum((1,2,3)).tolist(),
                  init_positive_mean=float(initial[y>0].mean()), last_positive_mean=pos_mean,
                  last_negative_mean=neg_mean, head_grad_norm_max=grad_peak,
                  encoder_grad_norm_max=encoder_grad_peak, max_prediction_change=change,
                  dice_at_half=dice, lesions_detected=int(hits), training_losses=history)
    (out/"sanity.json").write_text(json.dumps(result, indent=2))
    if not passed:
        raise RuntimeError(f"Overfit gate failed. Full training stopped. Inspect {out/'sanity.json'}")


def score_checkpoint(predict, rows, cuts):
    all_counts = []
    pixel = []
    for row in rows.itertuples():
        photo, mask, _ = load_eye(row.path, row.ma)
        pred = predict(row, photo)
        field = photo.max(axis=2) > 12
        pred = np.where(field, pred, 0)
        all_counts.append(component_counts(pred, mask, cuts))
        pixel.append(pixel_counts(pred, mask, field, .5))
    counts = np.stack(all_counts)
    _, pos, neg = [sum(values) for values in zip(*pixel)]
    p_ap = pixel_summary([0,0,0], pos, neg)["pixel_pr_auc_binned"]
    return counts, p_ap


def train_config(train, select, args, device, out, patch, preprocessing, sanity_only=False):
    torch.manual_seed(args.seed)
    dataset = EyePatches(train, patch, args.patches, args.seed, preprocessing)
    gate = out/"sanity.json"
    if not gate.exists():
        sanity(dataset, device, args, out)
    elif not json.loads(gate.read_text())["passed"]:
        raise RuntimeError(f"Previous mandatory MA overfit gate failed: {gate}")
    if sanity_only:
        return None
    torch.manual_seed(args.seed)
    model = init_model(device, args.scratch)
    opt = optimizer(model)
    prof = Profile(device)
    mode = precision(device, args.precision)
    scaler = torch.amp.GradScaler("cuda", enabled=mode=="fp16")
    loader = DataLoader(dataset, batch_size=args.batch, num_workers=args.workers,
                        pin_memory=device.type=="cuda", shuffle=False)
    checkpoint_file = os.environ.get("DR_STAGE_EPOCH_FILE")
    state = load_epoch(model, opt, scaler, device) if checkpoint_file else {}
    records = state.get("history", [])
    best = tuple(state.get("best", (-1., -1.)))
    stale = state.get("stale", 0)
    dataset.hard = state.get("hard", {})
    peak = out/"best.pt"
    # Cap expensive full-resolution FROC passes; full threshold sweep occurs only for the selected model.
    rows = select
    for epoch in range(len(records), args.epochs):
        if stale >= args.patience:
            break
        dataset.set_epoch(epoch)
        if epoch and epoch % args.mine_every == 0:
            dataset.mine(model, device, args.batch, mode)
        set_train(model)
        loss_total = positive = 0.
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(device, mode):
                logits = model(x)
            loss = focal_dice(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite MA loss")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_total += float(loss.detach())*len(y)
            positive += int(y.sum())
        result = dict(epoch=epoch+1, mean_loss=loss_total/len(dataset), positive_pixels=positive)
        if (epoch+1)%args.validate_every == 0 or epoch+1 == args.epochs:
            model.eval()
            counts, p_ap = score_checkpoint(
                lambda row, photo: native_map(model, photo, patch, args.batch, device, preprocessing), rows, DEV_CUTS)
            summed = counts.sum(0)
            indices = operating_indices(summed, len(rows), DEV_CUTS)
            performance = float((summed[indices, 0]/summed[0, 2]).mean())
            result.update(dev_mean_froc=performance, dev_pixel_pr_auc_binned=p_ap)
            if (performance, p_ap) > best:
                best, stale = (performance, p_ap), 0
                pending = peak.with_suffix(".partial")
                torch.save(dict(state=model.state_dict(), ma_arch=ARCH, kind="red", patch=patch,
                                preprocessing=preprocessing, epoch=epoch+1), pending)
                pending.replace(peak)
            else:
                stale += 1
        records.append(result)
        save_epoch(model, opt, scaler, device, dict(history=records, best=best, stale=stale, hard=dataset.hard))
        pd.DataFrame(records).to_csv(out/"history.csv", index=False)
        print(out.name, result, flush=True)
        if stale >= args.patience:
            break
    return best, peak, prof.finish()


def lock_calibration(model, state, select, args, device, out):
    counts, _ = score_checkpoint(
        lambda row, photo: native_map(model, photo, state["patch"], args.batch, device, state["preprocessing"]),
        select, CUTS)
    summed = counts.sum(0)
    idx = operating_indices(summed, len(select), CUTS)
    pd.DataFrame(dict(threshold=CUTS, detected=summed[:, 0], false_positives=summed[:, 1],
                      annotated=summed[:, 2])).to_csv(out/"development_froc.csv", index=False)
    state["calibrated_thresholds"] = [float(CUTS[i]) for i in idx]
    state["froc_budgets"] = list(BUDGETS)
    state["development_detected_at_budgets"] = summed[idx, 0].tolist()
    if not summed[idx, 0].any():
        raise RuntimeError("No development detections at any selected FROC budget; no replacement exported")
    return state
