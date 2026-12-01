"""Native-resolution MA U-Net with ResNet-34, full-resolution skip and scSE decoding."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, resnet34

from .images import field_box, seed_for
from .specialists import tensor

ARCH = "ma_scse_r34_v1"


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(8, cout), nn.SiLU(inplace=True))


class SCSE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels//8, 1),
                                     nn.ReLU(), nn.Conv2d(channels//8, channels, 1), nn.Sigmoid())
        self.spatial = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return torch.maximum(x*self.channel(x), x*self.spatial(x))


class SkipGate(nn.Module):
    """Additive gate on an encoder skip, conditioned on the decoder context."""
    def __init__(self, skip_channels, context_channels):
        super().__init__()
        width = max(8, skip_channels // 2)
        self.skip = nn.Conv2d(skip_channels, width, 1, bias=False)
        self.context = nn.Conv2d(context_channels, width, 1, bias=False)
        self.score = nn.Conv2d(width, 1, 1)

    def forward(self, skip, context):
        return skip * torch.sigmoid(self.score(F.relu(self.skip(skip) + self.context(context))))


class MAUNet(nn.Module):
    def __init__(self, pretrained=False, attention="scse", detail=True):
        super().__init__()
        if attention not in ("plain", "scse", "gated"):
            raise ValueError(f"Unknown attention: {attention}")
        self.use_detail = detail
        net = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.stages = nn.ModuleList([nn.Sequential(net.maxpool, net.layer1),
                                     net.layer2, net.layer3, net.layer4])
        self.detail = block(3, 16)
        self.bridge = nn.Conv2d(512, 128, 1)
        self.decode = nn.ModuleList(nn.Sequential(block(cin, cout), block(cout, cout))
                                    for cin, cout in ((384, 128), (256, 96), (160, 64), (128, 32), (48, 24)))
        self.out = nn.Conv2d(24, 1, 1)
        # Optional modules must not change the initial shared convolution weights.
        with torch.random.fork_rng(devices=[]):
            for layer, width in zip(self.decode, (128, 96, 64, 32, 24)):
                layer.append(SCSE(width) if attention == "scse" else nn.Identity())
            self.skip_gates = nn.ModuleList(
                SkipGate(skip, context) if attention == "gated" else nn.Identity()
                for skip, context in ((256,128), (128,128), (64,96), (64,64)))
        self.attention = attention

    def forward_features(self, x):
        detail = self.detail(x)
        skips = [detail if self.use_detail else torch.zeros_like(detail), self.stem(x)]
        for stage in self.stages:
            skips.append(stage(skips[-1]))
        h = self.bridge(skips.pop())
        for i, (skip, layer) in enumerate(zip(reversed(skips), self.decode)):
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            # The last, full-resolution detail skip is deliberately never gated.
            if self.attention == "gated" and i < len(self.skip_gates):
                skip = self.skip_gates[i](skip, h)
            h = layer(torch.cat((h, skip), dim=1))
        return h

    def forward(self, x):
        h = self.forward_features(x)
        return self.out(h)


def focal_dice(logits, target):
    logits = logits.float()
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    positive = (target*(1-p).square()*ce).sum()/target.sum().clamp_min(1)
    background = ((1-target)*p.square()*ce).sum()/(1-target).sum().clamp_min(1)
    dims = (1, 2, 3)
    dice = (2*(p*target).sum(dims)+1)/((p+target).sum(dims)+1)
    return .75*positive + .25*background + 1-dice.mean()


@lru_cache(maxsize=2)
def native_photo(path):
    with Image.open(path) as source:
        photo = source.convert("RGB")
    box = field_box(photo, path)
    return photo.crop(box), photo.size, box


@lru_cache(maxsize=6)
def load_eye(path, mask_path):
    photo, size, box = native_photo(path)
    image = np.asarray(photo)
    if mask_path == "-":
        return image, np.zeros(image.shape[:2], bool), 0
    with Image.open(mask_path) as source:
        if source.size != size:
            raise ValueError(f"Unregistered image/mask dimensions: {path} and {mask_path}")
        full = source.convert("L")
        mask = np.asarray(full.crop(box)) > 0
        pixels = int(np.count_nonzero(full))
    if pixels == 0 or pixels != int(mask.sum()):
        raise ValueError(f"MA mask empty or clipped by retinal crop: {path}; reviewed negatives require '-'")
    field = image.max(axis=2) > 12
    if np.any(mask & ~field):
        raise ValueError(f"MA positives fall outside the retinal field: {path}")
    return image, mask, pixels


def prepare_input(image, mode):
    if mode == "rgb":
        return image
    if mode != "green-clahe":
        raise ValueError(f"Unknown MA preprocessing: {mode}")
    import cv2
    green = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(image[..., 1].copy())
    green[image.max(axis=2) <= 12] = 0
    return np.repeat(green[..., None], 3, axis=-1)


def positions(length, patch, stride):
    return sorted(set([*range(0, length-patch+1, stride), length-patch]))


def pad_array(array, patch):
    h, w = array.shape[:2]
    pads = [(0, max(0, patch-h)), (0, max(0, patch-w))] + [(0, 0)]*(array.ndim-2)
    return np.pad(array, pads)


def patch_tensor(image):
    return tensor(Image.fromarray(np.ascontiguousarray(image)))


@torch.inference_mode()
def native_map(model, image, patch, batch, device, preprocessing="rgb", stride=None, *, observe=None):
    """Blend overlapping probabilities; retain the original cropped-image grid."""
    stride = patch*3//4 if stride is None else stride
    if not 1 <= stride <= patch:
        raise ValueError("Stride must be positive and no larger than patch")
    image = np.asarray(image)
    field = image.max(axis=2) > 12
    h, w = field.shape
    input_image = pad_array(prepare_input(image, preprocessing), patch)
    ph, pw = input_image.shape[:2]
    total = np.zeros((ph, pw), np.float32)
    weights = np.zeros_like(total)
    edge = np.maximum(np.hanning(patch), .1).astype(np.float32)
    window = edge[:, None]*edge[None, :]
    coords = [(y, x) for y in positions(ph, patch, stride) for x in positions(pw, patch, stride)]
    for start in range(0, len(coords), batch):
        part = coords[start:start+batch]
        x = torch.stack([patch_tensor(input_image[y:y+patch, x:x+patch]) for y,x in part]).to(device)
        # Use the same FP32 forward for validation, calibration and external evaluation.
        with torch.autocast(device.type, enabled=False):
            logits = model(x).float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                f"Nonfinite native MA logits in FP32 at tile {part[0]} "
                f"(tile batch {len(part)}, input {preprocessing}, patch {patch})"
            )
        if observe is not None:
            observe(part, patch)
        values = logits.sigmoid()[:, 0].cpu().numpy()
        for (y, x), score in zip(part, values):
            total[y:y+patch, x:x+patch] += window*score
            weights[y:y+patch, x:x+patch] += window
    return (total[:h, :w]/weights[:h, :w])*field


def project_map(score, size):
    """Match the existing centered square fundus geometry for downstream fusion."""
    h, w = score.shape
    side = max(h, w)
    plane = Image.new("F", (side, side))
    plane.paste(Image.fromarray(score.astype(np.float32, copy=False)), ((side-w)//2, (side-h)//2))
    return np.asarray(plane.resize((size, size), Image.Resampling.BILINEAR))


def reverse_map(score, shape):
    h, w = shape
    side = max(h, w)
    canvas = Image.fromarray(score.astype(np.float32, copy=False)).resize((side, side), Image.Resampling.BILINEAR)
    x, y = (side-w)//2, (side-h)//2
    return np.asarray(canvas.crop((x, y, x+w, y+h)))


def restore_ma(path, device):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if state.get("ma_arch") != ARCH:
        raise ValueError("Expected a native MA specialist")
    model = MAUNet()
    model.load_state_dict(state.pop("state"))
    return model.to(device).eval(), state


def infer_replacement(model, ck, photo, device, batch, path=None, perturbation=None, *, observe=None):
    # For a supplied native original, run the replacement before any fusion resampling.
    if path is not None:
        native, _, _ = native_photo(path)
        if perturbation is not None:
            from .local_blur import apply_disk
            (y, x), radius, level = perturbation
            w, h = native.size
            side = max(w, h)
            scale = side / photo.width
            center = (round((y+.5)*scale-.5)-(side-h)//2, round((x+.5)*scale-.5)-(side-w)//2)
            room = min(center[0], center[1], h-1-center[0], w-1-center[1])
            radius = min(room, max(1, round(radius*scale)))
            if radius < 1:
                raise ValueError("Paired blur is outside the native crop")
            sigma = {2:2, 5:6}[level]*scale
            blurred = native.filter(ImageFilter.GaussianBlur(sigma))
            native = apply_disk(np.asarray(native), np.asarray(blurred), center, radius)
        score = native_map(model, native, ck["patch"], batch, device, ck["preprocessing"], observe=observe)
        return project_map(score, photo.width)
    # For simulated perturbations already applied in fusion geometry, retain that geometry.
    return native_map(model, photo, ck["patch"], batch, device, ck["preprocessing"], observe=observe)
