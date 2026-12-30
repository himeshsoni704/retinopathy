"""One biomarker network with registered segmentation and grading features."""
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = ("ma", "haemorrhage", "hard_exudate", "soft_exudate", "vessel")
BRANCH_WIDTH = 16
EMBEDDING_DIM = 2 * len(CHANNELS) * BRANCH_WIDTH


def block(cin, cout, kernel=3, stride=1, dilation=1):
    if isinstance(kernel, int):
        kernel = (kernel, kernel)
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride=stride,
                  padding=tuple(dilation*(k//2) for k in kernel), dilation=dilation, bias=False),
        nn.GroupNorm(4, cout), nn.SiLU(),
    )


class SharedBiomarker(nn.Module):
    """MA is computed exclusively from green. Four other heads share an RGB trunk."""
    def __init__(self):
        super().__init__()
        self.green_detail = nn.Sequential(block(1, 12), block(12, BRANCH_WIDTH))
        self.green_context = nn.Sequential(block(BRANCH_WIDTH, BRANCH_WIDTH, stride=2),
                                           block(BRANCH_WIDTH, BRANCH_WIDTH, dilation=2))
        self.green_merge = block(2 * BRANCH_WIDTH, BRANCH_WIDTH, kernel=1)
        self.rgb_shallow = block(3, 24, stride=2)
        self.rgb_deep = nn.Sequential(block(24, 32, stride=2), block(32, 32, dilation=2),
                                      block(32, 32, dilation=3))
        self.decoder = block(56, 32, kernel=1)
        self.red_context = nn.Sequential(block(32, 24, dilation=2), block(24, BRANCH_WIDTH))
        self.bright_small = block(32, 12)
        self.bright_large = block(32, 12, dilation=3)
        self.hard = block(24, BRANCH_WIDTH, kernel=1)
        self.soft = block(24, BRANCH_WIDTH, dilation=2)
        self.vessel_h = block(32, 8, kernel=(1, 7))
        self.vessel_v = block(32, 8, kernel=(7, 1))
        self.vessel = block(16, BRANCH_WIDTH)
        self.mask_heads = nn.ModuleList(nn.Conv2d(BRANCH_WIDTH, 1, 1) for _ in CHANNELS)

    @staticmethod
    def align(x, shape):
        return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)

    def forward(self, rgb, green=None, *, masks=True):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("Expected NCHW RGB patches")
        if green is None:
            green = rgb[:, 1:2]
        if green.shape != rgb[:, 1:2].shape:
            raise ValueError("Green input must be single-channel and registered to RGB")
        detail = self.green_detail(green)
        green_features = self.green_merge(torch.cat(
            (detail, self.align(self.green_context(detail), detail.shape[-2:])), dim=1))
        shallow = self.rgb_shallow(rgb)
        deep = self.align(self.rgb_deep(shallow), shallow.shape[-2:])
        shared = self.decoder(torch.cat((shallow, deep), dim=1))
        bright = torch.cat((self.bright_small(shared), self.bright_large(shared)), dim=1)
        vessel = self.vessel(torch.cat((self.vessel_h(shared), self.vessel_v(shared)), dim=1))
        branches = (green_features, self.red_context(shared), self.hard(bright), self.soft(bright), vessel)
        # Concatenate aligned latent feature maps before pooling or segmentation output heads.
        latent = torch.cat((self.align(green_features, shared.shape[-2:]), *branches[1:]), dim=1)
        logits = (torch.cat([self.align(head(values), rgb.shape[-2:])
                             for head, values in zip(self.mask_heads, branches, strict=True)], dim=1)
                  if masks else None)
        return latent, logits


class GradingHead(nn.Module):
    """Three hidden fully connected layers and a grader-style output layer."""
    def __init__(self, inputs):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.2),
                                    nn.Linear(128, 64), nn.GELU(), nn.Dropout(.2),
                                    nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 6))

    def forward(self, features):
        scores = self.layers(features)
        return scores[:, :5], scores[:, 5]


def segmentation_loss(logits, targets, known):
    if not known.any():
        raise ValueError("Segmentation batch has no known masks")
    logits = logits.float()
    use = known[..., None, None].to(logits.dtype)
    probabilities = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    dims = (0, 2, 3)
    positive, negative = use*targets, use*(1-targets)
    fg = (positive * (1-probabilities).square() * ce).sum(dims) / positive.sum(dims).clamp_min(1)
    bg = (negative * probabilities.square() * ce).sum(dims) / negative.sum(dims).clamp_min(1)
    dice = (2*(positive * probabilities).sum(dims)+1) / ((use*(probabilities + targets)).sum(dims)+1)
    return (.75*fg + .25*bg + 1-dice)[known.any(0)].mean()
