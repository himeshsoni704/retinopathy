"""Matched ResNet-34 U-Net variants with independent dense lesion outputs."""
import torch
from torch import nn
from torch.nn import functional as F

from .ma_native import MAUNet
from .shared_biomarker import CHANNELS, SharedBiomarker, block

ARCHITECTURES = ("shared", "unet_plain", "unet_scse", "unet_gated")


class BiomarkerUNet(nn.Module):
    def __init__(self, attention="plain", pretrained=False, detail=True):
        super().__init__()
        self.architecture = "unet_" + attention
        self.backbone = MAUNet(pretrained=pretrained, attention=attention, detail=detail)
        self.backbone.out = nn.Identity()
        self.green_detail = block(1, 8)
        self.project = block(32, 80, kernel=1)
        self.mask_heads = nn.ModuleList(nn.Conv2d(16, 1, 1) for _ in CHANNELS)
        self.detail_enabled = detail
        self.register_buffer("rgb_mean",torch.tensor([.485,.456,.406])[None,:,None,None],persistent=False)
        self.register_buffer("rgb_std",torch.tensor([.229,.224,.225])[None,:,None,None],persistent=False)

    def forward(self, rgb, green=None, *, masks=True):
        if green is None:
            green = rgb[:, 1:2]
        if rgb.ndim != 4 or rgb.shape[1] != 3 or green.shape != rgb[:, 1:2].shape:
            raise ValueError("Expected registered RGB and green NCHW inputs")
        g = self.green_detail(green)
        if not self.detail_enabled:
            g = torch.zeros_like(g)
        dense = self.project(torch.cat((self.backbone.forward_features((rgb-self.rgb_mean)/self.rgb_std), g), dim=1))
        logits = (torch.cat([head(part) for head, part in zip(self.mask_heads, dense.split(16,1))],1)
                  if masks else None)
        return F.avg_pool2d(dense, 2), logits


def build_segmenter(architecture="shared", pretrained=False, detail=True):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unsupported segmenter {architecture}")
    if architecture == "shared":
        if not detail:
            raise ValueError("Detail ablation applies to U-Net variants only")
        model = SharedBiomarker()
        model.architecture = "shared"
        model.detail_enabled = True
        return model
    return BiomarkerUNet(architecture.removeprefix("unet_"), pretrained, detail)
