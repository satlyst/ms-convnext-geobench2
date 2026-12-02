"""MS-ConvNeXt: a hierarchical natural-image backbone adapted to any band set and any number of dates.

ConvNeXt pretrained on ImageNet-22k is the strongest all-round backbone on the GEO-Bench-2
leaderboard, but it is fed RGB only and its per-date features are averaged. This wrapper keeps
the pretrained network intact and changes only how data enters and leaves it:

* the stem is inflated to all input bands with a wavelength-aware initialisation
  (:mod:`gb2.backbones.spectral`);
* multi-temporal inputs (B, T, C, H, W) are encoded date by date and fused at every pyramid
  level with :class:`gb2.backbones.temporal.TemporalAttentionPool`.

It returns the usual list of four feature maps (strides 4, 8, 16, 32), so every GEO-Bench-2
decoder (linear, UNet, Faster/Mask R-CNN FPN) can be used unchanged.
"""
from __future__ import annotations

from collections.abc import Sequence

import timm
import torch
from torch import nn

from terratorch.registry import TERRATORCH_BACKBONE_REGISTRY

from .spectral import band_wavelengths, inflate_stem_weight
from .temporal import TemporalAttentionPool


class MSConvNeXt(nn.Module):
    def __init__(
        self,
        model_name: str = "convnext_large.fb_in22k",
        bands: Sequence[str | float | None] = ("red", "green", "blue"),
        pretrained: bool = True,
        stem_init: str = "wavelength",
        temporal: bool = False,
        drop_path_rate: float = 0.0,
        out_indices: Sequence[int] = (0, 1, 2, 3),
        final_norm: bool = False,
    ) -> None:
        super().__init__()
        self.bands = list(bands)
        self.net = timm.create_model(
            model_name, pretrained=pretrained, features_only=True, in_chans=3,
            out_indices=tuple(out_indices), drop_path_rate=drop_path_rate,
        )
        self._inflate_stem(stem_init)
        self.out_channels = list(self.net.feature_info.channels())
        self.temporal_pools = (
            nn.ModuleList(TemporalAttentionPool(c) for c in self.out_channels) if temporal else None
        )
        # ConvNeXt applies a pretrained LayerNorm to its final features before the classifier.
        # ``features_only`` drops it, which leaves a linear head on unnormalised features, so
        # classification restores it with its pretrained weights: the last feature map is
        # returned pooled and normalised as (B, C, 1, 1), exactly the pretrained pre-logits.
        self.final_norm = self._pretrained_head_norm(model_name, pretrained) if final_norm else None

    @staticmethod
    def _pretrained_head_norm(model_name: str, pretrained: bool) -> nn.Module:
        full = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        norm = full.head.norm
        del full
        return norm

    def _inflate_stem(self, mode: str) -> None:
        stem = next(m for m in self.net.modules() if isinstance(m, nn.Conv2d))
        if stem.in_channels != 3:
            raise RuntimeError("expected an RGB stem")
        weight = inflate_stem_weight(stem.weight.data, band_wavelengths(self.bands), mode)
        stem.in_channels = weight.shape[1]
        stem.weight = nn.Parameter(weight.contiguous())

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.ndim == 4:
            feats = list(self.net(x))
            if self.final_norm is not None:
                feats[-1] = self.final_norm(feats[-1].mean((-2, -1), keepdim=True))  # pool, then norm, as pretrained
            return feats
        b, t = x.shape[:2]  # (B, T, C, H, W)
        feats = self.net(x.flatten(0, 1))
        feats = [f.view(b, t, *f.shape[1:]) for f in feats]
        if self.temporal_pools is None:
            feats = [f.mean(dim=1) for f in feats]
        else:
            feats = [pool(f) for pool, f in zip(self.temporal_pools, feats)]
        if self.final_norm is not None:
            feats[-1] = self.final_norm(feats[-1].mean((-2, -1), keepdim=True))  # pool, then norm, as pretrained
        return feats


@TERRATORCH_BACKBONE_REGISTRY.register
def gb2_ms_convnext(**kwargs) -> MSConvNeXt:
    return MSConvNeXt(**kwargs)
