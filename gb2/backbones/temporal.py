"""Temporal pooling of per-date feature maps."""
from __future__ import annotations

import torch
from torch import nn


class TemporalAttentionPool(nn.Module):
    """Pixel-wise attention over the time axis of (B, T, C, H, W) features.

    A 1x1 projection scores every date at every location; the scores are softmaxed over time
    and used to average the dates. The scorer is zero-initialised, so training starts from the
    plain temporal mean (the GEO-Bench-2 baseline) and departs from it only where it helps.
    A learned per-date embedding (up to ``max_len`` dates) lets the scorer use acquisition order.
    """

    def __init__(self, channels: int, max_len: int = 64, hidden: int = 128) -> None:
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(max_len, channels))
        self.norm = nn.GroupNorm(1, channels)
        self.score = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1)
        )
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        z = x + self.pos[:t].view(1, t, c, 1, 1)
        logits = self.score(self.norm(z.flatten(0, 1))).view(b, t, 1, h, w)
        return (x * logits.softmax(dim=1)).sum(dim=1)
