"""Spectral utilities: band wavelengths and wavelength-aware inflation of an RGB stem.

A network pretrained on RGB has a first convolution with three input kernels. To feed it an
arbitrary set of bands we build one kernel per band from those three:

* a visible band gets a soft mix of the R/G/B kernels weighted by spectral proximity, so a
  true-colour subset of the input reproduces the pretrained response;
* any other band (NIR, SWIR, SAR, elevation) starts from the mean RGB kernel, i.e. the
  pretrained luminance filter bank, which already encodes edges and texture;
* the whole stem is rescaled so the expected activation magnitude matches RGB pretraining.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch

# centre wavelengths in micrometres of the kernels of an ImageNet stem (channel order R, G, B)
RGB_WAVELENGTHS = (0.665, 0.560, 0.490)
VISIBLE_RANGE = (0.40, 0.72)

# Sentinel-2 / HLS / Landsat style band names -> wavelength (um). None = non-optical.
BAND_WAVELENGTHS: dict[str, float | None] = {
    "B01": 0.443, "B02": 0.490, "B03": 0.560, "B04": 0.665, "B05": 0.705, "B06": 0.740,
    "B07": 0.783, "B08": 0.842, "B8A": 0.865, "B09": 0.945, "B10": 1.375, "B11": 1.610,
    "B12": 2.190,
    "red": 0.665, "green": 0.560, "blue": 0.490, "nir": 0.842, "r": 0.665, "g": 0.560, "b": 0.490,
    "VV": None, "VH": None, "HH": None, "HV": None, "dem": None, "elevation": None, "slope": None,
    "gray": None,
}


def band_wavelengths(bands: Sequence[str | float | None]) -> list[float | None]:
    """Resolve band names (or explicit wavelengths) to wavelengths; unknown names -> None."""
    out: list[float | None] = []
    for b in bands:
        if b is None or isinstance(b, (int, float)):
            out.append(None if b is None else float(b))
        else:
            out.append(BAND_WAVELENGTHS.get(b, BAND_WAVELENGTHS.get(b.lower())))
    return out


def rgb_mixing_weights(wavelength: float | None, sigma: float = 0.02) -> torch.Tensor:
    """Weights over the (R, G, B) pretrained kernels for one input band. Sums to 1."""
    if wavelength is None or not (VISIBLE_RANGE[0] <= wavelength <= VISIBLE_RANGE[1]):
        return torch.full((3,), 1.0 / 3.0)
    w = torch.tensor([math.exp(-0.5 * ((wavelength - c) / sigma) ** 2) for c in RGB_WAVELENGTHS])
    return w / w.sum()


def inflate_stem_weight(
    rgb_weight: torch.Tensor, wavelengths: Sequence[float | None], mode: str = "wavelength"
) -> torch.Tensor:
    """Build an (O, N, k, k) stem weight for N bands from an (O, 3, k, k) RGB stem weight.

    mode:
      "wavelength": spectral mixing described in the module docstring (default).
      "zero":       visible bands as in "wavelength", every other band starts at zero, so the
                    network is exactly the RGB-pretrained function at initialisation.
      "cyclic":     timm's default (repeat RGB kernels cyclically); kept as a baseline.
      "hybrid":     visible bands as in "wavelength"; every other band takes one of the three
                    RGB kernels in turn. Experiment 1 showed that giving the extra bands distinct
                    full kernels (cyclic) beats giving them all the same mean kernel, so this
                    keeps that diversity without mis-assigning the true-colour bands.
    """
    n = len(wavelengths)
    if mode == "cyclic":
        reps = math.ceil(n / 3)
        return rgb_weight.repeat(1, reps, 1, 1)[:, :n] * (3.0 / n)

    mix = torch.stack([rgb_mixing_weights(w) for w in wavelengths]).to(rgb_weight)  # (N, 3)
    visible = torch.tensor(
        [w is not None and VISIBLE_RANGE[0] <= w <= VISIBLE_RANGE[1] for w in wavelengths]
    )
    weight = torch.einsum("nc,ockl->onkl", mix, rgb_weight)
    if mode == "zero":
        weight[:, ~visible] = 0.0
        n_active = max(int(visible.sum()), 1)
        return weight * (3.0 / n_active) if n_active else weight
    if mode == "hybrid":
        other = (~visible).nonzero().flatten().tolist()
        for j, idx in enumerate(other):
            weight[:, idx] = rgb_weight[:, j % 3]
        return weight * (3.0 / n)
    if mode != "wavelength":
        raise ValueError(f"unknown stem inflation mode {mode!r}")
    return weight * (3.0 / n)
