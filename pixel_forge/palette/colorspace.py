# SPDX-License-Identifier: Apache-2.0
"""Colour spaces and distances. Every function takes and returns float arrays shaped (..., 3).

Distances are swappable because "which colour is closest" is a taste question:

- `rgb`      plain Euclidean sRGB — fast, the classic median-cut answer, over-weights blue.
- `weighted` PerfectPixel Studio's channel weights, 2ΔR² + 4ΔG² + 3ΔB²
             (internal/sprite/quantize.go at a1385cc). The quantizers split and average in the
             space scaled by √(2, 4, 3), where plain Euclidean distance is this distance.
- `redmean`  the "redmean" low-cost approximation: red/blue weights move with the mean red level.
- `oklab`    Euclidean OKLab (Björn Ottosson, 2020) — the default; distances read as ΔE and the
             quality thresholds are expressed in it.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

DISTANCES = ("oklab", "weighted", "rgb", "redmean")

# PerfectPixel Studio's weighted distance: 2ΔR² + 4ΔG² + 3ΔB².
PP_WEIGHTS = np.array([2.0, 4.0, 3.0])
_PP_SCALE = np.sqrt(PP_WEIGHTS)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return c * 255.0


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M2_INV = np.linalg.inv(_M2)
_M1_INV = np.linalg.inv(_M1)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    lms = srgb_to_linear(rgb) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    lms = (np.asarray(lab, dtype=np.float64) @ _M2_INV.T) ** 3
    return linear_to_srgb(lms @ _M1_INV.T)


def to_space(rgb: np.ndarray, distance: str) -> np.ndarray:
    """Coordinates a quantizer averages and splits in for the given distance."""
    if distance == "oklab":
        return srgb_to_oklab(rgb)
    if distance == "weighted":
        return np.asarray(rgb, dtype=np.float64) * _PP_SCALE
    return np.asarray(rgb, dtype=np.float64)


def from_space(values: np.ndarray, distance: str) -> np.ndarray:
    if distance == "oklab":
        return oklab_to_srgb(values)
    if distance == "weighted":
        return np.asarray(values, dtype=np.float64) / _PP_SCALE
    return np.asarray(values, dtype=np.float64)


def _redmean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    rmean = (a[..., 0] + b[..., 0]) / 2.0
    d = a - b
    return np.sqrt((2 + rmean / 256) * d[..., 0] ** 2 + 4 * d[..., 1] ** 2 + (2 + (255 - rmean) / 256) * d[..., 2] ** 2)


def pairwise(distance: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """f(colors (N,3) sRGB, palette (K,3) sRGB) -> (N, K) distances."""
    if distance not in DISTANCES:
        raise ValueError(f"unknown colour distance {distance!r}; choose from {', '.join(DISTANCES)}")

    def oklab(colors: np.ndarray, palette: np.ndarray) -> np.ndarray:
        a, b = srgb_to_oklab(colors), srgb_to_oklab(palette)
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))

    def rgb(colors: np.ndarray, palette: np.ndarray) -> np.ndarray:
        a, b = np.asarray(colors, np.float64), np.asarray(palette, np.float64)
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))

    def weighted(colors: np.ndarray, palette: np.ndarray) -> np.ndarray:
        a, b = np.asarray(colors, np.float64), np.asarray(palette, np.float64)
        return np.sqrt((((a[:, None, :] - b[None, :, :]) ** 2) * PP_WEIGHTS).sum(-1))

    def redmean(colors: np.ndarray, palette: np.ndarray) -> np.ndarray:
        return _redmean(np.asarray(colors)[:, None, :], np.asarray(palette)[None, :, :])

    return {"oklab": oklab, "rgb": rgb, "weighted": weighted, "redmean": redmean}[distance]


def delta_e(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """OKLab ΔE between matching sRGB colours (same shape in, shape[:-1] out)."""
    return np.sqrt(((srgb_to_oklab(a) - srgb_to_oklab(b)) ** 2).sum(-1))
