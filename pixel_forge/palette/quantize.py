# SPDX-License-Identifier: Apache-2.0
"""Shared-palette construction with swappable selection and mapping.

sprite-gen and PerfectPixel both build their palette by median cut; rather than a third copy, the
pieces are separate and replaceable:

- **selection** (`QUANTIZERS`): `median-cut` (population-weighted, split at the weighted median of
  the widest axis, in the distance's own space), `kmeans` (median cut refined by weighted Lloyd
  iterations), and `exact` (the set's own colours, when they already fit).
- **mapping** (`map_to_palette`): nearest palette entry under any `colorspace.DISTANCES` metric.
- **protection**: colours named by the user, plus colours the plain palette would lose (a 3-pixel
  eye highlight never wins a population vote), keep their own slot.

The palette is built once over every frame of every animation, so a colour never flickers
between frames because one frame's batch voted differently.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .colorspace import from_space, pairwise, srgb_to_oklab, to_space

ALPHA_CUTOFF = 128
# An 8-bit index texture holds 256 values and index 0 is transparent, so 255 opaque colours fit.
MAX_INDEXED = 255

# Importance detection defaults (OKLab ΔE). 0.08 is a clearly visible hue/lightness change.
PROTECT_ERROR = 0.08
PROTECT_MAX_FRACTION = 0.125


@dataclass
class ColorStats:
    colors: np.ndarray  # (N, 3) uint8 unique opaque colours
    counts: np.ndarray  # (N,) pixel counts
    total: int

    @property
    def unique(self) -> int:
        return int(self.colors.shape[0])


def color_stats(frames: list[np.ndarray], alpha_cutoff: int = ALPHA_CUTOFF) -> ColorStats:
    chunks = [f[f[..., 3] >= alpha_cutoff][:, :3] for f in frames]
    pixels = np.concatenate(chunks) if chunks else np.zeros((0, 3), np.uint8)
    if pixels.size == 0:
        return ColorStats(np.zeros((0, 3), np.uint8), np.zeros(0, np.int64), 0)
    packed = (pixels[:, 0].astype(np.uint32) << 16) | (pixels[:, 1].astype(np.uint32) << 8) | pixels[:, 2]
    keys, counts = np.unique(packed, return_counts=True)
    colors = np.stack([(keys >> 16) & 255, (keys >> 8) & 255, keys & 255], axis=1).astype(np.uint8)
    return ColorStats(colors, counts.astype(np.int64), int(pixels.shape[0]))


# ----------------------------------------------------------------------------- selection

def _weighted_median_split(values: np.ndarray, weights: np.ndarray) -> int:
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[order])
    cut = int(np.searchsorted(cum, cum[-1] / 2.0))
    return min(max(cut + 1, 1), len(order) - 1), order


def median_cut(colors: np.ndarray, counts: np.ndarray, size: int, distance: str = "oklab") -> np.ndarray:
    points = to_space(colors, distance)
    boxes = [np.arange(len(colors))]
    while len(boxes) < size:
        best, best_score = -1, 0.0
        for i, idx in enumerate(boxes):
            if len(idx) < 2:
                continue
            spread = points[idx].max(0) - points[idx].min(0)
            # Widest box first, weighted by the population it represents (sqrt keeps rare
            # but far-apart colours from being starved by one huge flat region).
            score = float(spread.max()) * float(np.sqrt(counts[idx].sum()))
            if score > best_score:
                best, best_score = i, score
        if best < 0:
            break
        idx = boxes.pop(best)
        axis = int(np.argmax(points[idx].max(0) - points[idx].min(0)))
        cut, order = _weighted_median_split(points[idx, axis], counts[idx].astype(np.float64))
        boxes += [idx[order[:cut]], idx[order[cut:]]]
    reps = [np.average(points[idx], axis=0, weights=counts[idx]) for idx in boxes if len(idx)]
    return _to_u8(from_space(np.array(reps), distance))


def kmeans(colors: np.ndarray, counts: np.ndarray, size: int, distance: str = "oklab",
           iterations: int = 12) -> np.ndarray:
    palette = median_cut(colors, counts, size, distance)
    points = to_space(colors, distance)
    centers = to_space(palette, distance)
    weights = counts.astype(np.float64)
    for _ in range(iterations):
        d = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        label = d.argmin(1)
        moved = False
        for k in range(len(centers)):
            mask = label == k
            if mask.any():
                new = np.average(points[mask], axis=0, weights=weights[mask])
                if not np.allclose(new, centers[k]):
                    centers[k], moved = new, True
        if not moved:
            break
    return _to_u8(from_space(centers, distance))


def exact(colors: np.ndarray, counts: np.ndarray, size: int, distance: str = "oklab") -> np.ndarray:
    if len(colors) > size:
        raise ValueError(f"{len(colors)} colours do not fit an exact palette of {size}")
    return colors.copy()


Quantizer = Callable[[np.ndarray, np.ndarray, int, str], np.ndarray]
QUANTIZERS: dict[str, Quantizer] = {"median-cut": median_cut, "kmeans": kmeans, "exact": exact}


def _to_u8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _dedupe_rows(palette: np.ndarray) -> np.ndarray:
    _, first = np.unique(palette, axis=0, return_index=True)
    return palette[np.sort(first)]


# ----------------------------------------------------------------------------- mapping

def nearest_index(colors: np.ndarray, palette: np.ndarray, distance: str = "oklab", chunk: int = 4096) -> np.ndarray:
    fn = pairwise(distance)
    out = np.empty(len(colors), dtype=np.int64)
    for start in range(0, len(colors), chunk):
        out[start:start + chunk] = fn(colors[start:start + chunk], palette).argmin(1)
    return out


# ----------------------------------------------------------------------------- protection

def lost_colors(stats: ColorStats, palette: np.ndarray, distance: str, threshold: float = PROTECT_ERROR,
                min_pixels: int = 2, limit: int = 8) -> np.ndarray:
    """Colours the palette maps more than `threshold` ΔE away, grouped, most distinct group first."""
    if stats.unique == 0 or len(palette) == 0:
        return np.zeros((0, 3), np.uint8)
    idx = nearest_index(stats.colors, palette, distance)
    err = np.sqrt(((srgb_to_oklab(stats.colors) - srgb_to_oklab(palette[idx])) ** 2).sum(-1))
    bad = np.nonzero(err > threshold)[0]
    if bad.size == 0:
        return np.zeros((0, 3), np.uint8)
    lab = srgb_to_oklab(stats.colors[bad])
    groups: list[list[int]] = []
    for i in np.argsort(-stats.counts[bad] * err[bad]):
        for g in groups:
            if np.sqrt(((lab[g[0]] - lab[i]) ** 2).sum()) < threshold / 2:
                g.append(i)
                break
        else:
            groups.append([i])
    # Most distinct first: a big region the palette blurred a little gets slots by population
    # anyway; what protection is for is the small detail that is far from everything.
    picked = []
    for g in sorted(groups, key=lambda g: (-float(err[bad][g].max()), -int(stats.counts[bad][g].sum()))):
        if stats.counts[bad][g].sum() < min_pixels:
            continue
        members = bad[g]
        picked.append(stats.colors[members[np.argmax(stats.counts[members])]])
        if len(picked) >= limit:
            break
    return np.array(picked, dtype=np.uint8).reshape(-1, 3)


@dataclass
class Palette:
    colors: np.ndarray  # (K, 3) uint8
    algorithm: str
    distance: str
    protected: list[tuple[int, int, int]] = field(default_factory=list)
    lossless: bool = False

    def __len__(self) -> int:
        return int(self.colors.shape[0])

    def to_dict(self) -> dict:
        return {
            "size": len(self),
            "algorithm": self.algorithm,
            "distance": self.distance,
            "lossless": self.lossless,
            "protected": ["#%02X%02X%02X" % tuple(int(v) for v in c) for c in self.protected],
            "colors": ["#%02X%02X%02X" % tuple(int(v) for v in c) for c in self.colors],
        }


def build_palette(stats: ColorStats, size: int, algorithm: str = "median-cut", distance: str = "oklab",
                  protect: list[tuple[int, int, int]] | None = None, auto_protect: bool = True,
                  protect_error: float = PROTECT_ERROR) -> Palette:
    if size < 1 or size > MAX_INDEXED:
        raise ValueError(f"palette size must be 1..{MAX_INDEXED}, got {size}")
    if algorithm not in QUANTIZERS:
        raise ValueError(f"unknown palette algorithm {algorithm!r}; choose from {', '.join(QUANTIZERS)}")
    if stats.unique == 0:
        return Palette(np.zeros((0, 3), np.uint8), algorithm, distance, lossless=True)
    if stats.unique <= size:
        return Palette(stats.colors.copy(), "exact", distance, lossless=True)

    fixed = np.array(protect or [], dtype=np.uint8).reshape(-1, 3)
    quantize = QUANTIZERS[algorithm]

    def assemble(fixed_colors: np.ndarray) -> np.ndarray:
        slots = max(1, size - len(fixed_colors))
        base = quantize(stats.colors, stats.counts, slots, distance)
        return _dedupe_rows(np.concatenate([fixed_colors, base]))[:size]

    palette = assemble(fixed)
    if auto_protect:
        budget = max(1, int(size * PROTECT_MAX_FRACTION))
        extra = lost_colors(stats, palette, distance, protect_error, limit=budget)
        if len(extra):
            fixed = _dedupe_rows(np.concatenate([fixed, extra]))
            palette = assemble(fixed)
    return Palette(palette, algorithm, distance, protected=[tuple(int(v) for v in c) for c in fixed])


def quantize_frames(frames: list[np.ndarray], palette: Palette,
                    alpha_cutoff: int = ALPHA_CUTOFF) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(RGBA frames on the palette with binary alpha, index frames where 0 = transparent, i+1 = palette[i])."""
    stats = color_stats(frames, alpha_cutoff)
    lut_index = nearest_index(stats.colors, palette.colors, palette.distance) if stats.unique and len(palette) else None
    keys = ((stats.colors[:, 0].astype(np.uint32) << 16) | (stats.colors[:, 1].astype(np.uint32) << 8)
            | stats.colors[:, 2]) if stats.unique else np.zeros(0, np.uint32)
    rgba_out, index_out = [], []
    for frame in frames:
        opaque = frame[..., 3] >= alpha_cutoff
        index = np.zeros(frame.shape[:2], dtype=np.uint8)
        rgba = np.zeros_like(frame)
        if opaque.any():
            px = frame[opaque][:, :3]
            packed = (px[:, 0].astype(np.uint32) << 16) | (px[:, 1].astype(np.uint32) << 8) | px[:, 2]
            pal_idx = lut_index[np.searchsorted(keys, packed)]
            index[opaque] = (pal_idx + 1).astype(np.uint8)
            rgba[opaque, :3] = palette.colors[pal_idx]
            rgba[opaque, 3] = 255
        rgba_out.append(rgba)
        index_out.append(index)
    return rgba_out, index_out


def binarize_alpha(frames: list[np.ndarray], alpha_cutoff: int = ALPHA_CUTOFF) -> list[np.ndarray]:
    out = []
    for frame in frames:
        f = frame.copy()
        opaque = f[..., 3] >= alpha_cutoff
        f[opaque, 3] = 255
        f[~opaque] = 0
        out.append(f)
    return out
