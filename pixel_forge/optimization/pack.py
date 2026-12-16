# SPDX-License-Identifier: Apache-2.0
"""Texture atlas packing: MaxRects, best-short-side-fit, smallest atlas wins.

Widths are tried from the narrowest that holds the widest sprite up to `max_size`; each try packs
the sprites tallest-first and the atlas with the smallest area (then the squarest) is kept.
`power_of_two` rounds both sides up for platforms that still want POT textures; `padding` keeps
transparent pixels between regions so linear filtering and mip levels do not bleed neighbours.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int


@dataclass
class Packing:
    width: int
    height: int
    rects: list[Rect | None]  # per input sprite; None for an empty sprite

    @property
    def area(self) -> int:
        return self.width * self.height


def _next_pot(v: int) -> int:
    return 1 << max(0, (v - 1).bit_length())


class _MaxRects:
    def __init__(self, width: int, height: int):
        self.free = [Rect(0, 0, width, height)]

    def insert(self, w: int, h: int) -> Rect | None:
        best, best_short, best_long = None, None, None
        for f in self.free:
            if w <= f.w and h <= f.h:
                short, long_ = min(f.w - w, f.h - h), max(f.w - w, f.h - h)
                if best is None or (short, long_) < (best_short, best_long):
                    best, best_short, best_long = Rect(f.x, f.y, w, h), short, long_
        if best is None:
            return None
        self._split(best)
        return best

    def _split(self, used: Rect) -> None:
        out = []
        for f in self.free:
            if used.x >= f.x + f.w or used.x + used.w <= f.x or used.y >= f.y + f.h or used.y + used.h <= f.y:
                out.append(f)
                continue
            if used.x > f.x:
                out.append(Rect(f.x, f.y, used.x - f.x, f.h))
            if used.x + used.w < f.x + f.w:
                out.append(Rect(used.x + used.w, f.y, f.x + f.w - used.x - used.w, f.h))
            if used.y > f.y:
                out.append(Rect(f.x, f.y, f.w, used.y - f.y))
            if used.y + used.h < f.y + f.h:
                out.append(Rect(f.x, used.y + used.h, f.w, f.y + f.h - used.y - used.h))
        self.free = [a for i, a in enumerate(out)
                     if not any(j != i and a.x >= b.x and a.y >= b.y and a.x + a.w <= b.x + b.w
                                and a.y + a.h <= b.y + b.h and (a != b or j < i) for j, b in enumerate(out))]


def pack(sizes: list[tuple[int, int]], padding: int = 1, max_size: int = 4096,
         power_of_two: bool = False) -> Packing:
    items = [(i, w + padding, h + padding) for i, (w, h) in enumerate(sizes) if w > 0 and h > 0]
    if not items:
        return Packing(1, 1, [None] * len(sizes))
    order = sorted(items, key=lambda t: (-t[2], -t[1], t[0]))
    total = sum(w * h for _, w, h in items)
    min_w = max(w for _, w, _ in items)
    best: Packing | None = None
    widths = sorted({min(max_size, max(min_w, int(np.sqrt(total) * f))) for f in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0)}
                    | {min_w, min(max_size, max(min_w, sum(w for _, w, _ in items)))})
    for width in widths:
        if power_of_two:
            width = _next_pot(width)
        packer = _MaxRects(width, max_size + padding)
        rects: list[Rect | None] = [None] * len(sizes)
        ok = True
        for i, w, h in order:
            r = packer.insert(w, h)
            if r is None:
                ok = False
                break
            rects[i] = Rect(r.x, r.y, w - padding, h - padding)
        if not ok:
            continue
        used_w = max(r.x + r.w for r in rects if r) + 0
        used_h = max(r.y + r.h for r in rects if r) + 0
        if power_of_two:
            used_w, used_h = _next_pot(used_w), _next_pot(used_h)
        if used_h > max_size or used_w > max_size:
            continue
        candidate = Packing(used_w, used_h, rects)
        if best is None or (candidate.area, abs(used_w - used_h)) < (best.area, abs(best.width - best.height)):
            best = candidate
    if best is None:
        raise ValueError(f"sprites do not fit one {max_size}x{max_size} atlas; raise max_size or split the set")
    return best


def compose(images: list[np.ndarray], packing: Packing, channels: int = 4) -> np.ndarray:
    shape = (packing.height, packing.width) + ((channels,) if channels > 1 else ())
    atlas = np.zeros(shape, dtype=np.uint8)
    for image, rect in zip(images, packing.rects):
        if rect is not None:
            atlas[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w] = image
    return atlas
