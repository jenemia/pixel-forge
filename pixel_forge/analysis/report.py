# SPDX-License-Identifier: Apache-2.0
"""`pixel-forge analyze`: what a sprite set costs today and where the waste is."""
from __future__ import annotations

import numpy as np

from ..compression.formats import get_format
from ..compression.tiles import sparse_tiles
from ..core import SpriteSet
from ..optimization.frames import dedupe, foot_pivot, trim
from ..palette.quantize import color_stats
from .grid import detect_native_grid


def analyze(sprite_set: SpriteSet, tile: int = 8, allow_measured: bool = True) -> dict:
    sprite_set.validate()
    frames = sprite_set.all_frames()
    width, height = sprite_set.canvas
    rgba8 = get_format("rgba8")
    grid = detect_native_grid(frames, allow_measured=allow_measured)
    stats = color_stats(frames)
    alpha = np.stack([f[..., 3] for f in frames])
    opaque = int((alpha >= 128).sum())
    semi = int(((alpha > 0) & (alpha < 255)).sum())
    trimmed = {a.name: [trim(f) for f in a.frames] for a in sprite_set.animations}
    dd = dedupe(trimmed)
    trimmed_area = sum(u.size[0] * u.size[1] for u in dd.unique)
    empty_tiles = total_tiles = 0
    for f in frames:
        sp = sparse_tiles((f[..., 3] > 0).astype(np.uint8), tile)
        empty_tiles += sp.empty
        total_tiles += sp.grid[0] * sp.grid[1]
    canvas_px = width * height * len(frames)
    return {
        "kind": "pixel-forge-analysis",
        "sprite_set": sprite_set.name,
        "canvas": [width, height],
        "animations": {a.name: {"frames": len(a.frames), "fps": a.fps, "loop": a.loop} for a in sprite_set.animations},
        "frames": len(frames),
        "memory": {
            "baseline_rgba8_bytes": len(frames) * rgba8.texture_bytes(width, height),
            "trimmed_unique_rgba8_bytes": trimmed_area * 4,
        },
        "native_grid": grid.to_dict(),
        "colors": {"unique": stats.unique, "opaque_pixels": stats.total},
        "alpha": {
            "coverage": round(opaque / canvas_px, 6) if canvas_px else 0.0,
            "semi_transparent_pixels": semi,
            "semi_transparent_share": round(semi / max(1, int((alpha > 0).sum())), 6),
        },
        "frames_detail": {
            "unique": len(dd.unique),
            "duplicates": dd.duplicates,
            "trimmed_area_share": round(trimmed_area / max(1, width * height * len(dd.unique)), 6),
        },
        "tiles": {"tile": tile, "empty_share": round(empty_tiles / max(1, total_tiles), 6)},
        "pivot": [round(v, 3) for v in (sprite_set.pivot or foot_pivot(frames))],
    }
