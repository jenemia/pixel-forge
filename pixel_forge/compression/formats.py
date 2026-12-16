# SPDX-License-Identifier: Apache-2.0
"""GPU texture formats and their resident memory, in bytes.

These are the sizes a texture occupies in GPU memory once uploaded (no file compression):

- `rgba8`            4 B/px.
- `rgba4444`         2 B/px (banding on gradients, fine on flat pixel art with ≤16 levels/channel).
- `indexed`          an R8 palette-index texture (1 B/px) plus a 256x1 RGBA8 palette LUT the
                     fragment shader looks the colour up in (index 0 = transparent).
- `sparse_indexed`   the index texture cut into tiles; fully transparent tiles are dropped and
                     identical tiles stored once, plus a 16-bit tile map (see `tiles.py`).
- `astc_NxM`         16 bytes per NxM block, whatever the content (ASTC is fixed-rate).
- `etc2_rgba8`       16 bytes per 4x4 block.

`mipmaps=True` adds the 1/3 a full chain costs; pixel art normally ships without mips.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

PALETTE_LUT_BYTES = 256 * 4


@dataclass(frozen=True)
class TextureFormat:
    name: str
    bytes_per_pixel: float | None = None
    block: tuple[int, int] | None = None
    block_bytes: int = 16
    lossy: bool = False
    needs_palette_shader: bool = False

    def texture_bytes(self, width: int, height: int, mipmaps: bool = False) -> int:
        total = 0
        w, h = max(1, width), max(1, height)
        while True:
            if self.block:
                bw, bh = self.block
                total += ceil(w / bw) * ceil(h / bh) * self.block_bytes
            else:
                total += int(ceil(w * h * self.bytes_per_pixel))
            if not mipmaps or (w == 1 and h == 1):
                break
            w, h = max(1, w // 2), max(1, h // 2)
        return total


FORMATS: dict[str, TextureFormat] = {
    "rgba8": TextureFormat("rgba8", 4),
    "rgba4444": TextureFormat("rgba4444", 2, lossy=True),
    "indexed": TextureFormat("indexed", 1, needs_palette_shader=True),
    "sparse_indexed": TextureFormat("sparse_indexed", 1, needs_palette_shader=True),
    "etc2_rgba8": TextureFormat("etc2_rgba8", block=(4, 4), lossy=True),
}
for _b in ((4, 4), (5, 5), (6, 6), (8, 8), (10, 10), (12, 12)):
    FORMATS[f"astc_{_b[0]}x{_b[1]}"] = TextureFormat(f"astc_{_b[0]}x{_b[1]}", block=_b, lossy=True)


def get_format(name: str) -> TextureFormat:
    try:
        return FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown texture format {name!r}; choose from {', '.join(FORMATS)}") from None


def mib(n_bytes: float) -> float:
    return n_bytes / (1024 * 1024)
