# SPDX-License-Identifier: Apache-2.0
"""Transparent tile removal and tile de-duplication for index textures (`sparse_indexed`).

The index atlas is cut into `tile` x `tile` blocks. A block that is entirely index 0 (transparent)
is not stored; identical blocks are stored once. What ships:

- a tile texture (R8) holding the unique non-empty tiles in a near-square grid,
- a tile map (R16, one entry per atlas block: 0 = empty, n = tile n-1),
- the palette LUT.

The shader reads the map, then the tile, then the palette — two extra dependent reads for a
large saving on sprites with lots of air around them.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np

from .formats import PALETTE_LUT_BYTES

TILE_MAP_BYTES_PER_ENTRY = 2


@dataclass
class SparseTiles:
    tile: int
    grid: tuple[int, int]        # (columns, rows) of the atlas in tiles
    tile_map: np.ndarray         # (rows, columns) uint16
    tiles: np.ndarray            # (n, tile, tile) uint8
    tile_texture: np.ndarray     # (th, tw) uint8 — the tiles laid out for upload
    empty: int
    repeated: int

    @property
    def memory_bytes(self) -> int:
        return int(self.tile_texture.size + self.tile_map.size * TILE_MAP_BYTES_PER_ENTRY + PALETTE_LUT_BYTES)

    def to_dict(self) -> dict:
        cols, rows = self.grid
        return {"tile": self.tile, "grid": [cols, rows], "unique_tiles": int(len(self.tiles)),
                "empty_tiles": self.empty, "repeated_tiles": self.repeated,
                "tile_texture": [int(self.tile_texture.shape[1]), int(self.tile_texture.shape[0])],
                "memory_bytes": self.memory_bytes}


def sparse_tiles(index_atlas: np.ndarray, tile: int = 8) -> SparseTiles:
    h, w = index_atlas.shape
    cols, rows = ceil(w / tile), ceil(h / tile)
    padded = np.zeros((rows * tile, cols * tile), np.uint8)
    padded[:h, :w] = index_atlas
    blocks = padded.reshape(rows, tile, cols, tile).swapaxes(1, 2)  # (rows, cols, tile, tile)
    tile_map = np.zeros((rows, cols), np.uint16)
    seen: dict[bytes, int] = {}
    tiles: list[np.ndarray] = []
    empty = repeated = 0
    for r in range(rows):
        for c in range(cols):
            block = blocks[r, c]
            if not block.any():
                empty += 1
                continue
            key = block.tobytes()
            if key in seen:
                repeated += 1
            else:
                seen[key] = len(tiles)
                tiles.append(block.copy())
            tile_map[r, c] = seen[key] + 1
    n = len(tiles)
    tcols = max(1, ceil(sqrt(n)))
    trows = max(1, ceil(n / tcols)) if n else 1
    texture = np.zeros((trows * tile, tcols * tile), np.uint8)
    for i, t in enumerate(tiles):
        y, x = divmod(i, tcols)
        texture[y * tile:(y + 1) * tile, x * tile:(x + 1) * tile] = t
    stack = np.stack(tiles) if tiles else np.zeros((0, tile, tile), np.uint8)
    return SparseTiles(tile, (cols, rows), tile_map, stack, texture, empty, repeated)


def rebuild_index_atlas(sparse: SparseTiles, shape: tuple[int, int]) -> np.ndarray:
    cols, rows = sparse.grid
    t = sparse.tile
    out = np.zeros((rows * t, cols * t), np.uint8)
    for r in range(rows):
        for c in range(cols):
            k = int(sparse.tile_map[r, c])
            if k:
                out[r * t:(r + 1) * t, c * t:(c + 1) * t] = sparse.tiles[k - 1]
    return out[: shape[0], : shape[1]]
