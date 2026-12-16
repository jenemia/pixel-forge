# SPDX-License-Identifier: Apache-2.0
"""The 8x8 visible-pixel tile format, with its reference decoder.

This is the byte layout of the PixelForge design note (docs/pixel-forge.md, "8×8 타일 규격").
It only takes images whose alpha is binary (0 or 255): with partial transparency the source RGBA
path stays the shipping path, and `encode_*` raise `NotBinaryAlpha` so the caller can say so.

The image is padded with transparency to a multiple of 8 on both axes and its tiles are visited
row-major. What is stored:

| part     | contents                                                                         |
|----------|----------------------------------------------------------------------------------|
| table    | one little-endian uint16 per tile. 65535 = empty tile; otherwise the offset of    |
|          | the tile's colour record from the start of the data, in alignment units.          |
| masks    | 8 bytes per non-empty tile, in tile order. Byte r is row r; bit c (lowest bit     |
|          | first) is column c. 1 = visible.                                                  |
| data     | per non-empty tile, the colour of each visible pixel in mask order: RGB 3 bytes   |
|          | (`rgb` mode) or one palette index (`indexed` mode); each record is padded to 16   |
|          | bytes (rgb) or 4 bytes (indexed). Transparency lives in the mask only.            |
| palette  | `indexed` only: RGBA8 per entry.                                                  |

Decoding counts the set bits of the mask to find each pixel's colour. Empty tiles and invisible
pixels decode to (0, 0, 0, 0): the hidden RGB of transparent pixels is not stored, so a decode
matches the source on every visible pixel and every alpha, not on hidden RGB.

The decoder refuses, with a reason, a table, mask or record that runs past its data, an offset it
cannot address, and a palette index past the palette.

A table entry addresses at most 65534 alignment units (1 MiB of RGB records, 256 KiB of index
records). A larger image is split into pages: horizontal strips, a whole number of tile rows tall,
each a complete blob of its own (`encode_*_pages`, `TilePages`). Each page repeats the palette;
the ledger counts every page's bytes, repeats included.

`ledger()` is the byte count the design note reports (table + masks + data with padding +
palette). `to_bytes()` adds a 20-byte header naming the mode and size so a file can be read back;
the header is reported apart from the ledger.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

TILE = 8
EMPTY = 0xFFFF
ALIGN = {"rgb": 16, "indexed": 4}
BYTES_PER_PIXEL = {"rgb": 3, "indexed": 1}
MAGIC = b"PFT1"
_HEADER = struct.Struct("<4sBBHIII")  # magic, mode, reserved, reserved, width, height, palette entries
HEADER_BYTES = _HEADER.size
_MODES = ("rgb", "indexed")


class TileFormatError(ValueError):
    """The tile data cannot be encoded or decoded as the format describes."""


class NotBinaryAlpha(TileFormatError):
    """The image has partially transparent pixels; the tile format only stores binary alpha."""


@dataclass
class TileBlob:
    mode: str              # "rgb" | "indexed"
    width: int
    height: int
    table: bytes
    masks: bytes
    data: bytes
    palette: bytes = b""   # RGBA8 entries, indexed only

    @property
    def grid(self) -> tuple[int, int]:
        """(columns, rows) of tiles."""
        return -(-self.width // TILE), -(-self.height // TILE)

    @property
    def tiles(self) -> int:
        cols, rows = self.grid
        return cols * rows

    @property
    def filled_tiles(self) -> int:
        return len(self.masks) // TILE

    @property
    def palette_entries(self) -> int:
        return len(self.palette) // 4

    def ledger(self) -> dict:
        """Bytes per part, as the design note counts them (the header is apart)."""
        total = len(self.table) + len(self.masks) + len(self.data) + len(self.palette)
        return {"mode": self.mode, "tiles": self.tiles, "filled_tiles": self.filled_tiles,
                "table": len(self.table), "masks": len(self.masks), "data": len(self.data),
                "palette": len(self.palette), "bytes": total, "header": HEADER_BYTES}

    @property
    def nbytes(self) -> int:
        return self.ledger()["bytes"]

    def to_bytes(self) -> bytes:
        head = _HEADER.pack(MAGIC, _MODES.index(self.mode), 0, 0, self.width, self.height, self.palette_entries)
        return head + self.table + self.masks + self.data + self.palette

    @classmethod
    def from_bytes(cls, raw: bytes) -> "TileBlob":
        """One blob, header first; the data length follows from the table and the masks."""
        blob = cls.from_bytes_prefix(raw)
        used = HEADER_BYTES + blob.nbytes
        if used != len(raw):
            raise TileFormatError(f"{len(raw) - used} bytes after the blob")
        return blob

    @classmethod
    def from_bytes_prefix(cls, raw: bytes) -> "TileBlob":
        """Read one blob from the start of `raw` (pages follow one another)."""
        if len(raw) < HEADER_BYTES:
            raise TileFormatError(f"truncated header: {len(raw)} of {HEADER_BYTES} bytes")
        magic, mode_id, _, _, width, height, entries = _HEADER.unpack_from(raw)
        if magic != MAGIC:
            raise TileFormatError(f"not a PixelForge tile file (magic {magic!r})")
        if mode_id >= len(_MODES):
            raise TileFormatError(f"unknown mode {mode_id}")
        mode = _MODES[mode_id]
        cols, rows = -(-width // TILE), -(-height // TILE)
        at = HEADER_BYTES
        table = raw[at:at + 2 * cols * rows]
        if len(table) != 2 * cols * rows:
            raise TileFormatError(f"truncated table: {len(table)} of {2 * cols * rows} bytes")
        at += len(table)
        offsets = [v for v in struct.unpack(f"<{cols * rows}H", table) if v != EMPTY]
        masks = raw[at:at + TILE * len(offsets)]
        if len(masks) != TILE * len(offsets):
            raise TileFormatError(f"truncated masks: {len(masks)} of {TILE * len(offsets)} bytes")
        at += len(masks)
        align, bpp = ALIGN[mode], BYTES_PER_PIXEL[mode]
        data_len = 0
        for k, unit in enumerate(offsets):
            rec = int(np.unpackbits(np.frombuffer(masks[k * TILE:(k + 1) * TILE], np.uint8)).sum()) * bpp
            data_len = max(data_len, unit * align + rec + (-rec % align))
        data = raw[at:at + data_len]
        if len(data) != data_len:
            raise TileFormatError(f"truncated data: {len(data)} of {data_len} bytes")
        at += data_len
        pal_len = 4 * entries if mode == "indexed" else 0
        palette = raw[at:at + pal_len]
        if len(palette) != pal_len:
            raise TileFormatError(f"truncated palette: {len(palette)} of {pal_len} bytes")
        return cls(mode, width, height, table, masks, data, palette)


def is_binary_alpha(rgba: np.ndarray) -> bool:
    a = rgba[..., 3]
    return bool(np.all((a == 0) | (a == 255)))


def _check_image(rgba: np.ndarray) -> None:
    if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise TileFormatError("expected an RGBA uint8 image shaped (height, width, 4)")
    if not is_binary_alpha(rgba):
        n = int(((rgba[..., 3] > 0) & (rgba[..., 3] < 255)).sum())
        raise NotBinaryAlpha(f"{n} partially transparent pixels: keep the RGBA path for this image")


def _tiles(values: np.ndarray, visible: np.ndarray):
    """Yield (row, col, visible 8x8, values 8x8xC) row-major over the padded image."""
    h, w = visible.shape
    cols, rows = -(-w // TILE), -(-h // TILE)
    pv = np.zeros((rows * TILE, cols * TILE), bool)
    pv[:h, :w] = visible
    pc = np.zeros((rows * TILE, cols * TILE) + values.shape[2:], values.dtype)
    pc[:h, :w] = values
    for r in range(rows):
        for c in range(cols):
            ys, xs = slice(r * TILE, (r + 1) * TILE), slice(c * TILE, (c + 1) * TILE)
            yield r, c, pv[ys, xs], pc[ys, xs]


def _encode(mode: str, width: int, height: int, values: np.ndarray, visible: np.ndarray, palette: bytes) -> TileBlob:
    align = ALIGN[mode]
    table: list[int] = []
    masks = bytearray()
    data = bytearray()
    for _, _, vis, vals in _tiles(values, visible):
        if not vis.any():
            table.append(EMPTY)
            continue
        if len(data) % align:
            raise AssertionError("record start is not aligned")
        unit = len(data) // align
        if unit >= EMPTY:
            raise TileFormatError(f"offset {unit} does not fit uint16 (max {EMPTY - 1} units of {align} bytes): "
                                  "split the atlas")
        table.append(unit)
        masks += np.packbits(vis, axis=1, bitorder="little").reshape(TILE).tobytes()
        record = vals[vis].astype(np.uint8).tobytes()  # row-major = mask order
        data += record + bytes(-len(record) % align)
    return TileBlob(mode, width, height, struct.pack(f"<{len(table)}H", *table), bytes(masks), bytes(data), palette)


def encode_rgb(rgba: np.ndarray) -> TileBlob:
    """Every visible pixel's RGB, 3 bytes each; alpha must be binary."""
    _check_image(rgba)
    h, w = rgba.shape[:2]
    return _encode("rgb", w, h, rgba[..., :3], rgba[..., 3] == 255, b"")


def _palette_rgba(palette: np.ndarray) -> np.ndarray:
    pal = np.asarray(palette, dtype=np.uint8)
    if pal.ndim != 2 or pal.shape[1] not in (3, 4):
        raise TileFormatError("palette must be (K, 3) RGB or (K, 4) RGBA")
    if pal.shape[1] == 3:
        pal = np.concatenate([pal, np.full((len(pal), 1), 255, np.uint8)], axis=1)
    if not 1 <= len(pal) <= 256:
        raise TileFormatError(f"an 8-bit index holds 1..256 palette entries, got {len(pal)}")
    return pal


def encode_indexed(index: np.ndarray, visible: np.ndarray, palette: np.ndarray) -> TileBlob:
    """Palette indices (into `palette`) for the visible pixels."""
    pal = _palette_rgba(palette)
    index = np.asarray(index)
    visible = np.asarray(visible, bool)
    if index.shape != visible.shape or index.ndim != 2:
        raise TileFormatError("index and visible must be 2-D and the same shape")
    if visible.any() and int(index[visible].max()) >= len(pal):
        raise TileFormatError(f"index {int(index[visible].max())} is past the {len(pal)}-entry palette")
    h, w = index.shape
    return _encode("indexed", w, h, index.astype(np.uint8), visible, pal.tobytes())


def encode_indexed_rgba(rgba: np.ndarray, palette: np.ndarray) -> TileBlob:
    """An image already on `palette` (every visible RGB is an entry): store it as indices.

    The first matching entry wins, so a palette with repeated colours still encodes the same way.
    """
    _check_image(rgba)
    pal = _palette_rgba(palette)
    visible = rgba[..., 3] == 255
    keys = (pal[:, 0].astype(np.uint32) << 16) | (pal[:, 1].astype(np.uint32) << 8) | pal[:, 2]
    first: dict[int, int] = {}
    for i, k in enumerate(keys.tolist()):
        first.setdefault(k, i)
    px = rgba[..., :3].astype(np.uint32)
    packed = (px[..., 0] << 16) | (px[..., 1] << 8) | px[..., 2]
    index = np.zeros(packed.shape, np.uint8)
    if visible.any():
        wanted = np.unique(packed[visible])
        missing = [int(k) for k in wanted if int(k) not in first]
        if missing:
            raise TileFormatError(f"{len(missing)} visible colours are not in the palette, "
                                  f"first #{missing[0]:06X}: map the image to the palette first")
        lut_keys = np.array(sorted(first), np.uint32)
        lut_vals = np.array([first[k] for k in lut_keys.tolist()], np.uint8)
        index[visible] = lut_vals[np.searchsorted(lut_keys, packed[visible])]
    return encode_indexed(index, visible, pal)


def decode(blob: TileBlob) -> np.ndarray:
    """The reference decoder: the RGBA image, invisible pixels (0, 0, 0, 0)."""
    if blob.mode not in _MODES:
        raise TileFormatError(f"unknown mode {blob.mode!r}")
    align, bpp = ALIGN[blob.mode], BYTES_PER_PIXEL[blob.mode]
    cols, rows = blob.grid
    if len(blob.table) != 2 * cols * rows:
        raise TileFormatError(f"table holds {len(blob.table)} bytes, a {cols}x{rows} tile grid needs {2 * cols * rows}")
    pal = None
    if blob.mode == "indexed":
        if len(blob.palette) % 4 or not blob.palette:
            raise TileFormatError(f"palette of {len(blob.palette)} bytes is not whole RGBA8 entries")
        pal = np.frombuffer(blob.palette, np.uint8).reshape(-1, 4)
    offsets = struct.unpack(f"<{cols * rows}H", blob.table)
    out = np.zeros((rows * TILE, cols * TILE, 4), np.uint8)
    data = np.frombuffer(blob.data, np.uint8)
    filled = 0
    for t, unit in enumerate(offsets):
        if unit == EMPTY:
            continue
        r, c = divmod(t, cols)
        mask_bytes = blob.masks[filled * TILE:(filled + 1) * TILE]
        if len(mask_bytes) != TILE:
            raise TileFormatError(f"tile {t} (row {r}, col {c}): mask {filled} is truncated")
        filled += 1
        vis = np.unpackbits(np.frombuffer(mask_bytes, np.uint8).reshape(TILE, 1), axis=1,
                            bitorder="little").astype(bool)
        n = int(vis.sum())
        start = unit * align
        end = start + n * bpp
        if end > len(data):
            raise TileFormatError(f"tile {t} (row {r}, col {c}): record at byte {start} needs {n * bpp} bytes, "
                                  f"data ends at {len(data)}")
        tile = np.zeros((TILE, TILE, 4), np.uint8)
        if blob.mode == "rgb":
            tile[vis, :3] = data[start:end].reshape(n, 3)
            tile[vis, 3] = 255
        else:
            idx = data[start:end]
            if n and int(idx.max()) >= len(pal):
                raise TileFormatError(f"tile {t} (row {r}, col {c}): index {int(idx.max())} is past the "
                                      f"{len(pal)}-entry palette")
            tile[vis] = pal[idx]
        out[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = tile
    if filled * TILE != len(blob.masks):
        raise TileFormatError(f"{len(blob.masks) // TILE} masks for {filled} filled tiles")
    return out[:blob.height, :blob.width]


def visible_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Same alpha everywhere and the same RGB wherever it is visible (hidden RGB ignored)."""
    if a.shape != b.shape or not np.array_equal(a[..., 3], b[..., 3]):
        return False
    vis = a[..., 3] > 0
    return bool(np.array_equal(a[vis, :3], b[vis, :3]))


# ----------------------------------------------------------------------------- pages

@dataclass
class TilePages:
    """An image too large for one table, as horizontal strips of whole tile rows."""
    mode: str
    width: int
    height: int
    pages: list[tuple[int, TileBlob]]  # (top row in pixels, blob)

    def ledger(self) -> dict:
        parts = [b.ledger() for _, b in self.pages]
        out = {"mode": self.mode, "pages": len(self.pages)}
        for key in ("tiles", "filled_tiles", "table", "masks", "data", "palette", "bytes", "header"):
            out[key] = sum(p[key] for p in parts)
        return out

    @property
    def nbytes(self) -> int:
        return self.ledger()["bytes"]

    def to_bytes(self) -> bytes:
        """Pages one after another, each its own header-led blob (its height says where the next starts)."""
        return b"".join(b.to_bytes() for _, b in self.pages)

    @classmethod
    def from_bytes(cls, raw: bytes) -> "TilePages":
        pages, at, y = [], 0, 0
        while at < len(raw):
            blob = TileBlob.from_bytes_prefix(raw[at:])
            pages.append((y, blob))
            at += HEADER_BYTES + blob.nbytes
            y += blob.height
        if not pages:
            raise TileFormatError("no pages")
        first = pages[0][1]
        return cls(first.mode, first.width, y, pages)


def _row_units(visible: np.ndarray, mode: str) -> list[int]:
    """Alignment units of colour data each tile row needs."""
    align, bpp = ALIGN[mode], BYTES_PER_PIXEL[mode]
    h, w = visible.shape
    cols, rows = -(-w // TILE), -(-h // TILE)
    pv = np.zeros((rows * TILE, cols * TILE), bool)
    pv[:h, :w] = visible
    counts = pv.reshape(rows, TILE, cols, TILE).sum(axis=(1, 3))
    return [int(sum(-(-int(n) * bpp // align) for n in row if n)) for row in counts]


def _strips(visible: np.ndarray, mode: str) -> list[tuple[int, int]]:
    """(y0, y1) strips of whole tile rows whose records stay addressable."""
    units = _row_units(visible, mode)
    h = visible.shape[0]
    strips, start, used = [], 0, 0
    for r, u in enumerate(units):
        if u > EMPTY - 1:
            raise TileFormatError(f"tile row {r} alone needs {u} units: narrow the image")
        if used + u > EMPTY - 1 and r > start:
            strips.append((start * TILE, r * TILE))
            start, used = r, 0
        used += u
    strips.append((start * TILE, h))
    return strips


def encode_rgb_pages(rgba: np.ndarray) -> TilePages:
    _check_image(rgba)
    pages = [(y0, encode_rgb(rgba[y0:y1])) for y0, y1 in _strips(rgba[..., 3] == 255, "rgb")]
    return TilePages("rgb", rgba.shape[1], rgba.shape[0], pages)


def encode_indexed_pages(index: np.ndarray, visible: np.ndarray, palette: np.ndarray) -> TilePages:
    visible = np.asarray(visible, bool)
    pages = [(y0, encode_indexed(index[y0:y1], visible[y0:y1], palette)) for y0, y1 in _strips(visible, "indexed")]
    return TilePages("indexed", visible.shape[1], visible.shape[0], pages)


def decode_pages(pages: TilePages) -> np.ndarray:
    out = np.zeros((pages.height, pages.width, 4), np.uint8)
    for y, blob in pages.pages:
        if blob.width != pages.width or y + blob.height > pages.height:
            raise TileFormatError(f"page at row {y} ({blob.width}x{blob.height}) does not fit "
                                  f"{pages.width}x{pages.height}")
        out[y:y + blob.height] = decode(blob)
    return out
