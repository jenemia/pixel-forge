# SPDX-License-Identifier: Apache-2.0
"""Native pixel resolution analysis: how many screen pixels one art pixel really covers.

AI pixel art and engine exports are usually upscaled. A 64x64 logical sprite shipped at 256x256
costs 16x the GPU memory and carries no extra information. Two measurements, in order:

1. **Exact grid** — the frames are a nearest-neighbour upscale: every column (row) boundary where
   colour changes falls on one integer lattice. The pitch is the GCD of the boundary positions
   relative to the first one; restoring and re-expanding is lossless and byte-exact.
2. **Tolerant lattice** — an integer upscale with noise on top (dithering, JPEG/encoder noise,
   colour jitter): only changes larger than `tolerance` count as boundaries, and the largest
   pitch whose lattice holds at least `LATTICE_SHARE` of them wins. Each block is restored to its
   median colour; lossy, measured like everything else.
3. **Measured grid** — the generated art only approximates a grid (drift, antialiasing, fractional
   block width). PixelForge asks sprite-gen's Backbone Lattice detector (`detect_pixel_grid`) per
   frame, takes the median, and snaps with `grid_snap_downscale`. Lossy by nature; the quality
   module measures what was lost.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import gcd

import numpy as np
from PIL import Image

MIN_SCALE = 2
MAX_EXACT_SCALE = 64
MAX_TOLERANT_SCALE = 32
LATTICE_SHARE = 0.97
TOLERANCE = 20


@dataclass(frozen=True)
class NativeGrid:
    scale_x: float
    scale_y: float
    phase_x: float
    phase_y: float
    exact: bool
    method: str  # exact-lattice | tolerant-lattice | sprite-gen-backbone-lattice | none | off
    canvas: tuple[int, int]
    logical: tuple[int, int]

    @property
    def is_upscaled(self) -> bool:
        return self.scale_x >= MIN_SCALE - 1e-6 and self.scale_y >= MIN_SCALE - 1e-6

    @property
    def area_ratio(self) -> float:
        """Logical pixels / canvas pixels: the memory multiplier of storing at native resolution."""
        cw, ch = self.canvas
        lw, lh = self.logical
        return (lw * lh) / float(cw * ch)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["canvas"], data["logical"] = list(self.canvas), list(self.logical)
        data["area_ratio"] = round(self.area_ratio, 6)
        return data


    @property
    def integer_lattice(self) -> bool:
        return self.method in ("exact-lattice", "tolerant-lattice", "none", "off")


def _axis_boundaries(stack: np.ndarray, axis: int, tolerance: int = 0) -> np.ndarray:
    """Positions i (1..n-1) where line i differs from line i-1 by more than `tolerance`, anywhere."""
    diff = np.any(np.abs(np.diff(stack.astype(np.int16), axis=axis)) > tolerance,
                  axis=tuple(a for a in range(stack.ndim) if a != axis))
    return np.nonzero(diff)[0] + 1


def _tolerant_axis(stack: np.ndarray, axis: int, tolerance: int) -> tuple[int, int]:
    bounds = _axis_boundaries(stack, axis, tolerance)
    if bounds.size < 4:
        return 0, 0
    for pitch in range(MAX_TOLERANT_SCALE, MIN_SCALE - 1, -1):
        phases = np.bincount(bounds % pitch, minlength=pitch)
        phase = int(phases.argmax())
        if phases[phase] >= LATTICE_SHARE * bounds.size:
            return pitch, phase
    return 1, 0


def _resolve_axes(px: int, ox: int, py: int, oy: int) -> tuple[int, int, int, int]:
    if px == 0 and py == 0:
        return 1, 0, 1, 0
    if px == 0:
        return py, (oy if py > 1 else 0), py, oy
    if py == 0:
        return px, ox, px, (ox if px > 1 else 0)
    return px, ox, py, oy


def _exact_axis(stack: np.ndarray, axis: int) -> tuple[int, int]:
    """(pitch, phase) of an integer lattice holding every boundary; (1, 0) when there is none."""
    bounds = _axis_boundaries(stack, axis)
    if bounds.size == 0:
        return 0, 0  # flat along this axis: no evidence either way
    first = int(bounds[0])
    pitch = 0
    for b in bounds[1:]:
        pitch = gcd(pitch, int(b) - first)
    if pitch == 0:  # a single boundary: any pitch dividing its position fits; no evidence
        return 0, 0
    pitch = min(pitch, MAX_EXACT_SCALE) if pitch <= MAX_EXACT_SCALE else 1
    return pitch, first % pitch if pitch > 1 else 0


def _counts(length: int, pitch: int, phase: int) -> list[int]:
    """Screen pixels covered by each logical pixel along an axis (partial blocks at the borders)."""
    counts = [phase] if phase else []
    remaining = length - phase
    counts += [pitch] * (remaining // pitch)
    if remaining % pitch:
        counts.append(remaining % pitch)
    return counts


def _canvas_stack(frames: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(frames).copy()
    stack[stack[..., 3] == 0] = 0
    return stack


def detect_native_grid(frames: list[np.ndarray], allow_measured: bool = True,
                       sample_frames: int = 8, tolerance: int = TOLERANCE) -> NativeGrid:
    stack = _canvas_stack(frames)
    height, width = stack.shape[1:3]
    px, ox, py, oy = _resolve_axes(*_exact_axis(stack, 2), *_exact_axis(stack, 1))
    method = "exact-lattice"
    if not (px >= MIN_SCALE and py >= MIN_SCALE) and tolerance > 0:
        px, ox, py, oy = _resolve_axes(*_tolerant_axis(stack, 2, tolerance), *_tolerant_axis(stack, 1, tolerance))
        method = "tolerant-lattice"
    if px >= MIN_SCALE and py >= MIN_SCALE:
        logical = (len(_counts(width, px, ox)), len(_counts(height, py, oy)))
        return NativeGrid(float(px), float(py), float(ox), float(oy), method == "exact-lattice", method,
                          (width, height), logical)

    if allow_measured:
        measured = _measured_grid(frames, sample_frames)
        if measured is not None:
            return measured
    return NativeGrid(1.0, 1.0, 0.0, 0.0, True, "none", (width, height), (width, height))


def _measured_grid(frames: list[np.ndarray], sample_frames: int) -> NativeGrid | None:
    from sprite_gen.frames.extract import _grid_edges, detect_pixel_grid  # noqa: PLC0415 — optional heavy import

    height, width = frames[0].shape[:2]
    step = max(1, len(frames) // sample_frames)
    pitches, phases = [], []
    for frame in frames[::step][:sample_frames]:
        if not frame[..., 3].any():
            continue
        (pitch_x, pitch_y), (phase_x, phase_y) = detect_pixel_grid(Image.fromarray(frame, "RGBA"))
        if pitch_x >= MIN_SCALE and pitch_y >= MIN_SCALE:
            pitches.append((pitch_x, pitch_y))
            phases.append((phase_x, phase_y))
    if not pitches or len(pitches) * 2 < min(len(frames), sample_frames):
        return None  # most frames show no grid: do not guess
    pitch_x = float(np.median([p[0] for p in pitches]))
    pitch_y = float(np.median([p[1] for p in pitches]))
    phase_x = float(np.median([p[0] for p in phases]))
    phase_y = float(np.median([p[1] for p in phases]))
    logical = (len(_grid_edges(width, pitch_x, phase_x)) - 1, len(_grid_edges(height, pitch_y, phase_y)) - 1)
    return NativeGrid(round(pitch_x, 4), round(pitch_y, 4), round(phase_x, 4), round(phase_y, 4), False,
                      "sprite-gen-backbone-lattice", (width, height), logical)


def _edges_for(grid: NativeGrid) -> tuple[list[int], list[int]]:
    width, height = grid.canvas
    if grid.integer_lattice:
        xs = np.cumsum([0] + _counts(width, int(grid.scale_x), int(grid.phase_x))).tolist()
        ys = np.cumsum([0] + _counts(height, int(grid.scale_y), int(grid.phase_y))).tolist()
        return xs, ys
    from sprite_gen.frames.extract import _grid_edges  # noqa: PLC0415

    return _grid_edges(width, grid.scale_x, grid.phase_x), _grid_edges(height, grid.scale_y, grid.phase_y)


def restore_logical(frame: np.ndarray, grid: NativeGrid) -> np.ndarray:
    """The frame at its native resolution (one array pixel per art pixel)."""
    if not grid.is_upscaled:
        return frame.copy()
    if grid.exact:
        xs, ys = _edges_for(grid)
        return frame[np.array(ys[:-1])][:, np.array(xs[:-1])].copy()
    if grid.integer_lattice:
        return _block_median(frame, *_edges_for(grid))
    from sprite_gen.frames.extract import grid_snap_downscale  # noqa: PLC0415

    snapped = grid_snap_downscale(Image.fromarray(frame, "RGBA"), (grid.scale_x, grid.scale_y),
                                  phase=(grid.phase_x, grid.phase_y))
    return np.array(snapped, dtype=np.uint8)


def _block_median(frame: np.ndarray, xs: list[int], ys: list[int]) -> np.ndarray:
    """Per block: transparent unless at least half is opaque, else the median opaque colour."""
    out = np.zeros((len(ys) - 1, len(xs) - 1, 4), np.uint8)
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            block = frame[ys[j]:ys[j + 1], xs[i]:xs[i + 1]].reshape(-1, 4)
            opaque = block[block[:, 3] >= 128]
            if len(opaque) * 2 >= len(block):
                out[j, i, :3] = np.median(opaque[:, :3], axis=0).round().astype(np.uint8)
                out[j, i, 3] = 255
    return out


def expand_to_canvas(logical: np.ndarray, grid: NativeGrid) -> np.ndarray:
    """Re-expand a native-resolution frame onto the source canvas (what the GPU draws with point filtering)."""
    if not grid.is_upscaled:
        return logical.copy()
    xs, ys = _edges_for(grid)
    cx, cy = np.diff(xs), np.diff(ys)
    out = np.repeat(np.repeat(logical, cy[: logical.shape[0]], axis=0), cx[: logical.shape[1]], axis=1)
    width, height = grid.canvas
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    h, w = min(height, out.shape[0]), min(width, out.shape[1])
    canvas[:h, :w] = out[:h, :w]
    return canvas
