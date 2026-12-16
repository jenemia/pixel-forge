# SPDX-License-Identifier: Apache-2.0
"""Per-frame trimming, duplicate removal and pivot bookkeeping (generalised from Murim's PR 85).

A frame is trimmed to its own opaque box; its offset on the canvas is kept, so the engine draws
the trimmed rectangle at `pivot-relative offset` and the character never moves. Identical trimmed
frames (same pixels at the same offset) are stored once and referenced by every animation step
that shows them, so holds and ping-pong cycles cost one texture region, timing unchanged. A digest
match is confirmed on the bytes before two frames share storage.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass
class TrimmedFrame:
    image: np.ndarray        # (h, w, 4) trimmed pixels; (0, 0, 4) for an empty frame
    offset: tuple[int, int]  # top-left of `image` on the (possibly scaled) canvas
    canvas: tuple[int, int]  # (width, height) of the canvas the offset is on

    @property
    def size(self) -> tuple[int, int]:
        return int(self.image.shape[1]), int(self.image.shape[0])

    def digest(self) -> str:
        h = hashlib.sha1()
        h.update(np.array([*self.offset, *self.size], dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(self.image).tobytes())
        return h.hexdigest()


def trim(frame: np.ndarray, padding: int = 0) -> TrimmedFrame:
    height, width = frame.shape[:2]
    alpha = frame[..., 3] > 0
    if not alpha.any():
        return TrimmedFrame(np.zeros((0, 0, 4), np.uint8), (0, 0), (width, height))
    ys, xs = np.nonzero(alpha)
    x0, x1 = max(0, xs.min() - padding), min(width, xs.max() + 1 + padding)
    y0, y1 = max(0, ys.min() - padding), min(height, ys.max() + 1 + padding)
    return TrimmedFrame(frame[y0:y1, x0:x1].copy(), (int(x0), int(y0)), (width, height))


def untrim(trimmed: TrimmedFrame) -> np.ndarray:
    width, height = trimmed.canvas
    canvas = np.zeros((height, width, 4), np.uint8)
    w, h = trimmed.size
    if w and h:
        x, y = trimmed.offset
        canvas[y:y + h, x:x + w] = trimmed.image
    return canvas


def same_pixels(a: TrimmedFrame, b: TrimmedFrame) -> bool:
    """A digest match is confirmed on the bytes before two frames share storage."""
    return a.offset == b.offset and a.size == b.size and np.array_equal(a.image, b.image)


def trimmed_pivot(pivot: tuple[float, float], trimmed: TrimmedFrame) -> tuple[float, float]:
    """The pivot in the trimmed rectangle's own coordinates: the canvas pivot minus the crop's
    top-left. Drawing the rectangle with this pivot at the same spot puts it back where it was."""
    return float(pivot[0]) - trimmed.offset[0], float(pivot[1]) - trimmed.offset[1]


def verify_restore(frames: list[np.ndarray], trimmed: list[TrimmedFrame]) -> list[int]:
    """Indices of frames that do not come back byte-for-byte (full RGBA) from their trimmed
    rectangle put back on the canvas. Empty means every frame restores exactly."""
    if len(frames) != len(trimmed):
        raise ValueError(f"{len(frames)} frames, {len(trimmed)} trimmed rectangles")
    return [i for i, (f, t) in enumerate(zip(frames, trimmed)) if not np.array_equal(f, untrim(t))]


@dataclass
class Dedupe:
    unique: list[TrimmedFrame]
    sequence: dict[str, list[int]]  # animation -> unique frame id per step
    near_merged: int = 0

    @property
    def duplicates(self) -> int:
        return sum(len(s) for s in self.sequence.values()) - len(self.unique)


def _near_equal(a: TrimmedFrame, b: TrimmedFrame, tolerance: float) -> bool:
    if a.offset != b.offset or a.size != b.size or a.image.size == 0:
        return False
    diff = np.any(a.image != b.image, axis=-1)
    return float(diff.mean()) <= tolerance


def dedupe(animations: dict[str, list[TrimmedFrame]], tolerance: float = 0.0) -> Dedupe:
    """Exact duplicates always merge; `tolerance` > 0 also merges frames differing in at most that
    fraction of pixels (opt-in: it changes pixels, the quality report sees it)."""
    unique: list[TrimmedFrame] = []
    by_digest: dict[str, int] = {}
    sequence: dict[str, list[int]] = {}
    near = 0
    for name, frames in animations.items():
        steps = []
        for frame in frames:
            digest = frame.digest()
            if digest in by_digest and same_pixels(unique[by_digest[digest]], frame):
                steps.append(by_digest[digest])
                continue
            match = -1
            if tolerance > 0:
                for i, candidate in enumerate(unique):
                    if _near_equal(candidate, frame, tolerance):
                        match = i
                        break
            if match >= 0:
                near += 1
                by_digest.setdefault(digest, match)
                steps.append(match)
                continue
            by_digest.setdefault(digest, len(unique))
            steps.append(len(unique))
            unique.append(frame)
        sequence[name] = steps
    return Dedupe(unique, sequence, near)


def foot_pivot(frames: list[np.ndarray], foot_fraction: float = 0.2) -> tuple[float, float]:
    """Default pivot: the alpha centroid of the bottom `foot_fraction` of the union silhouette,
    on the union's baseline (sprite-gen's foot-centroid, so mirrored facing flips on the legs)."""
    union = np.zeros(frames[0].shape[:2], bool)
    for frame in frames:
        union |= frame[..., 3] > 0
    if not union.any():
        h, w = union.shape
        return w / 2.0, float(h)
    ys, xs = np.nonzero(union)
    bottom = ys.max() + 1
    band_top = bottom - max(1, int(round((bottom - ys.min()) * foot_fraction)))
    feet = ys >= band_top
    return float(xs[feet].mean() + 0.5), float(bottom)
