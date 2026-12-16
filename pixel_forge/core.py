# SPDX-License-Identifier: Apache-2.0
"""The sprite set PixelForge works on: animations of RGBA frames on one shared canvas.

Frames are `numpy.uint8` arrays shaped (height, width, 4). Every frame of a set shares one canvas
size, so a pivot is one point in canvas coordinates for the whole set and survives trimming,
de-duplication and packing unchanged.

On disk a set is a folder:

    chr.player.sword/
      pixelforge.json        optional: {"name", "pivot": [x, y], "animations": {"idle": {"fps": 8, "loop": true}}}
      idle/000.png 001.png   one folder per animation, frames in name order
      run/...

A folder holding PNGs directly (no sub-folders) is one animation named after the folder. A single
animated image file (GIF, animated PNG/WebP) is one animation too, its frame time read from the
file.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

MANIFEST_NAME = "pixelforge.json"
DEFAULT_FPS = 10.0
IMAGE_SUFFIXES = (".png", ".webp")


@dataclass
class Animation:
    name: str
    frames: list[np.ndarray]
    fps: float = DEFAULT_FPS
    loop: bool = True

    @property
    def duration_ms(self) -> float:
        return 1000.0 / self.fps


@dataclass
class SpriteSet:
    name: str
    animations: list[Animation]
    pivot: tuple[float, float] | None = None
    meta: dict = field(default_factory=dict)

    @property
    def canvas(self) -> tuple[int, int]:
        """(width, height) shared by every frame."""
        first = self.animations[0].frames[0]
        return first.shape[1], first.shape[0]

    def all_frames(self) -> list[np.ndarray]:
        return [frame for animation in self.animations for frame in animation.frames]

    def frame_count(self) -> int:
        return sum(len(a.frames) for a in self.animations)

    def validate(self) -> None:
        if not self.animations or not any(a.frames for a in self.animations):
            raise ValueError(f"sprite set {self.name!r} has no frames")
        width, height = self.canvas
        for animation in self.animations:
            if not animation.frames:
                raise ValueError(f"animation {animation.name!r} has no frames")
            for index, frame in enumerate(animation.frames):
                if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 4:
                    raise ValueError(f"{animation.name}[{index}] is not an RGBA uint8 array")
                if frame.shape[:2] != (height, width):
                    raise ValueError(
                        f"{animation.name}[{index}] is {frame.shape[1]}x{frame.shape[0]}, "
                        f"the set's canvas is {width}x{height}: every frame shares one canvas")


def to_rgba(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGBA"), dtype=np.uint8)


def clean_transparent(frame: np.ndarray) -> np.ndarray:
    """Zero the colour of fully transparent pixels so equal-looking frames compare equal."""
    out = frame.copy()
    out[out[..., 3] == 0] = 0
    return out


def _frame_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


ANIMATED_SUFFIXES = (".gif", ".png", ".webp", ".apng")


def load_animated_file(path: str | Path) -> SpriteSet:
    """Every frame of an animated image as one animation; fps from its first frame's duration."""
    from PIL import ImageSequence  # noqa: PLC0415

    path = Path(path)
    with Image.open(path) as im:
        duration = im.info.get("duration") or 0
        frames = [clean_transparent(to_rgba(f)) for f in ImageSequence.Iterator(im)]
    fps = 1000.0 / duration if duration else DEFAULT_FPS
    sprite_set = SpriteSet(name=path.stem, animations=[Animation(path.stem, frames, fps=fps)])
    sprite_set.validate()
    return sprite_set


def load_sprite_set(path: str | Path) -> SpriteSet:
    root = Path(path).expanduser().resolve()
    if root.is_file() and root.suffix.lower() in ANIMATED_SUFFIXES:
        return load_animated_file(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder of frames")
    manifest: dict = {}
    manifest_path = root / MANIFEST_NAME
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    settings = manifest.get("animations", {})

    folders = sorted(p for p in root.iterdir() if p.is_dir() and _frame_files(p))
    order = list(settings.keys())
    folders.sort(key=lambda p: (order.index(p.name) if p.name in order else len(order), p.name))
    if not folders and _frame_files(root):
        folders = [root]
    if not folders:
        raise FileNotFoundError(f"{root} holds no PNG frames")

    animations = []
    for folder in folders:
        name = folder.name
        conf = settings.get(name, {})
        frames = [clean_transparent(to_rgba(Image.open(p))) for p in _frame_files(folder)]
        animations.append(Animation(name=name, frames=frames, fps=float(conf.get("fps", manifest.get("fps", DEFAULT_FPS))),
                                    loop=bool(conf.get("loop", True))))
    pivot = manifest.get("pivot")
    sprite_set = SpriteSet(name=manifest.get("name", root.name), animations=animations,
                           pivot=tuple(float(v) for v in pivot) if pivot else None, meta=manifest)
    sprite_set.validate()
    return sprite_set


def save_sprite_set(sprite_set: SpriteSet, path: str | Path) -> Path:
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    for animation in sprite_set.animations:
        folder = root / animation.name
        folder.mkdir(exist_ok=True)
        for index, frame in enumerate(animation.frames):
            Image.fromarray(frame, "RGBA").save(folder / f"{index:03d}.png")
    manifest = {
        "name": sprite_set.name,
        "animations": {a.name: {"fps": a.fps, "loop": a.loop} for a in sprite_set.animations},
    }
    if sprite_set.pivot is not None:
        manifest["pivot"] = list(sprite_set.pivot)
    (root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return root
