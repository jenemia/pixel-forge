# SPDX-License-Identifier: Apache-2.0
"""A deterministic synthetic swordsman for tests, benchmarks and demos.

No generated or private art is needed to exercise the pipeline: this draws a 40x48 logical
character (outlined body, shaded cloth, skin, hair, a small two-pixel eye highlight, a steel
blade with a gradient) and upscales it with nearest-neighbour, like an engine export. Animations:

- `idle`   4 frames, a 1-pixel breathing bob, frames 0/2 identical (duplicate removal has work)
- `run`    6 frames, legs and arm swing
- `attack` 5 frames, the sword sweeps; the blade carries a gradient that small palettes band

`noise` adds per-pixel jitter so the set has many more unique colours than palette slots.
"""
from __future__ import annotations

import numpy as np

from .core import Animation, SpriteSet

OUTLINE = (24, 18, 30)
SKIN = (236, 188, 150)
SKIN_SHADE = (198, 140, 110)
HAIR = (60, 40, 28)
CLOTH = (52, 92, 168)
CLOTH_SHADE = (34, 60, 120)
BELT = (150, 98, 40)
BOOT = (70, 48, 36)
EYE = (255, 32, 48)  # the important colour: 2 pixels per frame
LOGICAL = (40, 48)


def _rect(img, x0, y0, x1, y1, color):
    img[max(0, y0):max(0, y1), max(0, x0):max(0, x1), :3] = color
    img[max(0, y0):max(0, y1), max(0, x0):max(0, x1), 3] = 255


def _outline(img):
    alpha = img[..., 3] > 0
    pad = np.pad(alpha, 1)
    edge = alpha & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    img[edge, :3] = OUTLINE


def _blade(img, angle_deg, cx, cy, length=16):
    a = np.radians(angle_deg)
    for i in range(length):
        x = int(round(cx + np.cos(a) * i))
        y = int(round(cy - np.sin(a) * i))
        if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
            v = 150 + int(100 * i / length)
            img[y, x] = (v, v, min(255, v + 12), 255)


def draw(bob=0, leg=0, arm=0, sword=30.0):
    w, h = LOGICAL
    img = np.zeros((h, w, 4), np.uint8)
    top = 8 + bob
    _rect(img, 15, top, 25, top + 9, SKIN)            # head
    _rect(img, 15, top, 25, top + 3, HAIR)            # hair
    _rect(img, 15, top + 6, 25, top + 9, SKIN_SHADE)  # jaw shade
    _rect(img, 13, top + 9, 27, top + 22, CLOTH)      # body
    _rect(img, 13, top + 16, 27, top + 22, CLOTH_SHADE)
    _rect(img, 13, top + 18, 27, top + 20, BELT)
    _rect(img, 15 - leg, top + 22, 19 - leg, top + 31, CLOTH_SHADE)  # legs
    _rect(img, 21 + leg, top + 22, 25 + leg, top + 31, CLOTH_SHADE)
    _rect(img, 14 - leg, 37 + 2, 19 - leg, 37 + 4, BOOT)
    _rect(img, 21 + leg, 37 + 2, 26 + leg, 37 + 4, BOOT)
    _rect(img, 27, top + 10 + arm, 30, top + 18 + arm, SKIN)       # sword arm
    _outline(img)
    img[top + 4, 22, :3] = EYE                         # eye highlight, inside the outline
    img[top + 5, 22, :3] = EYE
    _blade(img, sword, 29, top + 17 + arm)
    return img


def upscale(img: np.ndarray, scale: int) -> np.ndarray:
    return np.repeat(np.repeat(img, scale, 0), scale, 1)


def swordsman(scale: int = 4, noise: int = 0, seed: int = 7) -> SpriteSet:
    idle = [draw(bob=b) for b in (0, 1, 0, -1)]
    run = [draw(bob=b, leg=leg, arm=a) for b, leg, a in ((0, 2, -1), (1, 1, 0), (0, 0, 1), (0, -2, 1), (1, -1, 0), (0, 0, -1))]
    attack = [draw(arm=a, sword=s) for a, s in ((0, 30.0), (-2, 80.0), (-1, 50.0), (1, 0.0), (2, -30.0))]
    rng = np.random.default_rng(seed)

    def finish(frames):
        out = []
        for f in frames:
            big = upscale(f, scale)
            if noise:
                jitter = rng.integers(-noise, noise + 1, size=big.shape[:2] + (3,))
                opaque = big[..., 3] > 0
                rgb = big[..., :3].astype(np.int16)
                rgb[opaque] += jitter[opaque]
                big[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
            out.append(big)
        return out

    return SpriteSet("chr.synthetic.swordsman", [
        Animation("idle", finish(idle), fps=6),
        Animation("run", finish(run), fps=10),
        Animation("attack", finish(attack), fps=12, loop=False),
    ])
