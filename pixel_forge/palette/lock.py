# SPDX-License-Identifier: Apache-2.0
"""Permanent palette locks, in sprite-gen's `palette.lock.json` format.

A locked palette is the single truth for a character: re-running the optimizer, adding an
animation or regenerating a frame never re-votes the colours, so shipped frames do not drift.
The file is the same shape sprite-gen writes (`kind: sprite-gen-palette-lock`, `colors`), so a
sprite-gen run's lock can be handed to PixelForge as it is and the other way round.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .quantize import MAX_INDEXED, Palette

LOCK_KIND = "sprite-gen-palette-lock"


def load_lock(path: str | Path, distance: str = "oklab") -> Palette:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("kind") != LOCK_KIND:
        raise ValueError(f"{path} is not a palette lock (kind {data.get('kind')!r})")
    colors = np.array([[int(v) for v in c[:3]] for c in data["colors"]], dtype=np.uint8).reshape(-1, 3)
    if not 0 < len(colors) <= MAX_INDEXED:
        raise ValueError(f"{path} holds {len(colors)} colours; a lock holds 1..{MAX_INDEXED}")
    protected = [tuple(int(v) for v in c) for c in data.get("protected", [])]
    return Palette(colors, f"locked:{data.get('algorithm', 'unknown')}", data.get("distance", distance), protected)


def write_lock(path: str | Path, palette: Palette, source: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({
        "kind": LOCK_KIND,
        "source": source,
        "algorithm": palette.algorithm,
        "distance": palette.distance,
        "protected": [list(c) for c in palette.protected],
        "colors": [[int(v) for v in c] for c in palette.colors],
    }, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path
