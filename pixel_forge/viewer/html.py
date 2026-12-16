# SPDX-License-Identifier: Apache-2.0
"""The animation comparison page: one self-contained HTML file (no server, no network).

Original and selected candidates play side by side on the source canvas, with overlays a still
image hides: error highlight, source outline, native pixel grid, pivot, colour-change tracking
(pixels that change in the candidate where the source holds still — flicker) and a game
background. Every candidate is in the table; clicking a row adds or removes its column.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..analysis.grid import _edges_for
from ..optimization.frames import foot_pivot
from ..optimization.optimizer import OptimizationResult

TEMPLATE = Path(__file__).resolve().parent / "compare.html"


def _png_uri(frame: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(frame, "RGBA").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def default_shown(result: OptimizationResult, limit: int = 4) -> list[str]:
    shown = ["source"]
    for c in (result.recommended, result.best_quality, result.smallest):
        if c is not None and c.frames is not None and c.id not in shown:
            shown.append(c.id)
    for c in sorted((c for c in result.candidates if c.verdict == "candidate" and c.frames is not None),
                    key=lambda c: c.memory_bytes):
        if len(shown) >= limit:
            break
        if c.id not in shown:
            shown.append(c.id)
    return shown


def render(result: OptimizationResult, input_arg: str = "<input>", shown: list[str] | None = None,
           embed: str = "all") -> str:
    """`embed`: "all" embeds frames of every measured candidate (any column can be opened),
    "shown" only the initially shown ones (smaller file)."""
    sprite_set = result.sprite_set
    shown = shown or default_shown(result)
    uri_cache: dict[int, str] = {}

    def uris(frames: list[np.ndarray]) -> list[str]:
        out = []
        for f in frames:
            key = hash(f.tobytes())
            if key not in uri_cache:
                uri_cache[key] = _png_uri(f)
            out.append(uri_cache[key])
        return out

    candidates = []
    source_frames = {a.name: a.frames for a in sprite_set.animations}
    for c in result.candidates:
        frames = source_frames if c.id == "source" else c.frames
        if frames is not None and (embed == "all" or c.id in shown):
            payload = {name: uris(fs) for name, fs in frames.items()}
        else:
            payload = None
        candidates.append({**c.to_dict(), "frames": payload})
    grid = result.grid
    if grid.is_upscaled:
        xs, ys = _edges_for(grid)
    else:
        xs, ys = list(range(sprite_set.canvas[0] + 1)), list(range(sprite_set.canvas[1] + 1))
    width, height = sprite_set.canvas
    zoom = max(1, min(4, 512 // max(width, height)))
    data = {
        "sprite_set": sprite_set.name,
        "input": input_arg,
        "canvas": [width, height],
        "target": result.config["target_memory_reduction"],
        "animations": [{"name": a.name, "frames": len(a.frames), "fps": a.fps, "loop": a.loop} for a in sprite_set.animations],
        "candidates": candidates,
        "shown": [s for s in shown if any(c["id"] == s and c["frames"] for c in candidates)],
        "recommended": result.recommended.id if result.recommended else None,
        "best_quality": result.best_quality.id if result.best_quality else None,
        "smallest": result.smallest.id if result.smallest else None,
        "astc_encoder": result.to_dict()["astc_encoder"],
        "pivot": list(sprite_set.pivot or foot_pivot(sprite_set.all_frames())),
        "grid": {"xs": xs, "ys": ys},
        "zooms": sorted({1, 2, 4, zoom}),
        "default_zoom": zoom,
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return html.replace("/*__DATA__*/null", payload).replace("__TITLE__", sprite_set.name.replace("<", "&lt;"))


def write(result: OptimizationResult, path: str | Path, input_arg: str = "<input>", embed: str = "all") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(result, input_arg, embed=embed), encoding="utf-8")
    return path
