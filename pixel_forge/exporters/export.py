# SPDX-License-Identifier: Apache-2.0
"""Write a chosen candidate as game-ready files.

Always:
  atlas.png             RGBA atlas (for paletted candidates: the palette colours — a fallback and preview)
  sprite.json           the PixelForge manifest: frames (atlas rect, trim offset, local pivot),
                        animations (unique-frame sequences, fps, loop), canvas, draw scale, memory
Paletted candidates:
  index.png             R8 palette-index atlas (0 = transparent, i = palette.png[i])
  palette.png           256x1 RGBA8 LUT
  palette.lock.json     the palette, lockable for the next run (sprite-gen lock format)
  shaders/              reference palette-lookup shaders (WGSL for Bevy, gdshader for Godot)
sparse_indexed:
  tiles.png             R8 atlas of the unique non-empty tiles
  tilemap.bin           little-endian uint16 per atlas tile (0 = empty, n = tile n-1), described in sprite.json
rgb_tiles / indexed_tiles:
  atlas.pft             the 8x8 visible-pixel tile file (compression/tilecodec.py): a 20-byte header,
                        offset table, masks, colour records, palette; its byte ledger in sprite.json
ASTC with an encoder:   atlas.astc
Engines (`engines`):    godot/<name>.tres (SpriteFrames), bevy/<name>.atlas.json (TextureAtlasLayout
                        rects + animations), unity/<name>.json (TexturePacker JSON-Hash, which Unity's
                        and most engines' importers read)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..analysis.grid import _edges_for
from ..compression import astc, tilecodec
from ..compression.formats import get_format
from ..optimization.frames import foot_pivot
from ..optimization.optimizer import Candidate, OptimizationResult
from ..palette.lock import write_lock

ENGINES = ("godot", "bevy", "unity")
SHADER_DIR = Path(__file__).resolve().parent / "shaders"


def _to_logical(value: float, edges: list[int]) -> float:
    for i in range(len(edges) - 1):
        if value < edges[i + 1] or i == len(edges) - 2:
            span = max(1, edges[i + 1] - edges[i])
            return i + (value - edges[i]) / span
    return float(len(edges) - 1)


def build_manifest(result: OptimizationResult, cand: Candidate) -> dict:
    variant = cand.variant
    sprite_set = result.sprite_set
    width, height = sprite_set.canvas
    pivot = sprite_set.pivot or foot_pivot(sprite_set.all_frames())
    if variant.grid is not None:
        xs, ys = _edges_for(variant.grid)
        lpivot = (_to_logical(pivot[0], xs), _to_logical(pivot[1], ys))
        logical = (len(xs) - 1, len(ys) - 1)
    else:
        lpivot, logical = pivot, (width, height)
    scale = (width / logical[0], height / logical[1])
    frames = []
    for uid, u in enumerate(variant.dedupe.unique):
        rect = variant.packing.rects[uid]
        frames.append({
            "id": uid,
            "rect": [rect.x, rect.y, rect.w, rect.h] if rect else [0, 0, 0, 0],
            "offset": list(u.offset),
            "pivot": [round(lpivot[0] - u.offset[0], 4), round(lpivot[1] - u.offset[1], 4)],
        })
    textures = {"atlas": "atlas.png"}
    if variant.palette is not None:
        textures.update({"index": "index.png", "palette": "palette.png"})
    if cand.sparse is not None:
        textures.update({"tiles": "tiles.png", "tilemap": "tilemap.bin"})
    manifest = {
        "kind": "pixel-forge-sprite",
        "version": 1,
        "name": sprite_set.name,
        "candidate": cand.id,
        "label": cand.label,
        "format": cand.format,
        "memory_bytes": cand.memory_bytes,
        "reduction_percent": round(cand.reduction, 3),
        "source_canvas": [width, height],
        "logical_canvas": list(logical),
        "draw_scale": [round(scale[0], 6), round(scale[1], 6)],
        "pivot": [round(lpivot[0], 4), round(lpivot[1], 4)],
        "pivot_source": [round(pivot[0], 4), round(pivot[1], 4)],
        "atlas_size": [variant.packing.width, variant.packing.height],
        "textures": textures,
        "frames": frames,
        "animations": {a.name: {"fps": a.fps, "loop": a.loop, "frames": variant.dedupe.sequence[a.name]}
                       for a in sprite_set.animations},
        "quality": cand.quality.to_dict(),
    }
    if variant.palette is not None:
        manifest["palette"] = variant.palette.to_dict()
        manifest["palette"]["index_zero"] = "transparent"
    if cand.sparse is not None:
        manifest["tiles"] = cand.sparse.to_dict()
        manifest["tiles"]["tilemap_layout"] = "uint16 little-endian, row-major, (rows, columns) = grid[1], grid[0]"
    return manifest


def _save_gray(path: Path, data: np.ndarray) -> None:
    Image.fromarray(data.astype(np.uint8), "L").save(path)


def export(result: OptimizationResult, cand: Candidate, out: str | Path, engines: tuple[str, ...] = ENGINES) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    variant = cand.variant
    if variant is None:
        raise ValueError("the source baseline is not an exportable candidate")
    Image.fromarray(variant.atlas, "RGBA").save(out / "atlas.png")
    manifest = build_manifest(result, cand)

    if variant.palette is not None:
        _save_gray(out / "index.png", variant.index_atlas)
        lut = np.zeros((1, 256, 4), np.uint8)
        lut[0, 1:1 + len(variant.palette), :3] = variant.palette.colors
        lut[0, 1:1 + len(variant.palette), 3] = 255
        Image.fromarray(lut, "RGBA").save(out / "palette.png")
        write_lock(out / "palette.lock.json", variant.palette, f"pixel-forge {cand.id}")
        shaders = out / "shaders"
        shaders.mkdir(exist_ok=True)
        for src in sorted(SHADER_DIR.iterdir()):
            if src.is_file():
                (shaders / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    if cand.sparse is not None:
        _save_gray(out / "tiles.png", cand.sparse.tile_texture)
        cand.sparse.tile_map.astype("<u2").tofile(out / "tilemap.bin")
    fmt = get_format(cand.format)
    if fmt.tile_codec:
        if cand.format == "rgb_tiles":
            blob = tilecodec.encode_rgb_pages(variant.atlas)
        else:
            idx = variant.index_atlas
            blob = tilecodec.encode_indexed_pages(idx.astype(np.int16) - 1, idx > 0, variant.palette.colors)
        (out / "atlas.pft").write_bytes(blob.to_bytes())
        manifest["textures"]["tiles_file"] = "atlas.pft"
        manifest["tiles_file"] = {**blob.ledger(), "layout": "docs/pixel-forge.md, 8x8 tile format",
                                  "index": "palette entry i = palette.colors[i]" if blob.mode == "indexed" else None}
    if cand.format.startswith("astc_"):
        manifest["textures"]["astc"] = "atlas.astc" if astc.encode(out / "atlas.png", out / "atlas.astc", fmt.block) else None

    (out / "sprite.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for engine in engines:
        {"godot": _godot, "bevy": _bevy, "unity": _unity}[engine](manifest, out)
    return out


# ----------------------------------------------------------------------------- engines

def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)


def _godot(m: dict, out: Path) -> None:
    d = out / "godot"
    d.mkdir(exist_ok=True)
    lw, lh = m["logical_canvas"]
    lines = [f'[gd_resource type="SpriteFrames" load_steps={len(m["frames"]) + 2} format=3]', "",
             '[ext_resource type="Texture2D" path="res://atlas.png" id="1_atlas"]', ""]
    for f in m["frames"]:
        x, y, w, h = f["rect"]
        ox, oy = f["offset"]
        lines += [f'[sub_resource type="AtlasTexture" id="AtlasTexture_{f["id"]}"]', 'atlas = ExtResource("1_atlas")',
                  f"region = Rect2({x}, {y}, {w}, {h})", f"margin = Rect2({ox}, {oy}, {lw - w}, {lh - h})",
                  "filter_clip = true", ""]
    anims = []
    for name, a in m["animations"].items():
        frames = ", ".join(f'{{"duration": 1.0, "texture": SubResource("AtlasTexture_{i}")}}' for i in a["frames"])
        anims.append(f'{{"frames": [{frames}], "loop": {"true" if a["loop"] else "false"}, '
                     f'"name": &"{name}", "speed": {float(a["fps"])}}}')
    px, py = m["pivot"]
    lines += ["[resource]",
              f"; AnimatedSprite2D: centered = true, offset = Vector2({lw / 2 - px}, {lh / 2 - py}), "
              f"scale = Vector2({m['draw_scale'][0]}, {m['draw_scale'][1]}), texture_filter = nearest",
              "animations = [" + ", ".join(anims) + "]", ""]
    (d / f"{_safe(m['name'])}.tres").write_text("\n".join(lines), encoding="utf-8")


def _bevy(m: dict, out: Path) -> None:
    d = out / "bevy"
    d.mkdir(exist_ok=True)
    data = {
        "texture": "atlas.png",
        "size": m["atlas_size"],
        "textures": [{"min": f["rect"][:2], "max": [f["rect"][0] + f["rect"][2], f["rect"][1] + f["rect"][3]]}
                     for f in m["frames"]],
        "offsets": [f["offset"] for f in m["frames"]],
        "anchors": [f["pivot"] for f in m["frames"]],
        "logical_canvas": m["logical_canvas"],
        "draw_scale": m["draw_scale"],
        "animations": {k: {"indices": v["frames"], "fps": v["fps"], "looping": v["loop"]} for k, v in m["animations"].items()},
        "palette": {"index": m["textures"].get("index"), "lut": m["textures"].get("palette")},
    }
    (d / f"{_safe(m['name'])}.atlas.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _unity(m: dict, out: Path) -> None:
    d = out / "unity"
    d.mkdir(exist_ok=True)
    lw, lh = m["logical_canvas"]
    px, py = m["pivot"]
    frames = {}
    for f in m["frames"]:
        x, y, w, h = f["rect"]
        ox, oy = f["offset"]
        frames[f"{_safe(m['name'])}_{f['id']:03d}"] = {
            "frame": {"x": x, "y": y, "w": w, "h": h}, "rotated": False, "trimmed": True,
            "spriteSourceSize": {"x": ox, "y": oy, "w": w, "h": h}, "sourceSize": {"w": lw, "h": lh},
            "pivot": {"x": round(px / lw, 6), "y": round(py / lh, 6)},
        }
    names = list(frames)
    data = {"frames": frames,
            "animations": {k: [names[i] for i in v["frames"]] for k, v in m["animations"].items()},
            "meta": {"app": "pixel-forge", "image": "atlas.png", "format": "RGBA8888",
                     "size": {"w": m["atlas_size"][0], "h": m["atlas_size"][1]}, "scale": "1",
                     "pivotOrigin": "top-left, normalised to sourceSize",
                     "pixelsPerUnitHint": lh}}
    (d / f"{_safe(m['name'])}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
