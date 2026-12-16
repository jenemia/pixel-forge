# SPDX-License-Identifier: Apache-2.0
"""Exported files draw the animation back exactly; the CLI and the comparison page."""
import json

import numpy as np
import pytest
from PIL import Image

from pixel_forge.cli import main
from pixel_forge.compression.tiles import rebuild_index_atlas
from pixel_forge.config import normalize
from pixel_forge.core import load_sprite_set, save_sprite_set
from pixel_forge.exporters.export import export
from pixel_forge.optimization.optimizer import optimize
from pixel_forge.synthetic import swordsman
from pixel_forge.viewer.html import render


def _draw_from_manifest(out, manifest, name, step):
    """What a game draws: the frame's atlas rect at its offset on the logical canvas."""
    atlas = np.array(Image.open(out / "atlas.png").convert("RGBA"))
    lw, lh = manifest["logical_canvas"]
    f = manifest["frames"][manifest["animations"][name]["frames"][step]]
    x, y, w, h = f["rect"]
    ox, oy = f["offset"]
    canvas = np.zeros((lh, lw, 4), np.uint8)
    canvas[oy:oy + h, ox:ox + w] = atlas[y:y + h, x:x + w]
    sx, sy = manifest["draw_scale"]
    return np.repeat(np.repeat(canvas, int(sy), 0), int(sx), 1)


@pytest.mark.parametrize("cid", ["native-p32-sparse_indexed", "source-truecolor-rgba8", "native-p16-indexed"])
def test_exported_manifest_redraws_every_step(tmp_path, cid):
    s = swordsman()
    result = optimize(s, normalize({}))
    cand = result.by_id(cid)
    out = export(result, cand, tmp_path / "x")
    manifest = json.loads((out / "sprite.json").read_text())
    for anim in s.animations:
        for step in range(len(anim.frames)):
            assert np.array_equal(_draw_from_manifest(out, manifest, anim.name, step), cand.frames[anim.name][step])
    if cand.sparse is not None:
        rows, cols = manifest["tiles"]["grid"][1], manifest["tiles"]["grid"][0]
        tile_map = np.fromfile(out / "tilemap.bin", dtype="<u2").reshape(rows, cols)
        assert np.array_equal(tile_map, cand.sparse.tile_map)
        index = np.array(Image.open(out / "index.png"))
        assert np.array_equal(rebuild_index_atlas(cand.sparse, index.shape), index)
    if cand.variant.palette is not None:
        lut = np.array(Image.open(out / "palette.png").convert("RGBA"))[0]
        index = np.array(Image.open(out / "index.png"))
        assert np.array_equal(lut[index], np.array(Image.open(out / "atlas.png").convert("RGBA")))
        assert (out / "shaders" / "palette_lookup.wgsl").is_file()
    tres = next((out / "godot").glob("*.tres")).read_text()
    assert tres.startswith('[gd_resource type="SpriteFrames"') and '&"attack"' in tres
    unity = json.loads(next((out / "unity").glob("*.json")).read_text())
    assert len(unity["frames"]) == len(manifest["frames"])
    bevy = json.loads(next((out / "bevy").glob("*.json")).read_text())
    assert bevy["animations"]["idle"]["indices"] == manifest["animations"]["idle"]["frames"]


def test_sprite_set_folder_round_trip(tmp_path):
    s = swordsman()
    s.pivot = (80.0, 180.0)
    again = load_sprite_set(save_sprite_set(s, tmp_path / "set"))
    assert [a.name for a in again.animations] == ["idle", "run", "attack"]
    assert again.animations[2].fps == 12 and again.animations[2].loop is False
    assert again.pivot == (80.0, 180.0)
    assert all(np.array_equal(a, b) for a, b in zip(again.all_frames(), s.all_frames()))


def test_cli_end_to_end(tmp_path, capsys):
    src, out = tmp_path / "sw", tmp_path / "pf"
    assert main(["demo", str(src)]) == 0
    assert main(["analyze", str(src)]) == 0
    assert main(["optimize", str(src), "--out", str(out), "--export"]) == 0
    printed = capsys.readouterr().out
    assert "추천" in printed
    report = json.loads((out / "report.json").read_text())
    assert report["recommended"]
    assert (out / "export" / "sprite.json").is_file()
    assert (out / "compare.html").read_text().count("data:image/png;base64") > 0
    assert main(["palette-lock", str(src), "--size", "8", "--out", str(tmp_path / "lock.json")]) == 0
    conf = tmp_path / "conf.json"
    conf.write_text(json.dumps({"optimization": {"palette": {"candidates": [8], "lock": str(tmp_path / "lock.json")}}}))
    assert main(["optimize", str(src), "--config", str(conf), "--out", str(tmp_path / "pf2")]) == 0
    locked = json.loads((tmp_path / "pf2" / "report.json").read_text())
    assert any("locked" in c["id"] for c in locked["candidates"])
    assert main(["verify", str(out / "report.json"), str(out / "report.json")]) == 0


def test_yaml_config_like_the_plan(tmp_path):
    pytest.importorskip("yaml")
    from pixel_forge.config import load_config
    path = tmp_path / "opt.yaml"
    path.write_text("""optimization:
  target_memory_reduction: 90
  preserve: {silhouette: true, pivot: true, animation_timing: true}
  palette:
    candidates: [16, 32, 48, 64, 128, 256]
  resolution:
    detect_native_pixel_grid: true
  compression:
    candidates: [rgba8, indexed, sparse_indexed, astc_4x4]
""")
    conf = load_config(path)
    assert conf["palette"]["candidates"] == [16, 32, 48, 64, 128, 256]
    assert conf["compression"]["candidates"] == ["rgba8", "indexed", "sparse_indexed", "astc_4x4"]


def test_bad_config_is_refused():
    with pytest.raises(ValueError):
        normalize({"compression": {"candidates": ["bc7"]}})
    with pytest.raises(ValueError):
        normalize({"target_memory_reduction": 120})


def test_compare_page_embeds_data_safely():
    s = swordsman()
    s.name = "</script><b>x"
    page = render(optimize(s, normalize({})))
    assert "</script><b>" not in page
    assert '"recommended":' in page
