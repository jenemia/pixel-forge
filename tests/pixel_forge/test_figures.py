# SPDX-License-Identifier: Apache-2.0
"""The tile candidates in an optimization, lossless mode, the results CSV and the figures."""
import csv

import numpy as np
from PIL import Image

from pixel_forge.analysis import figures
from pixel_forge.cli import main
from pixel_forge.config import normalize
from pixel_forge.core import load_sprite_set
from pixel_forge.optimization.optimizer import optimize
from pixel_forge.synthetic import swordsman

CONF = {"palette": {"candidates": [8, 64]}, "compression": {"candidates": ["rgba8", "rgb_tiles", "indexed_tiles"]},
        "resolution": {"detect_native_pixel_grid": False}}


def test_tile_candidates_carry_their_ledger_and_two_separate_errors():
    result = optimize(swordsman(scale=2), normalize(CONF))
    rgb = result.by_id("source-truecolor-rgb_tiles")
    assert rgb.details["pixels"]["visible_equal"] and rgb.quality.grade == "lossless"
    assert rgb.memory_bytes == rgb.details["tiles"]["bytes"] == rgb.details["bytes"]["gpu_estimate"]
    assert rgb.details["bytes"]["device_measured"] is None
    small = result.by_id("source-p8-indexed_tiles")
    assert small.details["roundtrip"]["visible_equal"]           # storage lost nothing
    assert not small.details["pixels"]["visible_equal"]          # the 8-colour palette did
    assert small.details["tiles"]["palette"] == 8 * 4


def test_lossless_request_never_recommends_a_changed_screen():
    result = optimize(swordsman(scale=2), normalize({**CONF, "target_memory_reduction": 50, "lossless": True}))
    assert result.by_id("source-p8-indexed_tiles").verdict == "changed"
    assert result.recommended is not None and result.recommended.details["pixels"]["visible_equal"]


def test_partial_alpha_skips_rgb_tiles_and_says_why():
    s = swordsman(scale=1)
    s.animations[0].frames[0][0, 0] = (5, 5, 5, 100)
    result = optimize(s, normalize(CONF))
    assert any("partially transparent" in k["reason"] for k in result.skipped)
    assert all(c.format != "rgb_tiles" for c in result.candidates)


def test_figure_cli_writes_picture_chart_and_csv_from_a_gif(tmp_path):
    s = swordsman(scale=1)
    frames = [Image.fromarray(f, "RGBA") for f in s.all_frames()]
    gif = tmp_path / "hero.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100, disposal=2)
    loaded = load_sprite_set(gif)
    assert loaded.frame_count() == len(frames) and loaded.animations[0].fps == 10
    out = tmp_path / "fig.png"
    assert main(["figure", str(gif), "--frames", "0,3", "--out", str(out),
                 "--chart", str(tmp_path / "bars.png"), "--csv", str(tmp_path / "r.csv")]) == 0
    assert Image.open(out).size[0] > 100 and (tmp_path / "bars.png").is_file()
    rows = list(csv.DictReader((tmp_path / "r.csv").open(encoding="utf-8")))
    assert rows[0]["id"] == "source" and any(r["format"] == "rgb_tiles" for r in rows)


def test_ascii_labels_name_palette_and_format():
    result = optimize(swordsman(scale=2), normalize(CONF))
    assert figures.ascii_label(result.by_id("source-p8-indexed_tiles")) == "8 colours, indexed tiles"
    assert figures.ascii_label(result.by_id("source")) == "source (RGBA8 per frame)"
    assert np.array_equal(result.by_id("source-truecolor-rgba8").frames["idle"][0], swordsman(scale=2).animations[0].frames[0])
