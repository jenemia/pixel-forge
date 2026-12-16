# SPDX-License-Identifier: Apache-2.0
"""Swappable palette selection, mapping, important-colour protection and the lock file."""
import json

import numpy as np
import pytest

from pixel_forge.palette.colorspace import DISTANCES, delta_e, oklab_to_srgb, pairwise, srgb_to_oklab
from pixel_forge.palette.lock import load_lock, write_lock
from pixel_forge.palette.quantize import (
    MAX_INDEXED, QUANTIZERS, build_palette, color_stats, quantize_frames,
)
from pixel_forge.synthetic import EYE, swordsman


def test_oklab_round_trip():
    rgb = np.array([[0, 0, 0], [255, 255, 255], [255, 32, 48], [12, 200, 90]], float)
    assert np.allclose(oklab_to_srgb(srgb_to_oklab(rgb)), rgb, atol=1e-6)
    assert delta_e(np.array([255, 0, 0]), np.array([255, 0, 0])) == 0


@pytest.mark.parametrize("distance", DISTANCES)
def test_every_distance_finds_the_identical_colour(distance):
    pal = np.array([[0, 0, 0], [255, 32, 48], [250, 250, 250]], np.uint8)
    assert pairwise(distance)(pal, pal).argmin(1).tolist() == [0, 1, 2]


def test_a_set_that_fits_gets_its_own_colours_losslessly():
    frames = swordsman().all_frames()
    stats = color_stats(frames)
    palette = build_palette(stats, 64)
    assert palette.lossless and len(palette) == stats.unique
    rgba, index = quantize_frames(frames, palette)
    assert all(np.array_equal(a, b) for a, b in zip(rgba, frames))
    assert all(i.max() <= len(palette) for i in index)
    assert all(np.array_equal(i == 0, f[..., 3] < 128) for i, f in zip(index, frames))


@pytest.mark.parametrize("algorithm", [a for a in QUANTIZERS if a != "exact"])
@pytest.mark.parametrize("size", [4, 16, 48])
def test_quantizers_respect_the_size(algorithm, size):
    stats = color_stats(swordsman(noise=10).all_frames())
    palette = build_palette(stats, size, algorithm, auto_protect=False)
    assert 1 <= len(palette) <= size
    assert len(np.unique(palette.colors, axis=0)) == len(palette)


def test_a_two_pixel_eye_loses_its_colour_without_protection_and_keeps_it_with():
    stats = color_stats(swordsman(noise=6).all_frames())
    plain = build_palette(stats, 6, auto_protect=False)
    kept = build_palette(stats, 6, auto_protect=True)
    eye = np.array([EYE], np.uint8)
    err_plain = delta_e(eye, plain.colors).min()
    err_kept = delta_e(eye, kept.colors).min()
    assert err_plain > 0.08
    assert err_kept < 0.05
    assert kept.protected


def test_named_protected_colours_always_get_a_slot():
    stats = color_stats(swordsman().all_frames())
    palette = build_palette(stats, 4, protect=[(1, 2, 3)], auto_protect=False)
    assert (1, 2, 3) in [tuple(c) for c in palette.colors]


def test_palette_size_is_capped_for_an_8bit_index_texture():
    with pytest.raises(ValueError):
        build_palette(color_stats(swordsman().all_frames()), MAX_INDEXED + 1)


def test_lock_round_trip_is_sprite_gen_compatible(tmp_path):
    palette = build_palette(color_stats(swordsman(noise=6).all_frames()), 16)
    path = write_lock(tmp_path / "palette.lock.json", palette, "test")
    data = json.loads(path.read_text())
    assert data["kind"] == "sprite-gen-palette-lock" and len(data["colors"]) == len(palette)
    again = load_lock(path)
    assert np.array_equal(again.colors, palette.colors)
    assert again.algorithm.startswith("locked")
