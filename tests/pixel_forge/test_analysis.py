# SPDX-License-Identifier: Apache-2.0
"""Native pixel grid detection and the restore/expand round trip."""
import numpy as np
import pytest

from pixel_forge.analysis.grid import detect_native_grid, expand_to_canvas, restore_logical
from pixel_forge.analysis.report import analyze
from pixel_forge.synthetic import LOGICAL, draw, swordsman, upscale


def test_exact_lattice_restores_the_logical_art_byte_for_byte():
    logical = draw(bob=1, leg=1)
    big = upscale(logical, 4)
    grid = detect_native_grid([big])
    assert (grid.scale_x, grid.scale_y, grid.exact, grid.method) == (4.0, 4.0, True, "exact-lattice")
    assert grid.logical == LOGICAL
    assert np.array_equal(restore_logical(big, grid), logical)
    assert np.array_equal(expand_to_canvas(restore_logical(big, grid), grid), big)


def test_exact_lattice_finds_a_phase_shifted_grid_and_partial_border_blocks():
    big = upscale(draw(), 3)
    shifted = np.zeros((big.shape[0] + 2, big.shape[1] + 1, 4), np.uint8)
    shifted[2:, 1:] = big  # the grid now starts at (1, 2), border blocks are partial
    grid = detect_native_grid([shifted])
    assert (grid.scale_x, grid.scale_y) == (3.0, 3.0)
    assert (grid.phase_x, grid.phase_y) == (1.0, 2.0)
    assert np.array_equal(expand_to_canvas(restore_logical(shifted, grid), grid), shifted)


def test_unscaled_art_is_left_alone():
    frame = draw()
    grid = detect_native_grid([frame], allow_measured=False)
    assert not grid.is_upscaled
    assert np.array_equal(restore_logical(frame, grid), frame)


@pytest.mark.parametrize("noise", [3, 8])
def test_tolerant_lattice_holds_the_true_scale_under_colour_noise(noise):
    sprite_set = swordsman(scale=4, noise=noise)
    grid = detect_native_grid(sprite_set.all_frames())
    assert grid.method == "tolerant-lattice"
    assert (grid.scale_x, grid.scale_y) == (4.0, 4.0)
    restored = restore_logical(sprite_set.animations[0].frames[0], grid)
    assert restored.shape[:2] == (LOGICAL[1], LOGICAL[0])
    # the block median removes the noise: the restored eye is the drawn eye colour within the noise
    clean = draw()
    opaque = clean[..., 3] > 0
    assert np.abs(restored[opaque, :3].astype(int) - clean[opaque, :3].astype(int)).max() <= noise


def test_analyze_reports_waste():
    report = analyze(swordsman())
    assert report["frames"] == 15
    assert report["native_grid"]["scale_x"] == 4.0
    assert report["frames_detail"]["duplicates"] == 2  # idle frames 0 and 2
    assert report["memory"]["trimmed_unique_rgba8_bytes"] < report["memory"]["baseline_rgba8_bytes"]
    assert 0.5 < report["tiles"]["empty_share"] < 1.0
