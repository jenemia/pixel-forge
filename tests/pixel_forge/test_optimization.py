# SPDX-License-Identifier: Apache-2.0
"""Trim, de-duplication, pivots, atlas packing, texture formats and transparent tiles."""
import numpy as np
import pytest

from pixel_forge.compression.formats import FORMATS, get_format
from pixel_forge.compression.tiles import rebuild_index_atlas, sparse_tiles
from pixel_forge.optimization.frames import dedupe, foot_pivot, trim, untrim
from pixel_forge.optimization.pack import compose, pack
from pixel_forge.synthetic import draw, swordsman


def test_trim_then_untrim_is_the_frame():
    frame = draw(leg=2)
    t = trim(frame)
    assert t.size[0] < frame.shape[1] and t.size[1] < frame.shape[0]
    assert np.array_equal(untrim(t), frame)
    empty = trim(np.zeros((8, 8, 4), np.uint8))
    assert empty.size == (0, 0) and not untrim(empty).any()


def test_dedupe_keeps_every_step_and_stores_repeats_once():
    s = swordsman()
    dd = dedupe({a.name: [trim(f) for f in a.frames] for a in s.animations})
    assert dd.sequence["idle"] == [0, 1, 0, 2]
    assert dd.duplicates == 2
    assert sum(len(v) for v in dd.sequence.values()) == s.frame_count()


def test_near_duplicate_merge_is_opt_in():
    a = draw()
    b = a.copy()
    b[20, 20, :3] = 255 - b[20, 20, :3]
    frames = {"x": [trim(a), trim(b)]}
    assert dedupe(frames).duplicates == 0
    assert dedupe(frames, tolerance=0.01).duplicates == 1


def test_foot_pivot_is_on_the_baseline_between_the_feet():
    px, py = foot_pivot([draw()])
    alpha = draw()[..., 3] > 0
    assert py == np.nonzero(alpha.any(1))[0].max() + 1
    assert 14 <= px <= 26


@pytest.mark.parametrize("pot", [False, True])
def test_packing_never_overlaps_and_stays_inside(pot):
    rng = np.random.default_rng(1)
    sizes = [(int(w), int(h)) for w, h in rng.integers(1, 60, size=(40, 2))] + [(0, 0)]
    p = pack(sizes, padding=1, power_of_two=pot)
    rects = p.rects
    assert rects[-1] is None
    occupied = np.zeros((p.height, p.width), int)
    for r, (w, h) in zip(rects[:-1], sizes[:-1]):
        assert (r.w, r.h) == (w, h)
        assert r.x + r.w <= p.width and r.y + r.h <= p.height
        occupied[r.y:r.y + r.h, r.x:r.x + r.w] += 1
    assert occupied.max() == 1
    if pot:
        assert p.width & (p.width - 1) == 0 and p.height & (p.height - 1) == 0


def test_compose_places_pixels_where_the_rects_say():
    imgs = [np.full((3, 2, 4), 9, np.uint8), np.full((1, 5, 4), 7, np.uint8)]
    p = pack([(2, 3), (5, 1)], padding=0)
    atlas = compose(imgs, p)
    for img, r in zip(imgs, p.rects):
        assert np.array_equal(atlas[r.y:r.y + r.h, r.x:r.x + r.w], img)


def test_texture_sizes():
    assert get_format("rgba8").texture_bytes(160, 192) == 160 * 192 * 4
    assert get_format("indexed").texture_bytes(10, 10) == 100
    assert get_format("astc_4x4").texture_bytes(5, 5) == 4 * 16
    assert get_format("astc_8x8").texture_bytes(16, 16) == 4 * 16
    assert get_format("rgba8").texture_bytes(4, 4, mipmaps=True) == (16 + 4 + 1) * 4
    assert {"rgba8", "indexed", "sparse_indexed", "astc_4x4", "astc_6x6", "etc2_rgba8"} <= set(FORMATS)


def test_sparse_tiles_drop_air_and_rebuild_exactly():
    index = np.zeros((40, 50), np.uint8)
    index[3:12, 5:9] = 3
    index[16:24, 40:48] = 3  # one full tile ...
    index[24:32, 40:48] = 3  # ... and its twin
    sp = sparse_tiles(index, 8)
    assert sp.repeated >= 1
    assert sp.empty > 0
    assert np.array_equal(rebuild_index_atlas(sp, index.shape), index)
    assert sp.memory_bytes < index.size + 1024 + sp.tile_map.size * 2 + index.size
