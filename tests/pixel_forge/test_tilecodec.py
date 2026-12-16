# SPDX-License-Identifier: Apache-2.0
"""The design note's checks (docs/pixel-forge.md, "검증 사례" A3-A6): the 8x8 tile format and its reference
decoder (A3-A6), the PerfectPixel weighted distance, the pixel counts, trim/restore and pivots."""
import struct

import numpy as np
import pytest

from pixel_forge.compression import tilecodec as tc
from pixel_forge.optimization.frames import TrimmedFrame, dedupe, trim, trimmed_pivot, untrim, verify_restore
from pixel_forge.palette.colorspace import pairwise
from pixel_forge.palette.quantize import Palette, quantize_frames
from pixel_forge.quality.metrics import pixel_diff


def _sprite(w, h, seed=0, fill=0.5):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 4), np.uint8)
    vis = rng.random((h, w)) < fill
    img[vis, :3] = rng.integers(0, 256, (int(vis.sum()), 3))
    img[vis, 3] = 255
    return img


# ----------------------------------------------------------------------------- layout

def test_a_single_pixel_tile_is_laid_out_as_the_note_says():
    img = np.zeros((8, 16, 4), np.uint8)
    img[2, 3] = (10, 20, 30, 255)          # tile 0, row 2, column 3
    blob = tc.encode_rgb(img)
    assert struct.unpack("<2H", blob.table) == (0, tc.EMPTY)
    assert blob.masks == bytes([0, 0, 1 << 3, 0, 0, 0, 0, 0])   # lowest bit = column 0
    assert blob.data == bytes([10, 20, 30]) + bytes(13)          # one record padded to 16
    assert blob.ledger() == {"mode": "rgb", "tiles": 2, "filled_tiles": 1, "table": 4, "masks": 8,
                             "data": 16, "palette": 0, "bytes": 28, "header": tc.HEADER_BYTES}


def test_offsets_count_alignment_units_from_the_start_of_the_data():
    img = np.zeros((8, 24, 4), np.uint8)
    img[:, :8] = (1, 2, 3, 255)            # 64 px = 192 B = 12 units of 16
    img[0, 8] = (4, 5, 6, 255)             # 1 px = 1 unit
    img[0, 16] = (7, 8, 9, 255)
    blob = tc.encode_rgb(img)
    assert struct.unpack("<3H", blob.table) == (0, 12, 13)
    idx = tc.encode_indexed(np.ones((8, 24), np.uint8), img[..., 3] == 255, np.zeros((2, 3), np.uint8))
    assert struct.unpack("<3H", idx.table) == (0, 16, 17)   # 64 indices = 16 units of 4


# ----------------------------------------------------------------------------- A3: alpha

def test_a3_partial_alpha_keeps_the_rgba_path():
    img = np.zeros((4, 4, 4), np.uint8)
    for i, a in enumerate((0, 127, 128, 255)):
        img[0, i] = (200, 100, 50, a)
    with pytest.raises(tc.NotBinaryAlpha, match="2 partially transparent"):
        tc.encode_rgb(img)
    img[0, 1, 3], img[0, 2, 3] = 0, 255   # binarised: decodes with identical alpha
    out = tc.decode(tc.encode_rgb(img))
    assert np.array_equal(out[..., 3], img[..., 3])


def test_a3_a_one_pixel_line_survives_exactly():
    img = np.zeros((9, 11, 4), np.uint8)
    img[4, :] = (255, 255, 255, 255)
    img[:, 5] = (0, 0, 0, 255)
    assert np.array_equal(tc.decode(tc.encode_rgb(img)), img)


# ----------------------------------------------------------------------------- A4: round trip

@pytest.mark.parametrize("size", [(9, 11), (1, 1), (8, 8), (17, 23), (64, 40)])
def test_a4_round_trip_matches_every_visible_pixel_and_alpha(size):
    w, h = size
    img = _sprite(w, h, seed=w * h)
    img[img[..., 3] == 0, :3] = 77     # hidden RGB under alpha 0
    out = tc.decode(tc.encode_rgb(img))
    assert out.shape == img.shape
    assert tc.visible_equal(out, img)
    assert np.all(out[img[..., 3] == 0] == 0)   # hidden RGB is not stored


def test_a4_empty_and_repeated_frames_on_an_atlas():
    frames = [np.zeros((11, 9, 4), np.uint8), _sprite(9, 11, 1), _sprite(9, 11, 1), _sprite(9, 11, 2)]
    atlas = np.concatenate(frames, axis=1)
    blob = tc.encode_rgb(atlas)
    out = tc.decode(blob)
    for k, f in enumerate(frames):
        assert np.array_equal(out[:, 9 * k:9 * (k + 1)], f)
    assert struct.unpack("<10H", blob.table)[0] == tc.EMPTY


def test_a4_indexed_round_trip_and_palette_bytes():
    rng = np.random.default_rng(3)
    pal = rng.integers(0, 256, (20, 3)).astype(np.uint8)
    vis = rng.random((13, 21)) < 0.6
    index = rng.integers(0, 20, (13, 21))
    blob = tc.encode_indexed(index, vis, pal)
    out = tc.decode(blob)
    assert np.array_equal(out[vis, :3], pal[index[vis]]) and np.all(out[~vis] == 0)
    assert blob.ledger()["palette"] == 20 * 4
    rgba = out.copy()
    again = tc.encode_indexed_rgba(rgba, pal)
    assert np.array_equal(tc.decode(again), out)


def test_a4_file_bytes_read_back():
    img = _sprite(30, 19, 7)
    blob = tc.encode_rgb(img)
    raw = blob.to_bytes()
    assert len(raw) == tc.HEADER_BYTES + blob.nbytes
    assert np.array_equal(tc.decode(tc.TileBlob.from_bytes(raw)), tc.decode(blob))


def test_a4_pages_split_a_large_image_and_decode_whole():
    img = _sprite(256, 2000, 5, fill=0.9)     # ~8000 filled tiles x 11 units: past one table
    with pytest.raises(tc.TileFormatError, match="does not fit uint16"):
        tc.encode_rgb(img)
    pages = tc.encode_rgb_pages(img)
    assert len(pages.pages) > 1 and all(y % tc.TILE == 0 for y, _ in pages.pages)
    assert tc.visible_equal(tc.decode_pages(pages), img)
    back = tc.TilePages.from_bytes(pages.to_bytes())
    assert tc.visible_equal(tc.decode_pages(back), img)
    assert pages.ledger()["bytes"] == sum(b.nbytes for _, b in pages.pages)


# ----------------------------------------------------------------------------- A5: bad data

def test_a5_index_past_the_palette_is_refused():
    blob = tc.encode_indexed(np.full((8, 8), 3), np.ones((8, 8), bool), np.zeros((4, 3), np.uint8))
    short = tc.TileBlob(blob.mode, blob.width, blob.height, blob.table, blob.masks, blob.data, blob.palette[:8])
    with pytest.raises(tc.TileFormatError, match="index 3 is past the 2-entry palette"):
        tc.decode(short)
    with pytest.raises(tc.TileFormatError, match="past the"):
        tc.encode_indexed(np.full((8, 8), 9), np.ones((8, 8), bool), np.zeros((4, 3), np.uint8))


def test_a5_truncated_data_masks_and_table_are_refused_with_a_reason():
    blob = tc.encode_rgb(_sprite(16, 16, 9, fill=1.0))
    cut = tc.TileBlob(blob.mode, blob.width, blob.height, blob.table, blob.masks, blob.data[:-20])
    with pytest.raises(tc.TileFormatError, match="tile 3 .*data ends at"):
        tc.decode(cut)
    with pytest.raises(tc.TileFormatError, match="mask 3 is truncated"):
        tc.decode(tc.TileBlob(blob.mode, blob.width, blob.height, blob.table, blob.masks[:-8], blob.data))
    with pytest.raises(tc.TileFormatError, match="table holds"):
        tc.decode(tc.TileBlob(blob.mode, blob.width, blob.height, blob.table[:-2], blob.masks, blob.data))
    with pytest.raises(tc.TileFormatError, match="truncated"):
        tc.TileBlob.from_bytes(blob.to_bytes()[:-5])
    bad = bytearray(blob.table)
    bad[0:2] = struct.pack("<H", 60000)
    with pytest.raises(tc.TileFormatError, match="record at byte 960000"):
        tc.decode(tc.TileBlob(blob.mode, blob.width, blob.height, bytes(bad), blob.masks, blob.data))


def test_a5_a_failed_decode_leaves_the_input_untouched():
    blob = tc.encode_rgb(_sprite(16, 8, 4, fill=1.0))
    before = blob.to_bytes()
    with pytest.raises(tc.TileFormatError):
        tc.decode(tc.TileBlob(blob.mode, blob.width, blob.height, blob.table, blob.masks, blob.data[:3]))
    assert blob.to_bytes() == before


# ----------------------------------------------------------------------------- A6: bytes by hand

def test_a6_ledger_matches_a_hand_count():
    img = np.zeros((10, 20, 4), np.uint8)       # 3x2 tiles
    img[0:8, 0:8] = (9, 9, 9, 255)              # tile (0,0): 64 px
    img[9, 19] = (1, 1, 1, 255)                 # tile (1,2): 1 px
    rgb = tc.encode_rgb(img).ledger()
    assert (rgb["table"], rgb["masks"], rgb["data"]) == (6 * 2, 2 * 8, 192 + 16)
    idx = tc.encode_indexed_rgba(img, np.array([[9, 9, 9], [1, 1, 1]], np.uint8)).ledger()
    assert (idx["table"], idx["masks"], idx["data"], idx["palette"]) == (12, 16, 64 + 4, 8)
    assert idx["bytes"] == 12 + 16 + 68 + 8


# ----------------------------------------------------------------------------- colour distance

def test_weighted_distance_is_perfectpixels_2_4_3():
    a = np.array([[10, 20, 30]], np.uint8)
    b = np.array([[13, 24, 35]], np.uint8)
    d = pairwise("weighted")(a, b)[0, 0]
    assert d == pytest.approx(np.sqrt(2 * 9 + 4 * 16 + 3 * 25))


def test_a_fixed_palette_maps_to_the_first_of_tied_colours():
    pal = Palette(np.array([[0, 0, 0], [20, 0, 0], [0, 0, 0]], np.uint8), "locked", "weighted")
    frame = np.zeros((1, 1, 4), np.uint8)
    frame[0, 0] = (10, 0, 0, 255)
    _, index = quantize_frames([frame], pal)
    assert int(index[0][0, 0]) == 1   # index 0 is transparent; entry 0 wins the tie


# ----------------------------------------------------------------------------- pixel counts

def test_pixel_diff_counts_what_the_note_reports():
    ref = np.zeros((2, 3, 4), np.uint8)
    ref[0, 0] = (100, 100, 100, 255)
    ref[0, 1] = (50, 50, 50, 255)
    ref[0, 2] = (0, 0, 0, 200)
    cand = ref.copy()
    cand[0, 0] = (120, 100, 100, 255)   # large change
    cand[0, 1] = (51, 50, 50, 255)      # small change
    cand[0, 2, 3] = 100                  # lost at 128
    cand[1, 0] = (9, 9, 9, 255)          # added
    d = pixel_diff([ref], [cand])
    assert d["rgb_changed"] == 2 and d["rgb_large"] == 1
    assert d["rgb_mae"] == pytest.approx(21 / 9)
    assert (d["lost"], d["added"], d["alpha_changed"]) == (1, 1, 2)
    assert d["visible_equal"] is False
    assert pixel_diff([ref], [ref.copy()])["visible_equal"] is True
    hidden = ref.copy()
    hidden[1, 1, :3] = 7                 # hidden RGB only
    d2 = pixel_diff([ref], [hidden])
    assert d2["visible_equal"] is True and d2["rgba_changed"] == 1


# ----------------------------------------------------------------------------- frames

def test_trim_restores_every_frame_and_moves_the_pivot_by_the_crop():
    frames = [_sprite(40, 30, s, fill=0.0) for s in range(3)]
    for k, f in enumerate(frames):
        f[5 + k:12 + k, 7:20] = (k, 2, 3, 255)
    trimmed = [trim(f) for f in frames]
    assert verify_restore(frames, trimmed) == []
    t = trimmed[1]
    assert trimmed_pivot((20.0, 25.0), t) == (20.0 - t.offset[0], 25.0 - t.offset[1])
    broken = TrimmedFrame(t.image[:-1], t.offset, t.canvas)
    assert verify_restore(frames[1:2], [broken]) == [0]


def test_dedupe_confirms_a_digest_match_on_the_bytes(monkeypatch):
    a = trim(_sprite(8, 8, 1, fill=1.0))
    b = trim(_sprite(8, 8, 2, fill=1.0))
    monkeypatch.setattr(TrimmedFrame, "digest", lambda self: "same")
    dd = dedupe({"x": [a, b, a]})
    assert len(dd.unique) == 2 and dd.sequence["x"] == [0, 1, 0]
    assert np.array_equal(untrim(dd.unique[1]), untrim(b))


def test_a2_the_same_states_on_a_fixed_palette_give_the_same_indices():
    from pixel_forge.palette.quantize import build_palette, color_stats
    from pixel_forge.synthetic import swordsman

    s = swordsman(scale=1)
    idle, run = s.animations[0].frames, s.animations[1].frames
    pal = build_palette(color_stats(idle + run), 8, distance="weighted")
    first = quantize_frames(idle + run, pal)[1]
    second = quantize_frames(idle + run, pal)[1]
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    blobs = [tc.encode_indexed(i.astype(np.int16) - 1, i > 0, pal.colors).to_bytes() for i in first]
    assert blobs == [tc.encode_indexed(i.astype(np.int16) - 1, i > 0, pal.colors).to_bytes() for i in second]
