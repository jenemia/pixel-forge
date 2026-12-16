# SPDX-License-Identifier: Apache-2.0
"""The memory-target optimizer, quality metrics and regression verification."""
import numpy as np
import pytest

from pixel_forge.compression import astc
from pixel_forge.config import normalize
from pixel_forge.optimization.optimizer import optimize
from pixel_forge.quality.metrics import compare
from pixel_forge.quality.regression import verify
from pixel_forge.synthetic import EYE, swordsman


@pytest.fixture(scope="module")
def clean_result():
    return optimize(swordsman(), normalize({}))


def test_the_baseline_is_one_rgba8_texture_per_source_frame(clean_result):
    src = clean_result.by_id("source")
    assert src.verdict == "source" and src.reduction == 0
    assert src.memory_bytes == 15 * 160 * 192 * 4


def test_native_restore_is_lossless_and_recommended(clean_result):
    native = clean_result.by_id("native-truecolor-rgba8")
    assert native.quality.grade == "lossless"
    assert native.memory_bytes < clean_result.baseline_bytes / 16 + 4096
    rec = clean_result.recommended
    assert rec is not None and rec.verdict == "recommended"
    assert rec.reduction >= 90 and rec.quality.grade in ("lossless", "excellent")
    assert rec.resolution == "native"


def test_every_candidate_frame_set_keeps_the_animation_timing(clean_result):
    for c in clean_result.candidates:
        if c.frames is None:
            continue
        for anim in clean_result.sprite_set.animations:
            assert len(c.frames[anim.name]) == len(anim.frames)


def test_index_atlas_through_the_palette_is_the_rgba_atlas(clean_result):
    """What the GPU palette shader draws equals what was measured."""
    for c in clean_result.candidates:
        v = c.variant
        if v is None or v.palette is None:
            continue
        lut = np.zeros((256, 4), np.uint8)
        lut[1:1 + len(v.palette), :3] = v.palette.colors
        lut[1:1 + len(v.palette), 3] = 255
        assert np.array_equal(lut[v.index_atlas], v.atlas)


def test_verdicts_follow_the_target():
    result = optimize(swordsman(), normalize({"target_memory_reduction": 99.9}))
    assert result.recommended is None
    assert result.best_quality is not None and result.smallest is not None
    assert all(c.verdict in ("source", "below_target", "review", "unmeasured") for c in result.candidates)


def test_small_palettes_without_protection_are_sent_to_review():
    conf = normalize({"palette": {"candidates": [4], "auto_protect": False, "protect": ["#FF2030"]},
                      "compression": {"candidates": ["indexed"]}, "target_memory_reduction": 50,
                      "resolution": {"detect_native_pixel_grid": False}})
    result = optimize(swordsman(), conf)
    four = result.by_id("source-p4-indexed")
    assert four.quality.grade == "review"
    assert four.verdict == "review"


def test_flicker_is_caught_where_a_still_comparison_is_fine():
    s = swordsman()
    src = {a.name: a.frames for a in s.animations}
    cand = {}
    for name, frames in src.items():
        out = []
        for i, f in enumerate(frames):
            g = f.copy()
            if i % 2:  # every other frame, shift the cloth a little: a palette that toggles
                cloth = np.all(g[..., :3] == (52, 92, 168), axis=-1)
                g[cloth, :3] = (60, 100, 190)
            out.append(g)
        cand[name] = out
    report = compare(src, cand)
    assert report.flicker > 0.05
    assert report.grade == "review"
    assert any("flicker" in n for n in report.notes)


def test_protected_colour_loss_is_reported():
    s = swordsman()
    src = {a.name: a.frames for a in s.animations}
    cand = {n: [f.copy() for f in fs] for n, fs in src.items()}
    for fs in cand.values():
        for f in fs:
            f[np.all(f[..., :3] == EYE, axis=-1), :3] = (236, 188, 150)
    report = compare(src, cand, protected=[EYE])
    assert report.protected_loss["#FF2030"] == 1.0
    assert report.grade == "review"


def test_verify_flags_a_regression(clean_result):
    base = clean_result.to_dict()
    worse = clean_result.to_dict()
    cid = base["recommended"]
    for c in worse["candidates"]:
        if c["id"] == cid:
            c["quality"]["grade"] = "review"
            c["quality"]["flicker"] = 0.2
            c["memory_bytes"] *= 2
    assert verify(base, base) == []
    found = {f.metric for f in verify(base, worse)}
    assert {"grade", "flicker", "memory_bytes"} <= found


@pytest.mark.skipif(astc.find_astcenc() is None, reason="astcenc not installed")
def test_astc_quality_is_measured_with_an_encoder():
    result = optimize(swordsman(), normalize({"compression": {"candidates": ["astc_4x4"]}}))
    c = result.by_id("source-truecolor-astc_4x4")
    assert c.quality.measured and c.frames is not None


def test_astc_without_an_encoder_reports_memory_and_no_guess(monkeypatch):
    monkeypatch.setattr(astc, "find_astcenc", lambda: None)
    result = optimize(swordsman(), normalize({"compression": {"candidates": ["astc_4x4"]}}))
    c = result.by_id("source-truecolor-astc_4x4")
    assert not c.quality.measured and c.frames is None
    assert c.memory_bytes > 0 and c.verdict in ("unmeasured", "below_target")
