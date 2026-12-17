# SPDX-License-Identifier: Apache-2.0
"""Tests for M0 universalisation: quantize-sheet, presets, trim_margin and verify."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from pixel_forge.cli import main
from pixel_forge.config import load_config
from pixel_forge.optimization.optimizer import optimize
from pixel_forge.quality.regression import verify
from pixel_forge.sheet import reconstruct_indexed
from pixel_forge.synthetic import swordsman


def _make_gradient_sheet(path: Path, *, semi_alpha: bool = False) -> Path:
    rng = np.random.default_rng(42)
    arr = np.zeros((48, 64, 4), dtype=np.uint8)
    for y in range(8, 40):
        for x in range(8, 56):
            arr[y, x] = [
                int((x - 8) * 5) % 256,
                int((y - 8) * 7) % 256,
                int(((x + y) * 3 + rng.integers(0, 8)) % 256),
                255,
            ]
    if semi_alpha:
        arr[10:14, 10:14, 3] = 128
    Image.fromarray(arr, "RGBA").save(path)
    return path


def test_quantize_sheet_deterministic_and_exact_lut_roundtrip(tmp_path: Path):
    sheet = _make_gradient_sheet(tmp_path / "sheet.png")
    r1 = tmp_path / "run1"
    r2 = tmp_path / "run2"

    for out in (r1, r2):
        rc = main([
            "quantize-sheet", str(sheet),
            "--out-index", str(out / "index.png"),
            "--out-palette", str(out / "palette.png"),
            "--out-preview", str(out / "preview.png"),
            "--save-palette-lock", str(out / "palette.lock.json"),
            "--report", str(out / "report.json"),
            "--colors", "64",
            "--algorithm", "kmeans",
            "--distance", "oklab",
            "--json",
        ])
        assert rc == 0

    rep1 = json.loads((r1 / "report.json").read_text(encoding="utf-8"))
    rep2 = json.loads((r2 / "report.json").read_text(encoding="utf-8"))
    assert rep1["kind"] == "pixel-forge-sheet-indexed"
    assert rep1["schema_version"] == 1
    assert rep1["status"] == "ok"
    assert rep1["outputs"]["index_sha256"] == rep2["outputs"]["index_sha256"]
    assert rep1["outputs"]["palette_sha256"] == rep2["outputs"]["palette_sha256"]
    assert rep1["quality"]["alpha_changed"] == 0
    assert rep1["quality"]["roundtrip_exact"] is True

    idx = np.array(Image.open(r1 / "index.png"))
    pal = np.array(Image.open(r1 / "palette.png"))
    prev = np.array(Image.open(r1 / "preview.png"))
    assert idx.ndim == 2 and idx.dtype == np.uint8
    assert pal.shape == (1, 256, 4)
    assert tuple(pal[0, 0]) == (0, 0, 0, 0)
    assert np.array_equal(reconstruct_indexed(idx, pal), prev)

    # Re-run using the saved palette.lock.json -> identical index and palette
    r3 = tmp_path / "run3"
    rc3 = main([
        "quantize-sheet", str(sheet),
        "--out-index", str(r3 / "index.png"),
        "--out-palette", str(r3 / "palette.png"),
        "--palette-lock", str(r1 / "palette.lock.json"),
        "--report", str(r3 / "report.json"),
    ])
    assert rc3 == 0
    rep3 = json.loads((r3 / "report.json").read_text(encoding="utf-8"))
    assert rep3["outputs"]["index_sha256"] == rep1["outputs"]["index_sha256"]
    assert rep3["outputs"]["palette_sha256"] == rep1["outputs"]["palette_sha256"]


def test_quantize_sheet_skips_semi_alpha_in_strict_mode(tmp_path: Path):
    sheet = _make_gradient_sheet(tmp_path / "semi.png", semi_alpha=True)
    idx_out = tmp_path / "index.png"
    pal_out = tmp_path / "palette.png"
    rep_out = tmp_path / "report.json"

    rc = main([
        "quantize-sheet", str(sheet),
        "--out-index", str(idx_out),
        "--out-palette", str(pal_out),
        "--report", str(rep_out),
        "--alpha-policy", "strict-binary",
    ])
    assert rc == 0
    assert not idx_out.exists()
    assert not pal_out.exists()
    rep = json.loads(rep_out.read_text(encoding="utf-8"))
    assert rep["status"] == "skipped_semi_alpha"
    assert rep["alpha"]["semi_transparent_pixels"] == 16


def test_quantize_sheet_max_mae_and_verify_regression(tmp_path: Path):
    sheet = _make_gradient_sheet(tmp_path / "sheet.png")
    rep_ok = tmp_path / "ok.json"
    rep_low = tmp_path / "low.json"

    assert main([
        "quantize-sheet", str(sheet),
        "--out-index", str(tmp_path / "ok.idx.png"),
        "--out-palette", str(tmp_path / "ok.pal.png"),
        "--report", str(rep_ok),
        "--colors", "128",
    ]) == 0

    rc_fail = main([
        "quantize-sheet", str(sheet),
        "--out-index", str(tmp_path / "low.idx.png"),
        "--out-palette", str(tmp_path / "low.pal.png"),
        "--report", str(rep_low),
        "--colors", "8",
        "--max-mae", "0.5",
    ])
    assert rc_fail == 1
    b = json.loads(rep_ok.read_text(encoding="utf-8"))
    c = json.loads(rep_low.read_text(encoding="utf-8"))
    assert c["status"] == "threshold_exceeded"
    assert verify(b, b) == []
    findings = verify(b, c)
    assert any(f.metric == "rgb_mae" for f in findings)


def test_preset_and_trim_margin():
    ss = swordsman(scale=2, noise=4)
    conf = load_config(None, preset="mobile-indexed-255")
    conf["packing"]["trim_margin"] = 4
    res = optimize(ss, conf)
    assert res.recommended is not None
    assert res.recommended.format == "indexed"
    # Verify trimmed frames keep at least 4px margin where canvas allows
    u = res.recommended.variant.dedupe.unique[0]
    a = u.image[..., 3] > 0
    ys, xs = np.nonzero(a)
    assert xs.min() >= 4 or u.offset[0] == 0
    assert ys.min() >= 4 or u.offset[1] == 0
