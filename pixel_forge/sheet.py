# SPDX-License-Identifier: Apache-2.0
"""Direct indexed-texture quantization for pre-packed sprite sheets (`quantize-sheet`).

Takes an already-packed RGBA sprite sheet (preserving its exact layout, trim rects, padding and
extrude margins without moving a single pixel) and produces:

- `index.png`     8-bit grayscale (`L`, R8Unorm without sRGB), 0 = transparent, i = palette[i]
- `palette.png`   256x1 RGBA8 LUT (entry 0 = transparent, entries 1..K = opaque palette colours)
- optional preview RGBA PNG and `palette.lock.json`
- a schema-v1 JSON report with SHA-256 hashes, byte ledger and pixel/OKLab error metrics

By default (`alpha_policy="strict-binary"`), sheets with any partially transparent pixels
(`0 < alpha < 255`) are not force-binarised: the call reports `status: "skipped_semi_alpha"` and
leaves the caller's original RGBA path intact.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__
from .compression.formats import PALETTE_LUT_BYTES
from .config import parse_hex
from .palette.colorspace import srgb_to_oklab
from .palette.lock import load_lock, write_lock
from .palette.quantize import MAX_INDEXED, Palette, build_palette, color_stats, quantize_frames
from .quality.metrics import pixel_diff

SHEET_REPORT_KIND = "pixel-forge-sheet-indexed"
SCHEMA_VERSION = 1
ALPHA_POLICIES = ("strict-binary", "binarize")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_png_atomic(image: Image.Image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")
    try:
        image.save(tmp, format="PNG")
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _write_json_atomic(data: dict, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def palette_lut_image(palette: Palette) -> np.ndarray:
    """256x1 RGBA8 LUT where entry 0 is transparent and entry i+1 is palette.colors[i]."""
    lut = np.zeros((1, 256, 4), dtype=np.uint8)
    n = min(len(palette), MAX_INDEXED)
    if n:
        lut[0, 1:n + 1, :3] = palette.colors[:n]
        lut[0, 1:n + 1, 3] = 255
    return lut


def reconstruct_indexed(index: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Reconstruct RGBA8 from an R8 index image and a (1, 256, 4) LUT."""
    return lut[0][index]


def _delta_e_stats(source: np.ndarray, quantized: np.ndarray) -> tuple[float, float]:
    opaque = (source[..., 3] == 255) & (quantized[..., 3] == 255)
    if not opaque.any():
        return 0.0, 0.0
    a = srgb_to_oklab(source[opaque, :3].astype(np.float64))
    b = srgb_to_oklab(quantized[opaque, :3].astype(np.float64))
    de = np.sqrt(((a - b) ** 2).sum(-1))
    return float(de.mean()), float(np.percentile(de, 99))


def quantize_sheet(
    sheet_path: str | Path,
    *,
    out_index: str | Path,
    out_palette: str | Path,
    out_preview: str | Path | None = None,
    out_palette_lock: str | Path | None = None,
    out_report: str | Path | None = None,
    colors: int = MAX_INDEXED,
    algorithm: str = "kmeans",
    distance: str = "oklab",
    auto_protect: bool = False,
    protect: list[str | tuple[int, int, int]] | None = None,
    palette_lock: str | Path | None = None,
    alpha_policy: str = "strict-binary",
    max_mae: float | None = None,
) -> dict:
    """Quantize a packed RGBA sprite sheet to R8 index + 256x1 RGBA LUT."""
    if alpha_policy not in ALPHA_POLICIES:
        raise ValueError(f"alpha_policy must be one of {', '.join(ALPHA_POLICIES)}; got {alpha_policy!r}")
    if not 1 <= colors <= MAX_INDEXED:
        raise ValueError(f"colors must be 1..{MAX_INDEXED}, got {colors}")

    src_path = Path(sheet_path)
    idx_path = Path(out_index)
    pal_path = Path(out_palette)

    src_sha = _sha256(src_path)
    arr = np.array(Image.open(src_path).convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    source_rgba8 = int(w * h * 4)

    alpha = arr[..., 3]
    semi_count = int(((alpha > 0) & (alpha < 255)).sum())
    opaque_count = int((alpha == 255).sum())

    base_report = {
        "kind": SHEET_REPORT_KIND,
        "schema_version": SCHEMA_VERSION,
        "tool_version": __version__,
        "source": str(src_path),
        "source_sha256": src_sha,
        "size": [int(w), int(h)],
        "settings": {
            "colors": int(colors),
            "algorithm": algorithm,
            "distance": distance,
            "auto_protect": bool(auto_protect),
            "alpha_policy": alpha_policy,
            "palette_lock": str(palette_lock) if palette_lock else None,
            "max_mae": max_mae,
        },
        "alpha": {
            "opaque_pixels": opaque_count,
            "semi_transparent_pixels": semi_count,
        },
    }

    if alpha_policy == "strict-binary" and semi_count > 0:
        report = {
            **base_report,
            "status": "skipped_semi_alpha",
            "reason": f"{semi_count} partially transparent pixels; keep RGBA8 fallback",
            "outputs": None,
            "palette": None,
            "bytes": {
                "source_rgba8": source_rgba8,
                "source_file": int(src_path.stat().st_size),
                "indexed_gpu": None,
                "reduction_percent": 0.0,
            },
            "quality": None,
        }
        if out_report is not None:
            _write_json_atomic(report, Path(out_report))
        return report

    protected = [parse_hex(c) if isinstance(c, str) else tuple(int(v) for v in c) for c in (protect or [])]
    if palette_lock is not None:
        palette = load_lock(palette_lock, distance=distance)
    else:
        stats = color_stats([arr])
        palette = build_palette(
            stats,
            size=colors,
            algorithm=algorithm,
            distance=distance,
            protect=protected,
            auto_protect=auto_protect,
        )

    q_list, idx_list = quantize_frames([arr], palette)
    q_rgba = q_list[0]
    index_r8 = idx_list[0]
    lut = palette_lut_image(palette)

    # Guarantee byte-for-byte roundtrip between (index_r8, lut) and q_rgba.
    rebuilt = reconstruct_indexed(index_r8, lut)
    if not np.array_equal(rebuilt, q_rgba):
        raise RuntimeError("internal error: LUT reconstruction does not match quantized RGBA")

    _save_png_atomic(Image.fromarray(index_r8, mode="L"), idx_path)
    _save_png_atomic(Image.fromarray(lut, mode="RGBA"), pal_path)
    if out_preview is not None:
        _save_png_atomic(Image.fromarray(q_rgba, mode="RGBA"), Path(out_preview))
    if out_palette_lock is not None:
        write_lock(out_palette_lock, palette, f"pixel-forge quantize-sheet {src_path.name}")

    pdiff = pixel_diff([arr], [q_rgba], mae_min_alpha=255)
    de_mean, de_p99 = _delta_e_stats(arr, q_rgba)
    indexed_gpu = int(w * h + PALETTE_LUT_BYTES)
    reduction = round(100.0 * (1.0 - indexed_gpu / source_rgba8), 3) if source_rgba8 else 0.0

    status = "ok"
    reason = None
    if max_mae is not None and pdiff["rgb_mae"] > max_mae:
        status = "threshold_exceeded"
        reason = f"rgb_mae {pdiff['rgb_mae']:.4f} exceeds max_mae {max_mae:.4f}"

    report = {
        **base_report,
        "status": status,
        "reason": reason,
        "outputs": {
            "index": str(idx_path),
            "index_sha256": _sha256(idx_path),
            "palette": str(pal_path),
            "palette_sha256": _sha256(pal_path),
            "preview": str(out_preview) if out_preview is not None else None,
            "palette_lock": str(out_palette_lock) if out_palette_lock is not None else None,
        },
        "palette": {
            "colors": len(palette),
            "algorithm": palette.algorithm,
            "distance": palette.distance,
            "lossless": palette.lossless,
            "protected_count": len(palette.protected),
        },
        "bytes": {
            "source_rgba8": source_rgba8,
            "source_file": int(src_path.stat().st_size),
            "indexed_gpu": indexed_gpu,
            "index_file": int(idx_path.stat().st_size),
            "palette_file": int(pal_path.stat().st_size),
            "reduction_percent": reduction,
        },
        "quality": {
            **pdiff,
            "delta_e_mean": round(de_mean, 6),
            "delta_e_p99": round(de_p99, 6),
            "roundtrip_exact": True,
        },
    }
    if out_report is not None:
        _write_json_atomic(report, Path(out_report))
    return report
