# SPDX-License-Identifier: Apache-2.0
"""Before/after figures and the results CSV for an optimization result.

`comparison_figure`  one row per candidate (the source first): the chosen frames drawn back on
                     the source canvas, enlarged nearest-neighbour on an RGB 65 grey, then the
                     per-channel absolute difference from the source for the last chosen frame,
                     multiplied by `diff_gain` (4). Each row is captioned with its bytes, the
                     saving against the baseline and the pixel counts of `quality.metrics.pixel_diff`.
`storage_chart`      horizontal bars of the bytes each candidate occupies.
`write_csv`          one row per candidate: bytes, saving, pixel counts, verdict.

Labels are ASCII so the figures render with Pillow's bundled font on any machine.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GREY = (65, 65, 65)
INK = (235, 235, 235)
MUTED = (160, 160, 160)
PAPER = (28, 28, 30)
ACCENT = (240, 170, 60)
GOOD = (110, 200, 130)

FORMAT_NAMES = {
    "rgba8": "RGBA8", "rgba4444": "RGBA4444", "indexed": "index", "sparse_indexed": "index + tile map",
    "rgb_tiles": "RGB tiles", "indexed_tiles": "indexed tiles", "etc2_rgba8": "ETC2",
}


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow without FreeType
        return ImageFont.load_default()


def ascii_label(candidate) -> str:
    """An English label for a candidate (the report's own labels are Korean)."""
    if candidate.variant is None:
        return "source (RGBA8 per frame)"
    parts = []
    if candidate.resolution == "native" and candidate.variant.grid is not None:
        w, h = candidate.variant.grid.logical
        parts.append(f"native {w}x{h}")
    pal = candidate.variant.palette
    if pal is not None:
        parts.append(f"{len(pal)} colours" + (" (exact)" if pal.lossless else ""))
    else:
        parts.append("true colour")
    fmt = candidate.format
    parts.append(FORMAT_NAMES.get(fmt, fmt.replace("astc_", "ASTC ")))
    return ", ".join(parts)


def _on_grey(frame: np.ndarray) -> np.ndarray:
    a = frame[..., 3:4].astype(np.float64) / 255.0
    out = frame[..., :3].astype(np.float64) * a + np.array(GREY, np.float64) * (1 - a)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _crop_box(frames: list[np.ndarray], pad: int = 2) -> tuple[int, int, int, int]:
    alpha = np.zeros(frames[0].shape[:2], bool)
    for f in frames:
        alpha |= f[..., 3] > 0
    if not alpha.any():
        h, w = alpha.shape
        return 0, 0, w, h
    ys, xs = np.nonzero(alpha)
    h, w = alpha.shape
    return max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + 1 + pad), min(h, ys.max() + 1 + pad)


def _enlarge(rgb: np.ndarray, scale: int) -> Image.Image:
    img = Image.fromarray(rgb, "RGB")
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def _flat(frames: dict[str, list[np.ndarray]]) -> list[np.ndarray]:
    return [f for name in frames for f in frames[name]]


def _caption(cand, baseline: int) -> tuple[str, str]:
    saving = 100.0 * (1 - cand.memory_bytes / baseline) if baseline else 0.0
    change = "baseline" if cand.variant is None else f"-{saving:.1f}%"
    first = f"{ascii_label(cand)}  |  {cand.memory_bytes:,} B  ({change})"
    px = cand.details.get("pixels")
    if cand.variant is None:
        second = "reference"
    elif px is None:
        second = "pixels unmeasured"
    else:
        second = (f"RGB MAE {px['rgb_mae']:.3f}  changed {px['rgb_changed']:,}  >=16 {px['rgb_large']:,}  "
                  f"lost {px['lost']:,}  added {px['added']:,}  colours {px['visible_colors']:,}")
    return first, second


def comparison_figure(result, candidate_ids: list[str], frame_indices: list[int], out: str | Path,
                      scale: int = 2, diff_gain: int = 4, title: str | None = None) -> Path:
    source = _flat({a.name: a.frames for a in result.sprite_set.animations})
    n = len(source)
    picks = [i % n for i in frame_indices] or [0]
    rows = [result.by_id("source")] + [result.by_id(c) for c in candidate_ids if c != "source"]
    x0, y0, x1, y1 = _crop_box([source[i] for i in picks])
    cw, ch = (x1 - x0) * scale, (y1 - y0) * scale
    gap, margin, cap_h = 8, 16, 40
    title_h = 34 if title else 0
    head_h = 22
    width = margin * 2 + (len(picks) + 1) * cw + len(picks) * gap
    height = margin * 2 + title_h + head_h + len(rows) * (ch + cap_h + gap)
    canvas = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(canvas)
    big, small = _font(18), _font(13)
    y = margin
    if title:
        draw.text((margin, y), title, fill=INK, font=big)
        y += title_h
    for k, i in enumerate(picks):
        draw.text((margin + k * (cw + gap), y), f"frame {i}", fill=MUTED, font=small)
    draw.text((margin + len(picks) * (cw + gap), y), f"|diff| x{diff_gain}, frame {picks[-1]}", fill=MUTED, font=small)
    y += head_h
    for cand in rows:
        frames = source if cand.variant is None else (_flat(cand.frames) if cand.frames else None)
        for k, i in enumerate(picks):
            x = margin + k * (cw + gap)
            if frames is None:
                draw.rectangle([x, y, x + cw - 1, y + ch - 1], outline=MUTED)
                draw.text((x + 6, y + 6), "not decodable here", fill=MUTED, font=small)
                continue
            canvas.paste(_enlarge(_on_grey(frames[i])[y0:y1, x0:x1], scale), (x, y))
        x = margin + len(picks) * (cw + gap)
        if frames is not None:
            last = picks[-1]
            diff = np.abs(_on_grey(source[last]).astype(np.int16) - _on_grey(frames[last]).astype(np.int16))
            diff = np.clip(diff * diff_gain, 0, 255).astype(np.uint8)[y0:y1, x0:x1]
            canvas.paste(_enlarge(diff, scale), (x, y))
        first, second = _caption(cand, result.baseline_bytes)
        px = cand.details.get("pixels")
        colour = GOOD if (cand.variant is None or (px and px["visible_equal"])) else ACCENT
        draw.text((margin, y + ch + 4), first, fill=INK, font=small)
        draw.text((margin, y + ch + 21), second, fill=colour, font=small)
        y += ch + cap_h + gap
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    return out


def storage_chart(result, candidate_ids: list[str], out: str | Path, title: str | None = None,
                  target: float | None = None) -> Path:
    rows = [result.by_id("source")] + [result.by_id(c) for c in candidate_ids if c != "source"]
    base = result.baseline_bytes
    margin, bar_h, gap, label_w, bar_w = 16, 22, 12, 330, 420
    title_h = 34 if title else 0
    width = margin * 2 + label_w + bar_w + 190
    height = margin * 2 + title_h + len(rows) * (bar_h + gap) + (22 if target is not None else 0)
    canvas = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(canvas)
    big, small = _font(18), _font(13)
    y = margin
    if title:
        draw.text((margin, y), title, fill=INK, font=big)
        y += title_h
    top = y
    for cand in rows:
        share = cand.memory_bytes / base if base else 0.0
        px = cand.details.get("pixels")
        colour = GOOD if (cand.variant is None or (px and px["visible_equal"])) else ACCENT
        draw.text((margin, y + 4), ascii_label(cand), fill=INK, font=small)
        x = margin + label_w
        draw.rectangle([x, y, x + max(2, int(bar_w * share)), y + bar_h], fill=colour)
        saving = "baseline" if cand.variant is None else f"-{100.0 * (1 - share):.1f}%"
        draw.text((x + max(2, int(bar_w * share)) + 8, y + 4), f"{cand.memory_bytes:,} B  {saving}",
                  fill=INK, font=small)
        y += bar_h + gap
    if target is not None:
        tx = margin + label_w + int(bar_w * (1 - target / 100.0))
        draw.line([tx, top - 4, tx, y - gap + 4], fill=MUTED, width=1)
        draw.text((margin + label_w, y), f"line: {target:.0f}% saving target   green: screen unchanged   "
                  "orange: colours changed", fill=MUTED, font=small)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    return out


CSV_FIELDS = ["id", "label", "format", "palette_size", "gpu_bytes", "file_bytes", "saving_percent", "rgb_mae",
              "rgb_changed", "rgb_large", "alpha_changed", "lost", "added", "rgba_changed", "visible_colors",
              "visible_equal", "grade", "verdict"]


def write_csv(result, out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, CSV_FIELDS)
        w.writeheader()
        for c in result.candidates:
            px = c.details.get("pixels") or {}
            if c.variant is None:
                px = {"rgb_mae": 0.0, "rgb_changed": 0, "rgb_large": 0, "alpha_changed": 0, "lost": 0, "added": 0,
                      "rgba_changed": 0, "visible_equal": True}
            w.writerow({
                "id": c.id, "label": c.label, "format": c.format, "palette_size": c.palette_size or "",
                "gpu_bytes": c.memory_bytes, "file_bytes": (c.details.get("bytes") or {}).get("file") or "",
                "saving_percent": round(c.reduction, 4),
                **{k: px.get(k, "") for k in ("rgb_mae", "rgb_changed", "rgb_large", "alpha_changed", "lost", "added",
                                              "rgba_changed", "visible_colors", "visible_equal")},
                "grade": c.quality.grade, "verdict": c.verdict,
            })
    return out
