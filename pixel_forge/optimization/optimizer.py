# SPDX-License-Identifier: Apache-2.0
"""Memory-target optimization: build every candidate, measure it, and say which to ship.

A candidate is (resolution × palette × texture format):

1. resolution  `source` canvas, or `native` (the detected art-pixel grid; drawn back with
               point filtering, the GPU stores 1/scale² of the pixels);
2. palette     none, or a shared palette of N colours (protected colours kept);
3. pipeline    alpha binarised (paletted / native), every frame trimmed, duplicates stored once,
               MaxRects atlas;
4. format      rgba8 / rgba4444 / indexed / sparse_indexed / astc_* / etc2_rgba8, and the 8x8
               visible-pixel tile format (rgb_tiles / indexed_tiles), whose bytes come from
               actually encoding the atlas and whose reference decoder draws the frames back.

Memory is the resident GPU size of what ships. Quality is measured by drawing every frame of
every animation back onto the source canvas and comparing with the source (quality.metrics).

Verdicts: `source` (the baseline, one RGBA8 texture per source frame), `recommended`, `candidate`
(meets the target, quality good or better), `review` (meets the target, quality needs a human),
`below_target`, `unmeasured` (meets the target, quality cannot be measured here — e.g. ASTC
without an encoder), and with `lossless: true` in the request `changed` (what the screen shows is
no longer the source's: a visible colour or an alpha changed). When nothing is recommended the
result still names the best-quality and the smallest candidate.

Every candidate's `details.bytes` keeps three numbers apart: `gpu_estimate` (what it occupies
once uploaded, computed), `file` (the PNG or tile file it ships as) and `device_measured`
(null: nothing here runs on a device). `details.pixels` counts what changed against the source;
for a tile candidate `details.roundtrip` counts what the encode/decode changed against its own
input, so a palette's loss and the storage's loss are never added together.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from ..analysis.grid import NativeGrid, detect_native_grid, expand_to_canvas, restore_logical
from ..compression import astc, tilecodec
from ..compression.formats import PALETTE_LUT_BYTES, get_format
from ..compression.tiles import SparseTiles, sparse_tiles
from ..core import SpriteSet
from ..palette.lock import load_lock
from ..palette.quantize import MAX_INDEXED, Palette, binarize_alpha, build_palette, color_stats, quantize_frames
from ..quality.metrics import GRADE_RANK, QualityReport, Thresholds, compare, grade, pixel_diff
from .frames import Dedupe, TrimmedFrame, dedupe, trim, untrim
from .pack import Packing, compose, pack

VERDICT_LABELS = {
    "source": "원본", "recommended": "추천 후보", "candidate": "후보", "review": "검수 필요",
    "below_target": "목표 미달", "unmeasured": "품질 미측정", "changed": "원본 색 변경",
}
GRADE_LABELS = {"lossless": "무손실", "excellent": "우수", "good": "양호", "review": "검수 필요", "unmeasured": "미측정"}


@dataclass
class Variant:
    """Pixels shared by every format of one (resolution, palette) choice."""
    key: str
    grid: NativeGrid | None
    palette: Palette | None
    trimmed: dict[str, list[TrimmedFrame]]
    dedupe: Dedupe
    packing: Packing
    atlas: np.ndarray                 # RGBA
    index_atlas: np.ndarray | None    # R8 (0 = transparent)
    canvas_frames: dict[str, list[np.ndarray]]  # drawn back on the source canvas
    lossless: bool = False


@dataclass
class Candidate:
    id: str
    label: str
    resolution: str
    palette_size: int | None
    format: str
    memory_bytes: int
    reduction: float
    quality: QualityReport
    details: dict = field(default_factory=dict)
    verdict: str = ""
    variant: Variant | None = None
    frames: dict[str, list[np.ndarray]] | None = None
    sparse: SparseTiles | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id, "label": self.label, "resolution": self.resolution, "palette_size": self.palette_size,
            "format": self.format, "memory_bytes": self.memory_bytes, "reduction_percent": round(self.reduction, 3),
            "verdict": self.verdict, "verdict_label": VERDICT_LABELS.get(self.verdict, self.verdict),
            "grade_label": GRADE_LABELS.get(self.quality.grade, self.quality.grade),
            "quality": self.quality.to_dict(), "details": self.details,
        }


@dataclass
class OptimizationResult:
    sprite_set: SpriteSet
    config: dict
    grid: NativeGrid
    baseline_bytes: int
    candidates: list[Candidate]
    recommended: Candidate | None
    best_quality: Candidate | None
    smallest: Candidate | None
    palettes: dict[str, Palette]
    skipped: list[dict] = field(default_factory=list)

    def by_id(self, cid: str) -> Candidate:
        for c in self.candidates:
            if c.id == cid:
                return c
        raise KeyError(f"no candidate {cid!r}; candidates: {', '.join(c.id for c in self.candidates)}")

    def to_dict(self) -> dict:
        return {
            "kind": "pixel-forge-optimization",
            "sprite_set": self.sprite_set.name,
            "canvas": list(self.sprite_set.canvas),
            "frames": self.sprite_set.frame_count(),
            "animations": {a.name: {"frames": len(a.frames), "fps": a.fps, "loop": a.loop} for a in self.sprite_set.animations},
            "target_memory_reduction": self.config["target_memory_reduction"],
            "native_grid": self.grid.to_dict(),
            "baseline_bytes": self.baseline_bytes,
            "astc_encoder": astc.find_astcenc() is not None,
            "recommended": self.recommended.id if self.recommended else None,
            "best_quality": self.best_quality.id if self.best_quality else None,
            "smallest": self.smallest.id if self.smallest else None,
            "palettes": {k: p.to_dict() for k, p in self.palettes.items()},
            "lossless": bool(self.config.get("lossless", False)),
            "skipped": self.skipped,
            "candidates": [c.to_dict() for c in self.candidates],
        }


# ----------------------------------------------------------------------------- variants

def _logical_frames(sprite_set: SpriteSet, grid: NativeGrid | None) -> dict[str, list[np.ndarray]]:
    return {a.name: [restore_logical(f, grid) if grid else f for f in a.frames] for a in sprite_set.animations}


def build_variant(sprite_set: SpriteSet, grid: NativeGrid | None, palette: Palette | None, conf: dict,
                  key: str) -> Variant:
    frames = _logical_frames(sprite_set, grid)
    names = list(frames)
    flat = [f for n in names for f in frames[n]]
    index_flat = None
    if palette is not None:
        flat, index_flat = quantize_frames(flat, palette)
    elif grid is not None:
        flat = binarize_alpha(flat) if not grid.exact else flat
    # split back per animation
    per_anim, per_index, at = {}, {}, 0
    for n in names:
        k = len(frames[n])
        per_anim[n] = flat[at:at + k]
        per_index[n] = index_flat[at:at + k] if index_flat is not None else None
        at += k

    trim_margin = int(conf["packing"].get("trim_margin", 0))
    trimmed = {n: [trim(f, padding=trim_margin) for f in per_anim[n]] for n in names}
    dd = dedupe(trimmed, conf["dedupe"]["tolerance"])
    pk = conf["packing"]
    packing = pack([u.size for u in dd.unique], padding=int(pk["padding"]), max_size=int(pk["max_size"]),
                   power_of_two=bool(pk["power_of_two"]))
    atlas = compose([u.image for u in dd.unique], packing)
    index_atlas = None
    if palette is not None:
        # The index image of each unique frame, cut with the same trim box.
        index_of: dict[int, np.ndarray] = {}
        for n in names:
            for step, uid in enumerate(dd.sequence[n]):
                if uid not in index_of:
                    u = dd.unique[uid]
                    x, y = u.offset
                    w, h = u.size
                    index_of[uid] = per_index[n][step][y:y + h, x:x + w]
        index_atlas = compose([index_of[i] for i in range(len(dd.unique))], packing, channels=1)
    variant = Variant(key, grid, palette, trimmed, dd, packing, atlas, index_atlas, {})
    variant.canvas_frames = reconstruct(variant, atlas)
    variant.lossless = all(np.array_equal(a, b) for n in names
                           for a, b in zip(variant.canvas_frames[n], next(x for x in sprite_set.animations if x.name == n).frames))
    return variant


def reconstruct(variant: Variant, atlas: np.ndarray) -> dict[str, list[np.ndarray]]:
    """Every animation step drawn back on the source canvas from (a possibly re-encoded) atlas."""
    out: dict[str, list[np.ndarray]] = {}
    cache: dict[int, np.ndarray] = {}
    for name, steps in variant.dedupe.sequence.items():
        frames = []
        for uid in steps:
            if uid not in cache:
                u = variant.dedupe.unique[uid]
                rect = variant.packing.rects[uid]
                image = atlas[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w] if rect else u.image
                drawn = untrim(TrimmedFrame(image, u.offset, u.canvas))
                cache[uid] = expand_to_canvas(drawn, variant.grid) if variant.grid else drawn
            frames.append(cache[uid])
        out[name] = frames
    return out


# ----------------------------------------------------------------------------- candidates

def baseline_bytes(sprite_set: SpriteSet) -> int:
    width, height = sprite_set.canvas
    return sprite_set.frame_count() * get_format("rgba8").texture_bytes(width, height)


def _source_frames(sprite_set: SpriteSet) -> dict[str, list[np.ndarray]]:
    return {a.name: a.frames for a in sprite_set.animations}


def _quality(sprite_set: SpriteSet, frames: dict[str, list[np.ndarray]], protected, thresholds: Thresholds,
             lossless: bool) -> QualityReport:
    if lossless:
        r = QualityReport(measured=True, silhouette_iou=1.0, delta_e_mean=0.0, delta_e_p99=0.0, psnr=float("inf"),
                          flicker=0.0, pivot_shift=0.0, grade="lossless",
                          protected_loss={"#%02X%02X%02X" % c: 0.0 for c in protected})
        return r
    return compare(_source_frames(sprite_set), frames, protected, thresholds)


def _png_bytes(image: np.ndarray) -> int:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG", optimize=True)
    return buf.tell()


def _tile_candidate(variant: Variant, name: str) -> tuple:
    """Encode the atlas in the tile format, decode it with the reference decoder, and count."""
    try:
        if name == "rgb_tiles":
            blob = tilecodec.encode_rgb_pages(variant.atlas)
        else:
            idx = variant.index_atlas
            blob = tilecodec.encode_indexed_pages(idx.astype(np.int16) - 1, idx > 0, variant.palette.colors)
    except tilecodec.TileFormatError as err:
        return (name, None, {"skipped": str(err)}, None, None)
    decoded = tilecodec.decode_pages(blob)
    roundtrip = pixel_diff([variant.atlas], [decoded])
    details = {"tiles": blob.ledger(), "file_bytes": len(blob.to_bytes()), "roundtrip": roundtrip}
    encoded = None if np.array_equal(decoded, variant.atlas) else decoded
    return (name, blob.nbytes, details, encoded, None)


def _format_candidates(variant: Variant, formats: list[str], conf: dict) -> list[tuple[str, int | None, dict, np.ndarray | None, SparseTiles | None]]:
    """(format, memory, details, re-encoded atlas or None when pixels are unchanged, sparse tiles).

    A memory of None means the format does not apply here; details["skipped"] says why."""
    out = []
    mip = bool(conf["packing"]["mipmaps"])
    w, h = variant.packing.width, variant.packing.height
    for name in formats:
        fmt = get_format(name)
        if fmt.tile_codec:
            if (variant.palette is None) == (name == "rgb_tiles"):
                out.append(_tile_candidate(variant, name))
            continue
        if fmt.needs_palette_shader:
            if variant.palette is None:
                continue
            if name == "indexed":
                out.append((name, fmt.texture_bytes(w, h, mip) + PALETTE_LUT_BYTES, {}, None, None))
            else:
                sp = sparse_tiles(variant.index_atlas, int(conf["compression"]["tile"]))
                out.append((name, sp.memory_bytes, {"tiles": sp.to_dict()}, None, sp))
            continue
        if variant.palette is not None:
            continue  # a palette ships as an index texture; true-colour formats only on true colour
        mem = fmt.texture_bytes(w, h, mip)
        if name == "rgba8":
            out.append((name, mem, {}, None, None))
        elif name == "rgba4444":
            enc = ((variant.atlas >> 4) * 17).astype(np.uint8)
            out.append((name, mem, {}, enc, None))
        elif fmt.block:
            decoded = astc.roundtrip(variant.atlas, fmt.block) if name.startswith("astc_") else None
            details = {"encoder": "astcenc" if decoded is not None else None}
            out.append((name, mem, details, decoded if decoded is not None else False, None))
    return out


def _label(resolution: str, grid: NativeGrid | None, palette: Palette | None, fmt: str, requested: int | None) -> str:
    parts = []
    if resolution == "native" and grid:
        parts.append(f"논리 해상도 복원 ({grid.logical[0]}×{grid.logical[1]})")
    if palette is not None:
        if palette.algorithm.startswith("locked"):
            parts.append(f"고정 팔레트 {len(palette)}색")
        else:
            parts.append(f"{len(palette)}색" + (" (무손실)" if palette.lossless else ""))
    names = {"rgba8": "RGBA8", "rgba4444": "RGBA4444", "indexed": "인덱스", "sparse_indexed": "인덱스+투명 타일 제거",
             "etc2_rgba8": "ETC2", "rgb_tiles": "RGB 타일", "indexed_tiles": "색인 타일"}
    parts.append(names.get(fmt, fmt.replace("astc_", "ASTC ").replace("x", "×")))
    return " + ".join(parts)


def optimize(sprite_set: SpriteSet, conf: dict, grid: NativeGrid | None = None) -> OptimizationResult:
    sprite_set.validate()
    thresholds = Thresholds.from_dict(conf.get("quality"))
    res_conf = conf["resolution"]
    if grid is None:
        grid = detect_native_grid(sprite_set.all_frames(), allow_measured=bool(res_conf["allow_measured_grid"])) \
            if res_conf["detect_native_pixel_grid"] else NativeGrid(1, 1, 0, 0, True, "off", sprite_set.canvas, sprite_set.canvas)
    resolutions: list[tuple[str, NativeGrid | None]] = [("source", None)]
    if grid.is_upscaled:
        resolutions.append(("native", grid))

    base = baseline_bytes(sprite_set)
    target = conf["target_memory_reduction"]
    pal_conf = conf["palette"]
    formats = list(conf["compression"]["candidates"])
    candidates: list[Candidate] = []
    palettes: dict[str, Palette] = {}
    skipped: list[dict] = []

    source_q = QualityReport(measured=True, silhouette_iou=1.0, delta_e_mean=0.0, delta_e_p99=0.0, psnr=float("inf"),
                             flicker=0.0, pivot_shift=0.0, grade="lossless")
    candidates.append(Candidate("source", "원본 (프레임별 RGBA8)", "source", None, "rgba8", base, 0.0, source_q,
                                {"textures": sprite_set.frame_count()}, verdict="source"))

    locked = load_lock(pal_conf["lock"], pal_conf["distance"]) if pal_conf.get("lock") else None
    for res_name, res_grid in resolutions:
        logical = [f for fs in _logical_frames(sprite_set, res_grid).values() for f in fs]
        stats = color_stats(logical)
        plans: list[tuple[str, Palette | None, int | None]] = [("truecolor", None, None)]
        seen_lossless = False
        if locked is not None:
            plans.append(("locked", locked, len(locked)))
        for size in pal_conf["candidates"]:
            capped = min(size, MAX_INDEXED)
            if seen_lossless:
                continue
            pal = build_palette(stats, capped, pal_conf["algorithm"], pal_conf["distance"], pal_conf["protect"],
                                bool(pal_conf["auto_protect"]))
            seen_lossless = pal.lossless
            plans.append((f"p{size}", pal, size))
        for plan_key, palette, requested in plans:
            key = f"{res_name}-{plan_key}"
            variant = build_variant(sprite_set, res_grid, palette, conf, key)
            if palette is not None:
                palettes[key] = palette
            protected = list(palette.protected) if palette is not None else list(pal_conf["protect"])
            source_flat = [f for a in sprite_set.animations for f in a.frames]
            for fmt, mem, details, encoded, sparse in _format_candidates(variant, formats, conf):
                if mem is None:
                    skipped.append({"candidate": f"{key}-{fmt}", "reason": details.get("skipped", "")})
                    continue
                frames = variant.canvas_frames
                if encoded is False:  # lossy format, no encoder here
                    quality = QualityReport(measured=False, grade="unmeasured",
                                            notes=["ASTC quality unmeasured: install astcenc (ARM) to measure it"])
                    frames = None
                elif encoded is not None:
                    frames = reconstruct(variant, encoded)
                    quality = compare(_source_frames(sprite_set), frames, protected, thresholds)
                else:
                    quality = _quality(sprite_set, frames, protected, thresholds, variant.lossless)
                quality = _apply_preserve(quality, conf["preserve"], thresholds)
                if frames is not None:
                    details["pixels"] = pixel_diff(source_flat, [f for n in frames for f in frames[n]])
                file_bytes = details.pop("file_bytes", None)
                if file_bytes is None and fmt in ("rgba8", "indexed", "sparse_indexed"):
                    file_bytes = _png_bytes(variant.index_atlas if fmt != "rgba8" else variant.atlas)
                details = {
                    **details,
                    "bytes": {"gpu_estimate": int(mem), "file": file_bytes, "device_measured": None},
                    "atlas": [variant.packing.width, variant.packing.height],
                    "unique_frames": len(variant.dedupe.unique),
                    "duplicate_frames": variant.dedupe.duplicates,
                    "trimmed_area": int(sum(u.size[0] * u.size[1] for u in variant.dedupe.unique)),
                }
                cid = f"{key}-{fmt}"
                candidates.append(Candidate(
                    cid, _label(res_name, res_grid, palette, fmt, requested), res_name,
                    len(palette) if palette is not None else None, fmt, int(mem),
                    100.0 * (1 - mem / base) if base else 0.0, quality, details,
                    variant=variant, frames=frames, sparse=sparse))

    recommended, best_q, smallest = _decide(candidates, target, bool(conf.get("lossless", False)))
    return OptimizationResult(sprite_set, conf, grid, base, candidates, recommended, best_q, smallest, palettes,
                              skipped)


def _apply_preserve(q: QualityReport, preserve: dict, t: Thresholds) -> QualityReport:
    """`preserve.silhouette/pivot: false` lift those checks out of the grade."""
    if not q.measured or q.grade == "lossless":
        return q
    relaxed = Thresholds(**{**t.__dict__})
    if not preserve.get("silhouette", True):
        relaxed.good_iou = relaxed.excellent_iou = 0.0
    if not preserve.get("pivot", True):
        relaxed.pivot_shift = float("inf")
    q.grade, q.notes = grade(q, relaxed)
    return q


def _quality_key(c: Candidate) -> tuple:
    q = c.quality
    return (GRADE_RANK.get(q.grade, 0), -(q.delta_e_mean if q.delta_e_mean is not None else 9.0),
            -(q.flicker or 0.0), -c.memory_bytes)


def _decide(candidates: list[Candidate], target: float,
            lossless: bool = False) -> tuple[Candidate | None, Candidate | None, Candidate | None]:
    pool = [c for c in candidates if c.verdict != "source"]
    for c in pool:
        pixels = c.details.get("pixels")
        if lossless and not (pixels and pixels["visible_equal"]):
            c.verdict = "changed" if pixels else "unmeasured"
        elif c.reduction + 1e-9 < target:
            c.verdict = "below_target"
        elif c.quality.grade == "unmeasured":
            c.verdict = "unmeasured"
        elif c.quality.grade == "review":
            c.verdict = "review"
        else:
            c.verdict = "candidate"
    ok = [c for c in pool if c.verdict == "candidate"]
    recommended = None
    if ok:
        # Best grade first, then the smaller texture: within one grade the memory is the point.
        recommended = max(ok, key=lambda c: (GRADE_RANK[c.quality.grade], -c.memory_bytes,
                                             -(c.quality.delta_e_mean or 0.0)))
        recommended.verdict = "recommended"
    measured = [c for c in pool if c.quality.measured]
    best_q = max(measured, key=_quality_key) if measured else None
    smallest = min(pool, key=lambda c: (c.memory_bytes, -GRADE_RANK.get(c.quality.grade, 0))) if pool else None
    return recommended, best_q, smallest
