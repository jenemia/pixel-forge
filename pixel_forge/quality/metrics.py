# SPDX-License-Identifier: Apache-2.0
"""How much a candidate lost against the source animation, measured on the source canvas.

Per frame (candidate re-expanded to the source canvas, as the GPU would draw it):

- `silhouette_iou`   IoU of the opaque masks (alpha ≥ 128) — outline changes.
- `delta_e_mean/p99` OKLab ΔE over pixels opaque in both (0.02 ≈ just noticeable).
- `psnr`             on alpha-premultiplied RGB, for people who think in dB (null in JSON = identical).

Across the animation:

- `flicker`          of the pixels that do not change between consecutive source frames, the
                     share that do change in the candidate — palette/encoder shimmer you only
                     see while it plays.
- `protected_loss`   share of pixels of each protected (important) colour that drifted more
                     than PROTECT_LOSS_DE — the "the face lost its eyes" check.
- `pivot_shift`      distance the foot pivot moved (pixels).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..optimization.frames import foot_pivot
from ..palette.colorspace import srgb_to_oklab

ALPHA = 128
STILL_DE = 0.004
CHANGED_DE = 0.02
PROTECT_LOSS_DE = 0.05


@dataclass
class Thresholds:
    """Grades (`excellent` > `good` > `review`). Defaults are starting points; tune per project."""
    excellent_de_mean: float = 0.012
    excellent_de_p99: float = 0.06
    excellent_iou: float = 0.995
    excellent_flicker: float = 0.005
    good_de_mean: float = 0.03
    good_de_p99: float = 0.12
    good_iou: float = 0.98
    good_flicker: float = 0.02
    protected_loss: float = 0.10
    pivot_shift: float = 0.5

    @classmethod
    def from_dict(cls, data: dict | None) -> "Thresholds":
        data = data or {}
        known = {k: float(v) for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class QualityReport:
    measured: bool
    silhouette_iou: float | None = None
    delta_e_mean: float | None = None
    delta_e_p99: float | None = None
    psnr: float | None = None
    flicker: float | None = None
    protected_loss: dict[str, float] = field(default_factory=dict)
    pivot_shift: float | None = None
    grade: str = "unmeasured"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        for k, v in list(data.items()):
            if isinstance(v, float):
                data[k] = round(v, 6) if np.isfinite(v) else None
        data["protected_loss"] = {k: round(v, 6) for k, v in self.protected_loss.items()}
        return data


def _lab(frames: np.ndarray) -> np.ndarray:
    return srgb_to_oklab(frames[..., :3].astype(np.float64))


def compare(source: dict[str, list[np.ndarray]], candidate: dict[str, list[np.ndarray]],
            protected: list[tuple[int, int, int]] | None = None,
            thresholds: Thresholds | None = None) -> QualityReport:
    t = thresholds or Thresholds()
    inter = union = 0
    des: list[np.ndarray] = []
    sq_err = 0.0
    n_px = 0
    still = changed = 0
    protected = protected or []
    p_total = np.zeros(len(protected), np.int64)
    p_lost = np.zeros(len(protected), np.int64)

    src_all, cand_all = [], []
    for name, src_frames in source.items():
        cand_frames = candidate[name]
        src = np.stack(src_frames)
        cand = np.stack(cand_frames)
        src_all += src_frames
        cand_all += cand_frames
        so, co = src[..., 3] >= ALPHA, cand[..., 3] >= ALPHA
        inter += int((so & co).sum())
        union += int((so | co).sum())
        both = so & co
        src_lab, cand_lab = _lab(src), _lab(cand)
        if both.any():
            des.append(np.sqrt(((src_lab[both] - cand_lab[both]) ** 2).sum(-1)))
        pre_s = src[..., :3].astype(np.float64) * (src[..., 3:4] / 255.0)
        pre_c = cand[..., :3].astype(np.float64) * (cand[..., 3:4] / 255.0)
        sq_err += float(((pre_s - pre_c) ** 2).sum())
        n_px += pre_s.size
        if len(src) > 1:
            steps = range(len(src)) if len(src) > 2 else range(1, len(src))
            for i in steps:
                j = i - 1  # with loops, frame 0 compares to the last frame
                base = so[i] & so[j] & co[i] & co[j]
                s_move = np.sqrt(((src_lab[i] - src_lab[j]) ** 2).sum(-1))
                c_move = np.sqrt(((cand_lab[i] - cand_lab[j]) ** 2).sum(-1))
                quiet = base & (s_move <= STILL_DE)
                still += int(quiet.sum())
                changed += int((quiet & (c_move > CHANGED_DE)).sum())
        for k, color in enumerate(protected):
            hit = so & np.all(src[..., :3] == np.array(color, np.uint8), axis=-1)
            if hit.any():
                p_total[k] += int(hit.sum())
                ref = srgb_to_oklab(np.array(color, np.float64))
                lost = (~co[hit]) | (np.sqrt(((cand_lab[hit] - ref) ** 2).sum(-1)) > PROTECT_LOSS_DE)
                p_lost[k] += int(lost.sum())

    de = np.concatenate(des) if des else np.zeros(1)
    mse = sq_err / max(1, n_px)
    report = QualityReport(
        measured=True,
        silhouette_iou=inter / union if union else 1.0,
        delta_e_mean=float(de.mean()),
        delta_e_p99=float(np.percentile(de, 99)),
        psnr=float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse)),
        flicker=changed / still if still else 0.0,
        protected_loss={"#%02X%02X%02X" % c: p_lost[k] / p_total[k] for k, c in enumerate(protected) if p_total[k]},
        pivot_shift=float(np.hypot(*np.subtract(foot_pivot(src_all), foot_pivot(cand_all)))),
    )
    report.grade, report.notes = grade(report, t)
    if mse == 0 and inter == union and float(de.max()) == 0.0:
        report.grade = "lossless"
    return report


def grade(r: QualityReport, t: Thresholds) -> tuple[str, list[str]]:
    notes = []
    worst_protected = max(r.protected_loss.values(), default=0.0)
    if worst_protected > t.protected_loss:
        lost = [c for c, v in r.protected_loss.items() if v > t.protected_loss]
        notes.append(f"important colour lost: {', '.join(lost)}")
    if r.pivot_shift is not None and r.pivot_shift > t.pivot_shift:
        notes.append(f"pivot moved {r.pivot_shift:.2f}px")
    if r.silhouette_iou < t.good_iou:
        notes.append(f"silhouette changed (IoU {r.silhouette_iou:.3f})")
    if r.flicker > t.good_flicker:
        notes.append(f"animation flicker {r.flicker:.1%}")
    if notes or r.delta_e_mean > t.good_de_mean or r.delta_e_p99 > t.good_de_p99:
        return "review", notes
    if (r.delta_e_mean <= t.excellent_de_mean and r.delta_e_p99 <= t.excellent_de_p99
            and r.silhouette_iou >= t.excellent_iou and r.flicker <= t.excellent_flicker):
        return "excellent", notes
    return "good", notes


GRADE_RANK = {"lossless": 4, "excellent": 3, "good": 2, "review": 1, "unmeasured": 0}




# ----------------------------------------------------------------------------- pixel counts

LARGE_RGB_STEP = 16


def pixel_diff(reference: list[np.ndarray], candidate: list[np.ndarray], mae_min_alpha: int = 1,
               visible_alpha: int = ALPHA) -> dict:
    """Plain pixel counts of what changed (docs/pixel-forge.md, "픽셀 변화 집계와 바이트 원장").

    - `rgb_mae`          mean absolute RGB error per channel over pixels whose reference alpha is
                         at least `mae_min_alpha` (1 = every visible pixel; 255 = opaque only).
    - `rgb_changed`      of those pixels, how many differ in at least one channel;
    - `rgb_large`        how many differ by `LARGE_RGB_STEP` (16) or more in at least one channel.
    - `alpha_changed`    pixels whose alpha differs, anywhere.
    - `lost` / `added`   pixels that stopped / started being shown at alpha `visible_alpha` (128).
    - `rgba_changed`     pixels whose full RGBA differs, hidden RGB under alpha 0 included.
    - `visible_colors`   distinct RGB among the candidate's visible pixels (alpha > 0).
    - `visible_equal`    alpha identical and RGB identical wherever the reference is visible:
                         what the screen shows is unchanged.

    MAE does not see colour appearing where the reference was transparent; `added` does.
    """
    if len(reference) != len(candidate):
        raise ValueError(f"{len(reference)} reference frames, {len(candidate)} candidate frames")
    abs_sum = 0
    n_mae = rgb_changed = rgb_large = alpha_changed = lost = added = rgba_changed = 0
    visible_ok = True
    keys = []
    for ref, cand in zip(reference, candidate):
        if ref.shape != cand.shape:
            raise ValueError(f"frame shapes differ: {ref.shape} vs {cand.shape}")
        ra, ca = ref[..., 3], cand[..., 3]
        sel = ra >= max(1, mae_min_alpha)
        d = np.abs(ref[..., :3].astype(np.int16) - cand[..., :3].astype(np.int16))
        ds = d[sel]
        abs_sum += int(ds.sum())
        n_mae += int(sel.sum())
        rgb_changed += int((ds.max(-1) > 0).sum()) if ds.size else 0
        rgb_large += int((ds.max(-1) >= LARGE_RGB_STEP).sum()) if ds.size else 0
        alpha_changed += int((ra != ca).sum())
        lost += int(((ra >= visible_alpha) & (ca < visible_alpha)).sum())
        added += int(((ra < visible_alpha) & (ca >= visible_alpha)).sum())
        rgba_changed += int(np.any(ref != cand, axis=-1).sum())
        vis = ra > 0
        if visible_ok and (not np.array_equal(ra, ca) or np.any(d[vis] > 0)):
            visible_ok = False
        px = cand[ca > 0][:, :3].astype(np.uint32)
        keys.append((px[:, 0] << 16) | (px[:, 1] << 8) | px[:, 2])
    colors = int(np.unique(np.concatenate(keys)).size) if keys else 0
    return {
        "rgb_mae": round(abs_sum / (3 * n_mae), 6) if n_mae else 0.0,
        "mae_pixels": n_mae,
        "rgb_changed": rgb_changed,
        "rgb_large": rgb_large,
        "alpha_changed": alpha_changed,
        "lost": lost,
        "added": added,
        "rgba_changed": rgba_changed,
        "visible_colors": colors,
        "visible_equal": visible_ok,
    }
