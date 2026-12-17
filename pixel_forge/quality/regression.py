# SPDX-License-Identifier: Apache-2.0
"""Animation quality regression: a new optimization report against an approved baseline.

`pixel-forge verify baseline.json new.json` fails (exit 1) when, for the candidate the baseline
shipped (or `--candidate`), any measured quality got worse beyond its tolerance, the grade
dropped, or memory grew beyond `memory_growth`. Use it in CI after regenerating or re-optimizing
a character so a palette or pipeline change cannot silently degrade a shipped animation.
"""
from __future__ import annotations

from dataclasses import dataclass

from .metrics import GRADE_RANK

# metric -> (direction, absolute tolerance); direction +1 means larger is better
TOLERANCES = {
    "silhouette_iou": (+1, 0.002),
    "delta_e_mean": (-1, 0.002),
    "delta_e_p99": (-1, 0.01),
    "flicker": (-1, 0.002),
    "pivot_shift": (-1, 0.25),
}


@dataclass
class Finding:
    metric: str
    baseline: float | str | None
    current: float | str | None
    message: str


def _candidate(report: dict, cid: str) -> dict:
    for c in report["candidates"]:
        if c["id"] == cid:
            return c
    raise KeyError(f"candidate {cid!r} is not in the report")


def _verify_sheet_indexed(baseline: dict, current: dict, memory_growth: float) -> list[Finding]:
    findings: list[Finding] = []
    if baseline.get("status") != current.get("status"):
        findings.append(Finding("status", baseline.get("status"), current.get("status"),
                                f"status changed {baseline.get('status')} -> {current.get('status')}"))
    oq, nq = baseline.get("quality") or {}, current.get("quality") or {}
    if oq and nq:
        if nq.get("alpha_changed", 0) > oq.get("alpha_changed", 0):
            findings.append(Finding("alpha_changed", oq.get("alpha_changed"), nq.get("alpha_changed"),
                                    f"alpha_changed {oq.get('alpha_changed')} -> {nq.get('alpha_changed')}"))
        if nq.get("rgb_mae", 0.0) > oq.get("rgb_mae", 0.0) + 0.05:
            findings.append(Finding("rgb_mae", oq.get("rgb_mae"), nq.get("rgb_mae"),
                                    f"rgb_mae {oq.get('rgb_mae'):.4f} -> {nq.get('rgb_mae'):.4f} (tolerance 0.05)"))
        if nq.get("delta_e_mean", 0.0) > oq.get("delta_e_mean", 0.0) + 0.002:
            findings.append(Finding("delta_e_mean", oq.get("delta_e_mean"), nq.get("delta_e_mean"),
                                    f"delta_e_mean {oq.get('delta_e_mean'):.4f} -> {nq.get('delta_e_mean'):.4f} (tolerance 0.002)"))
    ob = (baseline.get("bytes") or {}).get("indexed_gpu")
    nb = (current.get("bytes") or {}).get("indexed_gpu")
    if ob is not None and nb is not None and nb > ob * (1 + memory_growth):
        findings.append(Finding("indexed_gpu", ob, nb, f"indexed_gpu grew {ob} -> {nb} bytes"))
    return findings


def verify(baseline: dict, current: dict, candidate: str | None = None, memory_growth: float = 0.0) -> list[Finding]:
    if baseline.get("kind") == "pixel-forge-sheet-indexed" or current.get("kind") == "pixel-forge-sheet-indexed":
        return _verify_sheet_indexed(baseline, current, memory_growth)
    cid = candidate or baseline.get("shipped") or baseline.get("recommended")
    if not cid:
        raise ValueError("the baseline names no shipped or recommended candidate; pass --candidate")
    old, new = _candidate(baseline, cid), _candidate(current, cid)
    findings: list[Finding] = []
    oq, nq = old["quality"], new["quality"]
    if GRADE_RANK.get(nq["grade"], 0) < GRADE_RANK.get(oq["grade"], 0):
        findings.append(Finding("grade", oq["grade"], nq["grade"], f"grade dropped {oq['grade']} -> {nq['grade']}"))
    for metric, (direction, tol) in TOLERANCES.items():
        a, b = oq.get(metric), nq.get(metric)
        if a is None or b is None:
            continue
        if direction * (b - a) < -tol:
            findings.append(Finding(metric, a, b, f"{metric} {a:.4f} -> {b:.4f} (tolerance {tol})"))
    for colour, loss in nq.get("protected_loss", {}).items():
        before = oq.get("protected_loss", {}).get(colour, 0.0)
        if loss > before + 0.02:
            findings.append(Finding(f"protected {colour}", before, loss, f"important colour {colour} lost {loss:.1%} (was {before:.1%})"))
    if new["memory_bytes"] > old["memory_bytes"] * (1 + memory_growth):
        findings.append(Finding("memory_bytes", old["memory_bytes"], new["memory_bytes"],
                                f"memory grew {old['memory_bytes']} -> {new['memory_bytes']} bytes"))
    return findings
