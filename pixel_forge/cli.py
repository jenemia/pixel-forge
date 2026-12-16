# SPDX-License-Identifier: Apache-2.0
"""`pixel-forge` — analyze, optimize, compare and export game-ready pixel-art animations.

    pixel-forge demo ./swordsman                       # a synthetic set to try everything on
    pixel-forge analyze ./swordsman                    # cost today, native grid, waste
    pixel-forge optimize ./swordsman --out ./pf        # candidates, report.json, compare.html
    pixel-forge export ./swordsman --out ./pf/export   # recommended candidate (or --candidate ID)
    pixel-forge palette-lock ./swordsman --size 64 --out palette.lock.json
    pixel-forge verify approved/report.json pf/report.json
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

from . import __version__
from .analysis.report import analyze
from .compression.formats import mib
from .config import load_config
from .core import load_sprite_set, save_sprite_set
from .exporters.export import ENGINES, export
from .optimization.optimizer import GRADE_LABELS, VERDICT_LABELS, OptimizationResult, optimize
from .palette.lock import write_lock
from .palette.quantize import build_palette, color_stats
from .quality.regression import verify
from .viewer import html as viewer


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * (width - _width(text))


def _table(result: OptimizationResult) -> str:
    rows = [("변환 결과", "화질", "메모리", "절감", "판정")]
    for c in result.candidates:
        rows.append((c.label, GRADE_LABELS.get(c.quality.grade, c.quality.grade), f"{mib(c.memory_bytes):.3f} MiB",
                     f"{c.reduction:.1f}%", VERDICT_LABELS.get(c.verdict, c.verdict)))
    widths = [max(_width(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(_pad(r[i], widths[i]) for i in range(len(r))).rstrip() for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    summary = []
    if result.recommended:
        summary.append(f"추천: {result.recommended.label} ({result.recommended.id})")
    else:
        summary.append(f"목표 {result.config['target_memory_reduction']:.0f}% 를 만족하는 후보가 없습니다.")
    if result.best_quality:
        summary.append(f"최고 화질: {result.best_quality.label} ({result.best_quality.id})")
    if result.smallest:
        summary.append(f"최소 메모리: {result.smallest.label} ({result.smallest.id})")
    return "\n".join(lines + [""] + summary)


def _input_arg(args) -> str:
    return str(args.input) + (f" --config {args.config}" if getattr(args, "config", None) else "")


def cmd_demo(args) -> int:
    from .synthetic import swordsman  # noqa: PLC0415

    path = save_sprite_set(swordsman(scale=args.scale, noise=args.noise), args.out)
    print(f"wrote {path}")
    return 0


def cmd_analyze(args) -> int:
    report = analyze(load_sprite_set(args.input))
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    g = report["native_grid"]
    m = report["memory"]
    print(f"{report['sprite_set']}: {report['frames']} frames on {report['canvas'][0]}x{report['canvas'][1]}")
    print(f"  baseline RGBA8           {mib(m['baseline_rgba8_bytes']):.3f} MiB")
    print(f"  trimmed + deduped RGBA8  {mib(m['trimmed_unique_rgba8_bytes']):.3f} MiB "
          f"({report['frames_detail']['duplicates']} duplicate frames)")
    print(f"  native grid              {g['method']}: x{g['scale_x']:g} / x{g['scale_y']:g} -> {g['logical'][0]}x{g['logical'][1]}")
    print(f"  colours                  {report['colors']['unique']} unique")
    print(f"  semi-transparent pixels  {report['alpha']['semi_transparent_share']:.1%} of visible")
    print(f"  empty {report['tiles']['tile']}px tiles          {report['tiles']['empty_share']:.1%}")
    return 0


def cmd_optimize(args) -> int:
    sprite_set = load_sprite_set(args.input)
    conf = load_config(args.config)
    if args.target is not None:
        conf["target_memory_reduction"] = args.target
    result = optimize(sprite_set, conf)
    print(_table(result))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        page = viewer.write(result, out / "compare.html", _input_arg(args), embed=args.embed)
        print(f"\nreport: {out / 'report.json'}\ncompare: {page}")
        if args.export:
            chosen = result.recommended or result.best_quality
            if chosen is not None:
                print(f"export: {export(result, chosen, out / 'export', tuple(args.engines))}")
    return 0


def cmd_export(args) -> int:
    sprite_set = load_sprite_set(args.input)
    result = optimize(sprite_set, load_config(args.config))
    if args.candidate:
        cand = result.by_id(args.candidate)
    else:
        cand = result.recommended
        if cand is None:
            print("no candidate meets the target; pass --candidate (see `pixel-forge optimize`)", file=sys.stderr)
            return 2
    if cand.variant is None:
        print("the source baseline is not exportable; pick a candidate", file=sys.stderr)
        return 2
    print(f"{cand.label} ({cand.id}): {mib(cand.memory_bytes):.3f} MiB, {cand.reduction:.1f}% 절감")
    print(f"wrote {export(result, cand, args.out, tuple(args.engines))}")
    return 0


def cmd_palette_lock(args) -> int:
    sprite_set = load_sprite_set(args.input)
    conf = load_config(args.config)
    pal_conf = conf["palette"]
    palette = build_palette(color_stats(sprite_set.all_frames()), args.size, args.algorithm or pal_conf["algorithm"],
                            pal_conf["distance"], pal_conf["protect"], bool(pal_conf["auto_protect"]))
    path = write_lock(args.out, palette, f"pixel-forge palette-lock {sprite_set.name}")
    print(f"locked {len(palette)} colours ({palette.algorithm}, {len(palette.protected)} protected) -> {path}")
    return 0


def cmd_verify(args) -> int:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    current = json.loads(Path(args.current).read_text(encoding="utf-8"))
    findings = verify(baseline, current, args.candidate, args.memory_growth)
    for f in findings:
        print(f"REGRESSION {f.message}")
    if not findings:
        print("no regression")
    return 1 if findings else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pixel-forge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"pixel-forge {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="write a synthetic swordsman sprite set")
    d.add_argument("out", type=Path)
    d.add_argument("--scale", type=int, default=4)
    d.add_argument("--noise", type=int, default=0)
    d.set_defaults(func=cmd_demo)

    a = sub.add_parser("analyze", help="memory, native grid, colours and waste of a sprite set")
    a.add_argument("input", type=Path)
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_analyze)

    o = sub.add_parser("optimize", help="build and compare candidates against a memory target")
    o.add_argument("input", type=Path)
    o.add_argument("--config", type=Path)
    o.add_argument("--target", type=float, help="target memory reduction in percent (overrides the config)")
    o.add_argument("--out", type=Path, help="write report.json and compare.html here")
    o.add_argument("--export", action="store_true", help="also export the recommended candidate to OUT/export")
    o.add_argument("--engines", type=lambda s: [e for e in s.split(",") if e], default=list(ENGINES))
    o.add_argument("--embed", choices=("all", "shown"), default="all", help="frames compare.html embeds")
    o.set_defaults(func=cmd_optimize)

    e = sub.add_parser("export", help="write one candidate as game files")
    e.add_argument("input", type=Path)
    e.add_argument("--config", type=Path)
    e.add_argument("--candidate", help="candidate id from the report (default: the recommended one)")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--engines", type=lambda s: [x for x in s.split(",") if x], default=list(ENGINES))
    e.set_defaults(func=cmd_export)

    pl = sub.add_parser("palette-lock", help="build a shared palette and lock it permanently")
    pl.add_argument("input", type=Path)
    pl.add_argument("--size", type=int, required=True)
    pl.add_argument("--algorithm", choices=("median-cut", "kmeans"))
    pl.add_argument("--config", type=Path)
    pl.add_argument("--out", type=Path, required=True)
    pl.set_defaults(func=cmd_palette_lock)

    v = sub.add_parser("verify", help="fail when an optimization report regressed against a baseline")
    v.add_argument("baseline", type=Path)
    v.add_argument("current", type=Path)
    v.add_argument("--candidate")
    v.add_argument("--memory-growth", type=float, default=0.0, help="allowed memory growth, fraction")
    v.set_defaults(func=cmd_verify)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for engine in getattr(args, "engines", []) or []:
        if engine not in ENGINES:
            raise SystemExit(f"unknown engine {engine!r}; choose from {', '.join(ENGINES)}")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
