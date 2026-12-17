# SPDX-License-Identifier: Apache-2.0
"""`pixel-forge` — analyze, optimize, compare and export game-ready pixel-art animations.

    pixel-forge demo ./swordsman                       # a synthetic set to try everything on
    pixel-forge analyze ./swordsman                    # cost today, native grid, waste
    pixel-forge optimize ./swordsman --out ./pf        # candidates, report.json, compare.html
    pixel-forge export ./swordsman --out ./pf/export   # recommended candidate (or --candidate ID)
    pixel-forge palette-lock ./swordsman --size 64 --out palette.lock.json
    pixel-forge verify approved/report.json pf/report.json
    pixel-forge figure docs/assets/attack-paladin.gif --frames 0,10,20 --out compare.png
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

from . import __version__
from .analysis import figures
from .analysis.report import analyze
from .compression.formats import mib
from .config import PRESETS, load_config
from .core import load_sprite_set, save_sprite_set
from .exporters.export import ENGINES, export
from .optimization.optimizer import GRADE_LABELS, VERDICT_LABELS, OptimizationResult, optimize
from .palette.lock import write_lock
from .palette.quantize import MAX_INDEXED, build_palette, color_stats
from .quality.regression import verify
from .sheet import ALPHA_POLICIES, quantize_sheet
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
    conf = load_config(args.config, preset=args.preset)
    if args.target is not None:
        conf["target_memory_reduction"] = args.target
    if args.trim_margin is not None:
        conf["packing"]["trim_margin"] = args.trim_margin
    result = optimize(sprite_set, conf)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(_table(result))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        table = figures.write_csv(result, out / "results.csv")
        page = viewer.write(result, out / "compare.html", _input_arg(args), embed=args.embed)
        if not args.json:
            print(f"\nreport: {out / 'report.json'}\ntable: {table}\ncompare: {page}")
        if args.export:
            chosen = result.recommended or result.best_quality
            if chosen is not None:
                exported = export(result, chosen, out / "export", tuple(args.engines))
                if not args.json:
                    print(f"export: {exported}")
    return 0


def cmd_export(args) -> int:
    sprite_set = load_sprite_set(args.input)
    conf = load_config(args.config, preset=args.preset)
    if args.trim_margin is not None:
        conf["packing"]["trim_margin"] = args.trim_margin
    result = optimize(sprite_set, conf)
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


def _default_picks(result: OptimizationResult) -> list[str]:
    """Source-resolution true colour RGB tiles, plus the smallest palette and the smallest
    exact palette in indexed tiles: the storage-only change next to the colour changes."""
    picks = []
    pool = [c for c in result.candidates if c.resolution == "source" and c.variant is not None]
    rgb = [c for c in pool if c.format == "rgb_tiles"]
    if rgb:
        picks.append(rgb[0].id)
    idx = [c for c in pool if c.format == "indexed_tiles"]
    lossy = [c for c in idx if not c.variant.palette.lossless]
    if lossy:
        picks.append(min(lossy, key=lambda c: len(c.variant.palette)).id)
        picks.append(max(lossy, key=lambda c: len(c.variant.palette)).id)
    exact = [c for c in idx if c.variant.palette.lossless]
    if exact:
        picks.append(exact[0].id)
    return list(dict.fromkeys(picks))


def cmd_figure(args) -> int:
    sprite_set = load_sprite_set(args.input)
    conf = load_config(args.config)
    if args.target is not None:
        conf["target_memory_reduction"] = args.target
    result = optimize(sprite_set, conf)
    picks = [c for c in (args.candidates or "").split(",") if c] or _default_picks(result)
    frames = [int(v) for v in args.frames.split(",") if v.strip()]
    title = args.title or f"{sprite_set.name}: {sprite_set.frame_count()} frames, {sprite_set.canvas[0]}x{sprite_set.canvas[1]}"
    fig = figures.comparison_figure(result, picks, frames, args.out, scale=args.scale, title=title)
    print(f"wrote {fig}")
    if args.chart:
        chart = figures.storage_chart(result, picks, args.chart, title=f"{sprite_set.name}: bytes after each step",
                                      target=conf["target_memory_reduction"])
        print(f"wrote {chart}")
    if args.csv:
        print(f"wrote {figures.write_csv(result, args.csv)}")
    for cid in ["source", *picks]:
        c = result.by_id(cid)
        px = c.details.get("pixels") or {}
        print(f"  {cid:32s} {c.memory_bytes:>10,} B  {c.reduction:6.2f}%  MAE {px.get('rgb_mae', 0):.4f}  "
              f"changed {px.get('rgb_changed', 0):,}  screen unchanged {px.get('visible_equal', True)}")
    return 0


def cmd_quantize_sheet(args) -> int:
    report = quantize_sheet(
        args.sheet,
        out_index=args.out_index,
        out_palette=args.out_palette,
        out_preview=args.out_preview,
        out_palette_lock=args.save_palette_lock,
        out_report=args.report,
        colors=args.colors,
        algorithm=args.algorithm,
        distance=args.distance,
        auto_protect=args.auto_protect,
        protect=[c for c in (args.protect or "").split(",") if c.strip()],
        palette_lock=args.palette_lock,
        alpha_policy=args.alpha_policy,
        max_mae=args.max_mae,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        st = report["status"]
        if st == "skipped_semi_alpha":
            print(f"{args.sheet}: skipped ({report['reason']})")
        else:
            b = report["bytes"]
            q = report["quality"]
            print(
                f"{args.sheet}: {st} | {report['palette']['colors']} colours ({report['palette']['algorithm']}/{report['palette']['distance']}) | "
                f"{b['indexed_gpu']:,} B ({b['reduction_percent']:.2f}% saved) | MAE {q['rgb_mae']:.4f} | large16 {q['rgb_large']}"
            )
    if report["status"] == "threshold_exceeded":
        return 1
    return 0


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
    o.add_argument("--preset", choices=sorted(PRESETS), help="built-in optimization preset")
    o.add_argument("--target", type=float, help="target memory reduction in percent (overrides the config)")
    o.add_argument("--trim-margin", type=int, help="transparent margin in px kept around each trimmed frame")
    o.add_argument("--out", type=Path, help="write report.json and compare.html here")
    o.add_argument("--export", action="store_true", help="also export the recommended candidate to OUT/export")
    o.add_argument("--engines", type=lambda s: [e for e in s.split(",") if e], default=list(ENGINES))
    o.add_argument("--embed", choices=("all", "shown"), default="all", help="frames compare.html embeds")
    o.add_argument("--json", action="store_true", help="print the optimization report as JSON")
    o.set_defaults(func=cmd_optimize)

    e = sub.add_parser("export", help="write one candidate as game files")
    e.add_argument("input", type=Path)
    e.add_argument("--config", type=Path)
    e.add_argument("--preset", choices=sorted(PRESETS), help="built-in optimization preset")
    e.add_argument("--trim-margin", type=int, help="transparent margin in px kept around each trimmed frame")
    e.add_argument("--candidate", help="candidate id from the report (default: the recommended one)")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--engines", type=lambda s: [x for x in s.split(",") if x], default=list(ENGINES))
    e.set_defaults(func=cmd_export)

    qs = sub.add_parser("quantize-sheet", help="quantize a packed RGBA sheet to R8 index + 256x1 LUT")
    qs.add_argument("sheet", type=Path)
    qs.add_argument("--out-index", type=Path, required=True)
    qs.add_argument("--out-palette", type=Path, required=True)
    qs.add_argument("--out-preview", type=Path)
    qs.add_argument("--palette-lock", type=Path, help="reuse a locked palette.lock.json")
    qs.add_argument("--save-palette-lock", type=Path, help="write the built palette as palette.lock.json")
    qs.add_argument("--report", type=Path, help="write the schema-v1 JSON report here")
    qs.add_argument("--colors", type=int, default=MAX_INDEXED)
    qs.add_argument("--algorithm", choices=("kmeans", "median-cut"), default="kmeans")
    qs.add_argument("--distance", choices=("oklab", "rgb", "weighted", "redmean"), default="oklab")
    qs.add_argument("--auto-protect", action="store_true")
    qs.add_argument("--protect", help="comma-separated #RRGGBB colours to always keep")
    qs.add_argument("--alpha-policy", choices=ALPHA_POLICIES, default="strict-binary")
    qs.add_argument("--max-mae", type=float, help="fail (exit 1) if RGB MAE exceeds this value")
    qs.add_argument("--json", action="store_true")
    qs.set_defaults(func=cmd_quantize_sheet)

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

    f = sub.add_parser("figure", help="before/after picture (and bytes chart, CSV) for chosen candidates")
    f.add_argument("input", type=Path, help="a sprite-set folder or an animated GIF/PNG/WebP")
    f.add_argument("--config", type=Path)
    f.add_argument("--target", type=float)
    f.add_argument("--candidates", help="comma-separated candidate ids (default: RGB tiles and indexed tiles)")
    f.add_argument("--frames", default="0", help="comma-separated frame numbers, counted from 0 over all animations")
    f.add_argument("--scale", type=int, default=2)
    f.add_argument("--title")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--chart", type=Path, help="also write a bytes chart here")
    f.add_argument("--csv", type=Path, help="also write every candidate's numbers here")
    f.set_defaults(func=cmd_figure)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for engine in getattr(args, "engines", []) or []:
        if engine not in ENGINES:
            raise SystemExit(f"unknown engine {engine!r}; choose from {', '.join(ENGINES)}")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
