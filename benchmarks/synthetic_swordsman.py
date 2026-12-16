# SPDX-License-Identifier: Apache-2.0
"""Benchmark: the optimizer on the synthetic swordsman, clean and with colour noise.

    python benchmarks/synthetic_swordsman.py [--scale 4] [--noise 0 6] [--json out.json]

Prints, per variant, the recommended / best-quality / smallest candidates with their memory,
reduction and measured quality, and how long the run took. The numbers are measurements on a
synthetic set, not a promise for real characters: run `pixel-forge optimize` on your own frames.
Set PIXELFORGE_ASTCENC (or put astcenc on PATH) to include measured ASTC quality.
"""
from __future__ import annotations

import argparse
import json
import time

from pixel_forge.compression import astc
from pixel_forge.config import normalize
from pixel_forge.optimization.optimizer import optimize
from pixel_forge.synthetic import swordsman


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--noise", type=int, nargs="+", default=[0, 6])
    parser.add_argument("--json")
    args = parser.parse_args()
    rows = []
    print(f"astcenc: {astc.find_astcenc() or 'not found (ASTC quality unmeasured)'}")
    for noise in args.noise:
        sprite_set = swordsman(scale=args.scale, noise=noise)
        start = time.perf_counter()
        result = optimize(sprite_set, normalize({}))
        seconds = time.perf_counter() - start
        print(f"\n## scale x{args.scale}, noise ±{noise}: {sprite_set.frame_count()} frames, "
              f"grid {result.grid.method} x{result.grid.scale_x:g}, {seconds:.2f}s, {len(result.candidates)} candidates")
        print("| role | candidate | grade | ΔE mean | flicker | memory (KiB) | reduction |")
        print("|---|---|---|---|---|---|---|")
        for role, c in (("baseline", result.by_id("source")), ("recommended", result.recommended),
                        ("best quality", result.best_quality), ("smallest", result.smallest)):
            if c is None:
                print(f"| {role} | — | | | | | |")
                continue
            q = c.quality
            de = "—" if q.delta_e_mean is None else f"{q.delta_e_mean:.4f}"
            fl = "—" if q.flicker is None else f"{q.flicker:.2%}"
            print(f"| {role} | {c.label} | {q.grade} | {de} | {fl} | {c.memory_bytes / 1024:.1f} | {c.reduction:.1f}% |")
        rows.append({"noise": noise, "seconds": round(seconds, 3), **result.to_dict()})
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
