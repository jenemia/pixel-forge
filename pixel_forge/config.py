# SPDX-License-Identifier: Apache-2.0
"""The optimization request (JSON, or YAML when PyYAML is installed).

    optimization:
      target_memory_reduction: 90        # percent, against one RGBA8 texture per source frame
      preserve: {silhouette: true, pivot: true, animation_timing: true}
      palette:
        candidates: [16, 32, 48, 64, 128, 256]
        algorithm: median-cut             # median-cut | kmeans
        distance: oklab                   # oklab | weighted (2ΔR²+4ΔG²+3ΔB²) | rgb | redmean
        protect: ["#FF2030"]              # colours that always keep a slot
        auto_protect: true                # also protect colours the palette would lose
        lock: null                        # palette.lock.json to use as-is
      resolution: {detect_native_pixel_grid: true, allow_measured_grid: true}
      compression:
        candidates: [rgba8, indexed, sparse_indexed, rgb_tiles, indexed_tiles, astc_4x4]
        tile: 8
      packing: {padding: 1, max_size: 4096, power_of_two: false, mipmaps: false}
      dedupe: {tolerance: 0}
      quality: {}                          # overrides of quality.metrics.Thresholds
      lossless: false                      # true: a candidate that changes what the screen shows
                                           # (a visible colour or an alpha) is never recommended

Every key is optional; `DEFAULTS` is the request above minus `protect` and `lock`.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .compression.formats import FORMATS
from .palette.colorspace import DISTANCES
from .palette.quantize import QUANTIZERS

DEFAULTS: dict = {
    "target_memory_reduction": 90.0,
    "preserve": {"silhouette": True, "pivot": True, "animation_timing": True},
    "palette": {"candidates": [16, 32, 48, 64, 128, 256], "algorithm": "median-cut", "distance": "oklab",
                "protect": [], "auto_protect": True, "lock": None},
    "resolution": {"detect_native_pixel_grid": True, "allow_measured_grid": True},
    "compression": {"candidates": ["rgba8", "indexed", "sparse_indexed", "rgb_tiles", "indexed_tiles", "astc_4x4"],
                    "tile": 8},
    "packing": {"padding": 1, "trim_margin": 0, "max_size": 4096, "power_of_two": False, "mipmaps": False},
    "dedupe": {"tolerance": 0.0},
    "quality": {},
    "lossless": False,
}

PRESETS: dict[str, dict] = {
    "mobile-indexed-255": {
        "target_memory_reduction": 70.0,
        "palette": {"candidates": [255], "algorithm": "kmeans", "distance": "oklab", "auto_protect": False},
        "resolution": {"detect_native_pixel_grid": False, "allow_measured_grid": False},
        "compression": {"candidates": ["indexed"]},
    },
    "mobile-pft1-255": {
        "target_memory_reduction": 85.0,
        "palette": {"candidates": [255], "algorithm": "kmeans", "distance": "oklab", "auto_protect": False},
        "resolution": {"detect_native_pixel_grid": False, "allow_measured_grid": False},
        "compression": {"candidates": ["indexed_tiles"]},
    },
    "lossless-rgb-tiles": {
        "target_memory_reduction": 65.0,
        "lossless": True,
        "palette": {"candidates": []},
        "resolution": {"detect_native_pixel_grid": False, "allow_measured_grid": False},
        "compression": {"candidates": ["rgb_tiles"]},
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def parse_hex(value: str) -> tuple[int, int, int]:
    text = value.strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"colour {value!r} is not #RRGGBB")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def normalize(raw: dict | None, preset: str | None = None) -> dict:
    raw = raw or {}
    base = DEFAULTS
    preset_name = preset or raw.get("preset") or (raw.get("optimization") or {}).get("preset")
    if preset_name is not None:
        if preset_name not in PRESETS:
            raise ValueError(f"unknown preset {preset_name!r}; choose from {', '.join(PRESETS)}")
        base = _merge(base, PRESETS[preset_name])
    conf = _merge(base, raw.get("optimization", raw))
    target = float(conf["target_memory_reduction"])
    if not 0 <= target < 100:
        raise ValueError("target_memory_reduction is a percentage in [0, 100)")
    conf["target_memory_reduction"] = target
    pal = conf["palette"]
    if pal["algorithm"] not in QUANTIZERS or pal["algorithm"] == "exact":
        raise ValueError(f"palette.algorithm must be one of median-cut, kmeans; got {pal['algorithm']!r}")
    if pal["distance"] not in DISTANCES:
        raise ValueError(f"palette.distance must be one of {', '.join(DISTANCES)}")
    sizes = sorted({int(s) for s in pal["candidates"]})
    if any(s < 2 for s in sizes):
        raise ValueError("palette candidates must be at least 2 colours")
    pal["candidates"] = sizes
    pal["protect"] = [parse_hex(c) if isinstance(c, str) else tuple(int(v) for v in c) for c in pal.get("protect") or []]
    for name in conf["compression"]["candidates"]:
        if name not in FORMATS:
            raise ValueError(f"unknown compression candidate {name!r}; choose from {', '.join(FORMATS)}")
    trim_margin = int(conf["packing"].get("trim_margin", 0))
    if trim_margin < 0:
        raise ValueError(f"packing.trim_margin must be >= 0, got {trim_margin}")
    conf["packing"]["trim_margin"] = trim_margin
    conf["dedupe"]["tolerance"] = float(conf["dedupe"]["tolerance"])
    conf["lossless"] = bool(conf.get("lossless", False))
    return conf


def load_config(path: str | Path | None, preset: str | None = None) -> dict:
    if path is None:
        return normalize({}, preset=preset)
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # noqa: PLC0415 — optional
        except ImportError:
            raise SystemExit(f"{path} is YAML: install PyYAML (pip install 'sprite-gen[yaml]') or use JSON") from None
        return normalize(yaml.safe_load(text), preset=preset)
    return normalize(json.loads(text), preset=preset)
