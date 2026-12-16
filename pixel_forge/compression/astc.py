# SPDX-License-Identifier: Apache-2.0
"""ASTC through ARM's `astcenc`, when it is installed.

ASTC memory is exact without an encoder (fixed 16 bytes per block), but its *quality* is not: it
depends on the encoder. With `astcenc` (or `astcenc-avx2` / `astcenc-sse4.1` / `astcenc-neon`) on
PATH, or named by `PIXELFORGE_ASTCENC`, the atlas is compressed and decompressed (`-tl`) and the
round trip is measured like any other candidate. Without it the candidate still reports its
memory and says its quality is unmeasured — never a guessed number.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

BINARIES = ("astcenc", "astcenc-avx2", "astcenc-sse4.1", "astcenc-sse2", "astcenc-neon")


def find_astcenc() -> str | None:
    named = os.environ.get("PIXELFORGE_ASTCENC")
    if named:
        return named if Path(named).is_file() or shutil.which(named) else None
    for name in BINARIES:
        found = shutil.which(name)
        if found:
            return found
    return None


def roundtrip(atlas: np.ndarray, block: tuple[int, int], quality: str = "-medium",
              binary: str | None = None) -> np.ndarray | None:
    """The atlas after ASTC compression and decompression (LDR sRGB), or None without an encoder."""
    binary = binary or find_astcenc()
    if binary is None:
        return None
    with tempfile.TemporaryDirectory(prefix="pixelforge-astc-") as tmp:
        src, dst = Path(tmp) / "in.png", Path(tmp) / "out.png"
        Image.fromarray(atlas, "RGBA").save(src)
        subprocess.run([binary, "-tl", str(src), str(dst), f"{block[0]}x{block[1]}", quality, "-silent"],
                       check=True, capture_output=True, timeout=600)
        return np.array(Image.open(dst).convert("RGBA"), dtype=np.uint8)


def encode(atlas_png: Path, out_astc: Path, block: tuple[int, int], quality: str = "-medium",
           binary: str | None = None) -> bool:
    binary = binary or find_astcenc()
    if binary is None:
        return False
    subprocess.run([binary, "-cl", str(atlas_png), str(out_astc), f"{block[0]}x{block[1]}", quality, "-silent"],
                   check=True, capture_output=True, timeout=600)
    return True
