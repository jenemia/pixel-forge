# PixelForge benchmarks

`synthetic_swordsman.py` runs the optimizer on the deterministic synthetic swordsman
(`pixel_forge/synthetic.py`), clean and with colour noise, and prints the recommended, best-quality
and smallest candidates with their measured quality, memory and run time.

```bash
.venv/bin/python benchmarks/synthetic_swordsman.py --noise 0 6 --json bench.json
PIXELFORGE_ASTCENC=/path/to/astcenc-avx2 .venv/bin/python benchmarks/synthetic_swordsman.py
```

Numbers from a synthetic set are not a promise for real characters; run `pixel-forge optimize` on your
own frames. Results from 2026-12-16 are in [docs/pixel-forge.md](../docs/pixel-forge.md) §5.
