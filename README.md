<h1 align="center">pixel-forge</h1>

<p align="center"><b>Fits AI-made pixel-art animations to a mobile game's memory budget</b></p>

<p align="center">

**English** · [한국어](README.ko.md)

</p>

This repository is a fork of [aldegad/sprite-gen](https://github.com/aldegad/sprite-gen).
For what sprite-gen itself does, how to install it and how to use it, see **the original repository's README**. This README covers only what this fork changes.

---

## Why it was changed

sprite-gen turns one image into transparent sprite animations. Dropped into a game as they are, those animations leave three problems.

1. **They take too much memory.** With one RGBA8 texture per frame, a single 41-frame attack takes about 12.5 MB on the GPU. A mobile game with many characters and moves cannot afford that.
2. **Most of it is empty space.** Transparent pixels around the character, parts that stay the same between frames, and canvases upscaled past the real pixel resolution all use memory.
3. **Nobody can tell what shrinking broke.** Fewer colours or compression can change colours, outlines, pivots and frame-to-frame flicker, and comparing stills by eye rarely shows it.

So this fork adds **a separate package, `pixel_forge`, for the game-resource side**. It takes sprite-gen's output (or frames from any other tool), computes the memory each way of shrinking it would take, counts how many pixels each one changes against the source, and recommends a candidate that meets the target.

`sprite_gen/` is not modified. `pixel_forge` only reuses sprite-gen's measured parts (pixel-grid detection, grid downscaling, the `palette.lock.json` format), so updates from the original sprite-gen can still be merged.

## What changed

| Where | What |
|---|---|
| `pixel_forge/` (new package) | Native pixel-grid analysis, shared palettes (median-cut · k-means; OKLab · PerfectPixel weighted 2ΔR²+4ΔG²+3ΔB² and others) with important-colour protection, frame trimming · de-duplication · atlas packing, indexed · empty-tile-dropping · ASTC textures, an encoder and reference decoder for the 8×8 visible-pixel tile format, GPU memory figures, quality metrics and regression checks, a comparison page, Godot · Bevy · Unity export |
| `pixel-forge` command | `demo`, `analyze`, `optimize`, `export`, `palette-lock`, `verify`, `figure` |
| `tests/pixel_forge/` | 78 new tests (the tile format's byte layout, rejection of damaged data, round-trip equality and more) |
| `pyproject.toml` | the `pixel-forge` console script, the `pixel_forge` package and its data, an optional `yaml` extra |
| `docs/pixel-forge.md` | Full reference (Korean): features, settings, verdicts, tile format, export formats |
| `docs/assets/pixel-forge/` | The before/after figures and numbers below |

## Effect

Measured on the paladin attack GIF that ships with the original repository (`docs/assets/attack-paladin.gif`, 41 frames, 318×240). Each row is drawn back from its stored bytes by the reference decoder; the right column is the per-channel difference from the source ×4.

<p align="center">
  <img src="docs/assets/pixel-forge/paladin-before-after.png" width="960" alt="Paladin frames 0, 14 and 28: source, RGB tiles, 16-colour indexed tiles and 255-colour indexed tiles, with a x4 difference column">
</p>
<p align="center">
  <img src="docs/assets/pixel-forge/paladin-bytes.png" width="720" alt="Bytes per version: source 12,516,480; RGB tiles 2,864,568; 16-colour tiles 1,084,548; 255-colour tiles 1,088,372">
</p>

| Version | Bytes | Saving | RGB MAE | Visible pixels changed | Screen unchanged |
|---|---:|---:|---:|---:|:---:|
| Source, one RGBA8 texture per frame | 12,516,480 | 0% | 0 | 0 | ✅ |
| Trimmed + RGB tiles (8×8, visible pixels only) | 2,864,568 | 77.11% | 0 | 0 | ✅ |
| 16-colour palette + indexed tiles | 1,084,548 | 91.34% | 10.31 | 874,150 | — |
| 255-colour palette + indexed tiles | 1,088,372 | 91.30% | 3.12 | 850,652 | — |

- **77% smaller without changing a single colour.** RGB tiles keep every visible colour and alpha exactly (only the hidden RGB under transparent pixels is not stored).
- **Going past 90% changes colours.** The GIF uses 8,797 colours across its frames, so the palette candidates reach 91% at the cost of colour changes. The numbers and the figure let you choose.
- On the synthetic swordsman benchmark (`benchmarks/synthetic_swordsman.py`, 15 frames, 1800 KiB), restoring the native pixel resolution reached 99.6% (7.1 KiB) with no colour change, and an input with colour noise reached 93.6% (114.7 KiB) graded "excellent". These are synthetic numbers; measure your own characters.
- Bytes are computed on the CPU from the encoded data. **Memory on a real device's GPU has not been measured yet.**

Every candidate's numbers are in [paladin-results.csv](docs/assets/pixel-forge/paladin-results.csv).

## Usage

```bash
pip install -e ".[yaml]"
pixel-forge figure docs/assets/attack-paladin.gif --frames 0,14,28 \
  --out before-after.png --chart bytes.png --csv results.csv   # rebuild the figure and table above
pixel-forge analyze ./my-character                              # current cost and what is wasted
pixel-forge optimize ./my-character --out ./pf --export         # measure candidates, recommend, compare.html
pixel-forge verify approved/report.json ./pf/report.json        # quality regression check (exit 1 on failure)
```

Input folder layout, settings, verdicts, the tile format and per-engine export formats are in [docs/pixel-forge.md](docs/pixel-forge.md).

## Verification

- `tests/pixel_forge`: 77 passed, 1 skipped (no `astcenc` in this environment)
- sprite-gen's existing behaviour unchanged: `tests/frames`, `tests/compose`, `tests/packaging`, 740 passed

## License and attribution

The original sprite-gen (Copyright 2026 Alex Kim) is under the Apache License 2.0, and this fork follows the same license. The original [LICENSE](LICENSE) and [NOTICE](NOTICE) are kept as they are. `sprite_gen/`, `SKILL.md`, the non-PixelForge docs under `docs/`, `CHANGELOG.md` and the other-language READMEs are unchanged from the original.
