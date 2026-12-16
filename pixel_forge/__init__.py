# SPDX-License-Identifier: Apache-2.0
"""PixelForge — turn AI-generated character animations into GPU-ready pixel-art assets.

PixelForge sits beside `sprite_gen` (generation, matting, Backbone Lattice restoration, curation)
and adds the game-resource side: native pixel grid analysis, swappable palette algorithms with
important-colour protection, per-frame trimming, frame de-duplication, transparent tile removal,
palette index textures, ASTC comparison, GPU memory estimates and a memory-target optimizer that
compares many candidates against the source animation.

The extension never edits `sprite_gen`; it only imports a few of its measured building blocks
(`detect_pixel_grid`, `grid_snap_downscale`, the palette lock format) so upstream updates stay easy
to merge. See docs/pixel-forge.md.
"""

__version__ = "0.1.0"
