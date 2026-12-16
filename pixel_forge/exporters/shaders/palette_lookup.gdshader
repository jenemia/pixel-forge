// SPDX-License-Identifier: Apache-2.0
// PixelForge reference palette lookup for Godot 4 (CanvasItem).
// Import index.png with Filter off, Mipmaps off, and as a lossless, non-sRGB texture;
// palette.png is the 256x1 LUT. Index 0 is transparent; index i is palette[i].
// Use on the AnimatedSprite2D whose SpriteFrames point at index.png instead of atlas.png.
shader_type canvas_item;

uniform sampler2D palette_lut : filter_nearest, source_color;

void fragment() {
    float raw = texture(TEXTURE, UV).r;
    int index = int(round(raw * 255.0));
    if (index == 0) {
        discard;
    }
    COLOR = texelFetch(palette_lut, ivec2(index, 0), 0);
}
