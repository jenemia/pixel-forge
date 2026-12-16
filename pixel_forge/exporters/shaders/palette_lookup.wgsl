// SPDX-License-Identifier: Apache-2.0
// PixelForge reference palette lookup for Bevy (Material2d fragment shader).
// Bind index.png as an R8Unorm texture WITHOUT sRGB and with nearest filtering, and palette.png as
// an Rgba8UnormSrgb 256x1 texture. Index 0 is transparent; index i is palette[i].
// Reference shader: adapt the bind group numbers to your material.
#import bevy_sprite::mesh2d_vertex_output::VertexOutput

@group(2) @binding(0) var index_texture: texture_2d<f32>;
@group(2) @binding(1) var palette_texture: texture_2d<f32>;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(index_texture));
    let texel = vec2<i32>(floor(in.uv * size));
    let index = i32(round(textureLoad(index_texture, texel, 0).r * 255.0));
    if (index == 0) {
        discard;
    }
    return textureLoad(palette_texture, vec2<i32>(index, 0), 0);
}
