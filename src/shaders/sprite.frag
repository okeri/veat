#version 450
#include "common.glsl"

layout(location = 0) in vec2      f_uv;
layout(location = 1) in flat uint f_tex;
layout(location = 2) in flat uint f_flags;
layout(location = 3) in vec4      f_color;

layout(location = 0) out vec4 out_color;

void main() {
#ifdef VK11
    vec4 c = texture(textures[f_tex], f_uv) * f_color;
#else
    vec4 c = texture(textures[nonuniformEXT(f_tex)], f_uv) * f_color;
#endif
    if (c.a < 0.004) discard;
    out_color = vec4(c.rgb * c.a, (f_flags & 1u) != 0u ? 0.0 : c.a);
}
