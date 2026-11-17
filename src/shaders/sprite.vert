#version 450
#include "common.glsl"

struct Sprite {
    vec3  position;
    float rotation;
    vec2  size;
    uint  tex;
    uint  flags;
    vec4  uv;
    vec4  color;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Sprites {
    Sprite s[];
};

layout(push_constant) uniform PC {
    mat4    view_proj;
    vec4    camera_right;
    vec4    camera_down;
    Sprites sprites;
} pc;

layout(location = 0) out vec2      f_uv;
layout(location = 1) out flat uint f_tex;
layout(location = 2) out flat uint f_flags;
layout(location = 3) out vec4      f_color;

void main() {
    const vec2 UVS[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
        vec2(1.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
    );
    Sprite s    = pc.sprites.s[gl_InstanceIndex];
    vec2 uv     = UVS[gl_VertexIndex % 6];
    vec2 corner = (uv - 0.5) * s.size;
    float c     = cos(s.rotation);
    float sn    = sin(s.rotation);
    vec2 offset = vec2(corner.x * c - corner.y * sn, corner.x * sn + corner.y * c);
    vec3 world  = s.position + pc.camera_right.xyz * offset.x + pc.camera_down.xyz * offset.y;

    gl_Position = pc.view_proj * vec4(world, 1.0);
    f_uv    = s.uv.xy + uv * s.uv.zw;
    f_tex   = s.tex;
    f_flags = s.flags;
    f_color = s.color;
}
