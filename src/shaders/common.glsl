#extension GL_EXT_buffer_reference : require
#ifndef VK11
#extension GL_EXT_nonuniform_qualifier : require
#endif

#define MAX_TEXTURES 1024
layout(set = 0, binding = 0) uniform sampler2D textures[MAX_TEXTURES];

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Mat4s {
    mat4 m[];
};

struct SpotLight {
    vec3  position;
    float radius;
    vec3  direction;
    float inner_cos;
    vec3  color;
    float outer_cos;
    float intensity;
    float _pad0;
    float _pad1;
    float _pad2;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Lights {
    vec3      ambient;
    uint      count;
    mat4      shadow_view_proj;
    uint      shadow_light;
    uint      shadow_map;
    uint      _pad3;
    uint      _pad4;
    SpotLight l[];
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Material {
    vec4 base_color;
    vec3 emissive;
    uint tex;
};
