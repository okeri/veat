#version 450
#include "common.glsl"
#include "mesh_pc.glsl"

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;
layout(location = 3) flat in uint fragLights;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 1, std140) uniform LightBlock {
    vec3      ambient;
    uint      count;
    mat4      shadow_view_proj;
    uint      shadow_light;
    uint      shadow_map;
    uint      _pad3;
    uint      _pad4;
    SpotLight l[32];
} lights;

layout(set = 0, binding = 2) uniform sampler2DShadow shadow_cmp;

vec3 eval_spot(uint i, vec3 pos, vec3 N) {
    vec3  L  = lights.l[i].position - pos;
    float d2 = dot(L, L);
    float r  = lights.l[i].radius;
    if (d2 >= r * r) return vec3(0.0);
    SpotLight l = lights.l[i];
    float dist = sqrt(d2);
    L /= dist;

    float cos_a = dot(-L, normalize(l.direction));
    float cone  = smoothstep(l.outer_cos, l.inner_cos, cos_a);
    if (cone <= 0.0) return vec3(0.0);

    float atten = 1.0 - (dist / l.radius);
    atten *= atten;

    float diff = max(dot(N, L), 0.0);
    return l.color * (l.intensity * diff * cone * atten);
}

float lit_fraction(vec3 pos, vec3 N) {
    mat4 m     = lights.shadow_view_proj;
    vec2 texel = 1.0 / vec2(textureSize(shadow_cmp, 0));
    float texel_world = 2.0 * texel.x / length(vec3(m[0][0], m[1][0], m[2][0]));
    vec4 p  = m * vec4(pos + N * (2.0 * texel_world), 1.0);
    vec3 s  = p.xyz / p.w;
    vec2 uv = s.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || s.z >= 1.0) return 1.0;
    float depth = s.z - 0.0015;
    float lit = 0.0;
    for (int y = -1; y <= 1; y += 2) {
        for (int x = -1; x <= 1; x += 2) {
            lit += texture(shadow_cmp, vec3(uv + vec2(x, y) * texel, depth));
        }
    }
    return lit * 0.25;
}

void main() {
    vec4 base = texture(textures[pc.material.tex], fragUV) * pc.material.base_color;
    vec3 N    = normalize(fragNormal);

    vec3 lighting = lights.ambient;
    uint left = lights.count >= 32u ? fragLights : fragLights & ((1u << lights.count) - 1u);
    while (left != 0u) {
        uint i = uint(findLSB(left));
        left &= left - 1u;
        vec3 light = eval_spot(i, fragPos, N);
        if (i == lights.shadow_light && dot(light, light) > 0.0) {
            light *= lit_fraction(fragPos, N);
        }
        lighting += light;
    }
    outColor = vec4(base.rgb * lighting * base.a + pc.material.emissive, base.a);
}
