#version 450
#include "common.glsl"
#include "mesh_pc.glsl"

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;

layout(location = 0) out vec4 outColor;

vec3 eval_spot(SpotLight l, vec3 pos, vec3 N) {
    vec3  L    = l.position - pos;
    float dist = length(L);
    if (dist >= l.radius) return vec3(0.0);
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
    mat4 m     = pc.lights.shadow_view_proj;
    vec2 texel = 1.0 / vec2(textureSize(textures[pc.lights.shadow_map], 0));
    float texel_world = 2.0 * texel.x / length(vec3(m[0][0], m[1][0], m[2][0]));
    vec4 p  = m * vec4(pos + N * (2.0 * texel_world), 1.0);
    vec3 s  = p.xyz / p.w;
    vec2 uv = s.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || s.z >= 1.0) return 1.0;
    float depth = s.z - 0.0015;
    float lit = 0.0;
    for (int y = -1; y <= 1; y += 2) {
        for (int x = -1; x <= 1; x += 2) {
            vec4 d = textureGather(textures[pc.lights.shadow_map], uv + vec2(x, y) * texel);
            lit += dot(step(vec4(depth), d), vec4(0.25));
        }
    }
    return lit * 0.25;
}

void main() {
    vec4 base = texture(textures[pc.material.tex], fragUV) * pc.material.base_color;
    vec3 N    = normalize(fragNormal);

    vec3 lighting = pc.lights.ambient;
    for (uint i = 0u; i < pc.lights.count; i++) {
        vec3 light = eval_spot(pc.lights.l[i], fragPos, N);
        if (i == pc.lights.shadow_light && dot(light, light) > 0.0) {
            light *= lit_fraction(fragPos, N);
        }
        lighting += light;
    }
    outColor = vec4(base.rgb * lighting * base.a + pc.material.emissive, base.a);
}
