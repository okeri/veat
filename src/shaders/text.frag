#version 450
#include "common.glsl"

layout(push_constant) uniform PC {
    vec2 screen;
    uint atlas;
} pc;

layout(location = 0) in vec2 fragUv;
layout(location = 1) in vec4 fragColor;
layout(location = 0) out vec4 outColor;

void main() {
    float a  = fragColor.a * texture(textures[pc.atlas], fragUv).r;
    outColor = vec4(fragColor.rgb * a, a);
}
