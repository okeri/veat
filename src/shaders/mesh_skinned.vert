#version 450
#include "common.glsl"
#include "mesh_pc.glsl"

layout(location = 0) in vec3  inPos;
layout(location = 1) in vec3  inNormal;
layout(location = 2) in vec2  inUV;
layout(location = 3) in uvec4 inJoints;
layout(location = 4) in vec4  inWeights;

layout(location = 0) out vec3 fragPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragUV;
layout(location = 3) flat out uint fragLights;

void main() {
    mat4 skin_mat =
        inWeights.x * pc.joints.m[inJoints.x] +
        inWeights.y * pc.joints.m[inJoints.y] +
        inWeights.z * pc.joints.m[inJoints.z] +
        inWeights.w * pc.joints.m[inJoints.w];

    mat4 world_mat = pc.instances.m[gl_InstanceIndex] * skin_mat;
    vec4 world_pos = world_mat * vec4(inPos, 1.0);
    gl_Position = pc.view_proj * world_pos;
    fragPos     = world_pos.xyz;
    fragNormal  = normalize(mat3(world_mat) * inNormal);
    fragLights = pc.masks.m[gl_InstanceIndex];
    fragUV      = inUV;
}
