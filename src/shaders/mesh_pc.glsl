layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Masks {
    uint m[];
};

layout(push_constant) uniform PC {
    mat4     view_proj;
    Mat4s    instances;
    Mat4s    joints;
    Material material;
    Lights   lights;
    Masks    masks;
} pc;
