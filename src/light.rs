use glam::{Mat4, Vec3};

use crate::gpu::{Gpu, bytes};

pub const MAX_LIGHTS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SpotLight {
    pub position:  [f32; 3],
    pub radius:    f32,
    pub direction: [f32; 3],
    pub inner_cos: f32,
    pub color:     [f32; 3],
    pub outer_cos: f32,
    pub intensity: f32,
    pub _pad:      [f32; 3],
}

#[derive(Clone, Copy)]
pub struct Lights(pub(crate) u64);

impl Lights {
    pub fn upload(gpu: &Gpu, ambient: Vec3, lights: &[SpotLight]) -> Self {
        Self::build(gpu, ambient, lights, Mat4::IDENTITY, u32::MAX)
    }

    pub fn upload_shadowed(gpu: &Gpu, ambient: Vec3, lights: &[SpotLight], shadow_view_proj: Mat4, caster: usize) -> Self {
        Self::build(gpu, ambient, lights, shadow_view_proj, caster as u32)
    }

    fn build(gpu: &Gpu, ambient: Vec3, lights: &[SpotLight], shadow_view_proj: Mat4, caster: u32) -> Self {
        let lights = &lights[..lights.len().min(MAX_LIGHTS)];
        let mut data = Vec::with_capacity(96 + std::mem::size_of_val(lights));
        data.extend_from_slice(bytes(&[ambient.to_array()]));
        data.extend_from_slice(bytes(&[lights.len() as u32]));
        data.extend_from_slice(bytes(&[shadow_view_proj]));
        data.extend_from_slice(bytes(&[caster, gpu.shadow_map, 0, 0]));
        data.extend_from_slice(bytes(lights));
        Self(gpu.arena.push(&data).map_or(0, |o| gpu.arena.address(o)))
    }
}
