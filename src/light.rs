use glam::{Mat4, Vec3};

use crate::gpu::Gpu;

pub const MAX_LIGHTS: usize = 16;
pub(crate) const UBO_SIZE: u64 = std::mem::size_of::<Block>() as u64;
const _: () = assert!(UBO_SIZE == 96 + 64 * MAX_LIGHTS as u64);

#[repr(C)]
#[derive(Clone, Copy)]
struct Block {
    ambient:          [f32; 3],
    count:            u32,
    shadow_view_proj: Mat4,
    caster:           u32,
    shadow_map:       u32,
    _pad:             [u32; 2],
    lights:           [SpotLight; MAX_LIGHTS],
}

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
pub struct Lights(pub(crate) u64, pub(crate) LightCull);

#[derive(Clone, Copy, Default)]
pub(crate) struct LightCull {
    pub(crate) offset:  u32,
    pub(crate) count:   u32,
    pub(crate) reach:   [[f32; 4]; MAX_LIGHTS],
}

impl LightCull {
    pub(crate) fn mask(&self, center: Vec3, radius: f32) -> u32 {
        let mut mask = 0;
        for (i, r) in self.reach[..self.count as usize].iter().enumerate() {
            let reach = r[3] + radius;
            if (Vec3::new(r[0], r[1], r[2]) - center).length_squared() < reach * reach {
                mask |= 1 << i;
            }
        }
        mask
    }
}

impl Lights {
    pub fn upload(gpu: &Gpu, ambient: Vec3, lights: &[SpotLight]) -> Self {
        Self::build(gpu, ambient, lights, Mat4::IDENTITY, u32::MAX)
    }

    pub fn upload_shadowed(gpu: &Gpu, ambient: Vec3, lights: &[SpotLight], shadow_view_proj: Mat4, caster: usize) -> Self {
        Self::build(gpu, ambient, lights, shadow_view_proj, caster as u32)
    }

    fn build(gpu: &Gpu, ambient: Vec3, lights: &[SpotLight], shadow_view_proj: Mat4, caster: u32) -> Self {
        let lights = &lights[..lights.len().min(MAX_LIGHTS)];
        let mut block = Block {
            ambient: ambient.to_array(),
            count: lights.len() as u32,
            shadow_view_proj,
            caster,
            shadow_map: gpu.shadow_map,
            _pad: [0; 2],
            lights: [SpotLight::default(); MAX_LIGHTS],
        };
        block.lights[..lights.len()].copy_from_slice(lights);
        let mut cull = LightCull { count: lights.len() as u32, ..Default::default() };
        for (r, l) in cull.reach.iter_mut().zip(lights) {
            *r = [l.position[0], l.position[1], l.position[2], l.radius];
        }
        match gpu.arena.push(&[block]) {
            Some(o) => {
                cull.offset = o as u32;
                Self(gpu.arena.address(o), cull)
            }
            None => Self(0, cull),
        }
    }
}
