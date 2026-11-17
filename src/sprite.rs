use ash::{Device, vk};
use glam::{Mat4, Vec2, Vec3, Vec4};

use crate::gpu::{Gpu, Result};
use crate::{Frame, pipeline};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Sprite {
    pub position: Vec3,
    pub rotation: f32,
    pub size:     Vec2,
    pub tex:      u32,
    flags:        u32,
    pub uv:       [f32; 4],
    pub color:    [f32; 4],
}

impl Sprite {
    const ADDITIVE: u32 = 1;

    pub fn new(position: Vec3, size: Vec2, tex: u32) -> Self {
        Self { position, rotation: 0.0, size, tex, flags: 0, uv: [0.0, 0.0, 1.0, 1.0], color: [1.0; 4] }
    }

    pub fn frame(self, origin: Vec2, size: Vec2) -> Self {
        Self { uv: [origin.x, origin.y, size.x, size.y], ..self }
    }

    pub fn tint(self, color: [f32; 4]) -> Self {
        Self { color, ..self }
    }

    pub fn rotated(self, rotation: f32) -> Self {
        Self { rotation, ..self }
    }

    pub fn additive(self) -> Self {
        Self { flags: self.flags | Self::ADDITIVE, ..self }
    }

    pub(crate) fn pipeline(device: &Device, cache: vk::PipelineCache, target: &pipeline::Target, layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
        pipeline::graphics(device, cache, target, layout, &pipeline::Desc {
            vert: spv!("sprite.vert"),
            frag: spv!("sprite.frag"),
            bindings: &[],
            attrs: &[],
            cull: false,
            depth_test: true,
            depth_write: false,
            blend: true,
            depth_bias: false,
        })
    }

    pub(crate) fn draw(gpu: &Gpu, pipeline: vk::Pipeline, frame: Frame, view: Mat4, proj: Mat4, sprites: &[Sprite]) {
        if sprites.is_empty() {
            return;
        }
        let Some(offset) = gpu.arena.push(sprites) else { return };
        let pc = PushConstants {
            view_proj:    proj * view,
            camera_right: Vec4::new(view.x_axis.x, view.y_axis.x, view.z_axis.x, 0.0),
            camera_down:  Vec4::new(view.x_axis.y, view.y_axis.y, view.z_axis.y, 0.0),
            sprites:      gpu.arena.address(offset),
        };
        unsafe {
            gpu.device.cmd_bind_pipeline(frame.cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            gpu.push(frame.cmd, &pc);
            #[cfg(feature = "vulkan11")]
            if gpu.vk11.is_some() {
                return crate::vk11::Vk11::draw_runs(&gpu.device, frame.cmd, 6, sprites.len(), |i| sprites[i].tex);
            }
            gpu.device.cmd_draw(frame.cmd, 6, sprites.len() as u32, 0, 0);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    view_proj:    Mat4,
    camera_right: Vec4,
    camera_down:  Vec4,
    sprites:      u64,
}

