use ash::vk;
use glam::Mat4;

use crate::gpu::{Gpu, Result};
use crate::light::Lights;
use crate::{Frame, pipeline};

#[derive(Clone, Copy)]
pub struct EffectDesc {
    pub vert:        pipeline::Shader,
    pub frag:        pipeline::Shader,
    pub cull:        bool,
    pub depth_test:  bool,
    pub depth_write: bool,
    pub blend:       bool,
}

pub struct Effect(vk::Pipeline);

#[repr(C)]
#[derive(Clone, Copy)]
struct EffectPC {
    view_proj: Mat4,
    items:     u64,
    lights:    u64,
}

impl Gpu {
    pub fn add_effect(&self, d: &EffectDesc) -> Result<Effect> {
        let desc = pipeline::Desc {
            vert: d.vert,
            frag: d.frag,
            bindings: &[],
            attrs: &[],
            cull: d.cull,
            depth_test: d.depth_test,
            depth_write: d.depth_write,
            blend: d.blend,
            depth_bias: false,
        };
        pipeline::graphics(&self.device, self.pipeline_cache, &self.target, self.pipeline_layout, &desc).map(Effect)
    }

    pub fn free_effect(&self, effect: Effect) {
        self.retire_pipeline(effect.0);
    }

    pub fn draw_effect<T: Copy>(&self, frame: Frame, effect: &Effect, vertices: u32, items: &[T], view_proj: Mat4, lights: Lights) {
        if items.is_empty() {
            return;
        }
        let Some(offset) = self.arena.push(items) else { return };
        let pc = EffectPC { view_proj, items: self.arena.address(offset), lights: lights.0 };
        unsafe { self.device.cmd_bind_pipeline(frame.cmd, vk::PipelineBindPoint::GRAPHICS, effect.0) };
        self.push(frame.cmd, &pc);
        unsafe { self.device.cmd_draw(frame.cmd, vertices, items.len() as u32, 0, 0) };
    }
}
