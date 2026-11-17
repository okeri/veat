use glam::Mat4;

use crate::gpu::{Gpu, Result};
use crate::light::Lights;
use crate::Frame;
use super::{GpuModel, Model, reader};

pub struct ModelAsset {
    pub gpu:   GpuModel,
    pub model: Model,
    bind_pose: Vec<Mat4>,
}

impl ModelAsset {
    pub fn load(name: &str, gpu: &Gpu) -> Result<Self> {
        Self::from_model(reader::load(name)?, gpu)
    }

    pub fn from_model(mut model: Model, gpu: &Gpu) -> Result<Self> {
        let bind_pose = super::static_transforms(&model);
        let gpu = GpuModel::upload(gpu, &model)?;
        model.release_source_data();
        Ok(Self { gpu, model, bind_pose })
    }

    pub fn draw(&self, gpu: &Gpu, frame: Frame, instances: &[Mat4], view_proj: Mat4, lights: Lights) {
        self.gpu.draw(gpu, frame, &self.model, &self.bind_pose, instances, view_proj, lights);
    }

    pub fn draw_shadow(&self, gpu: &Gpu, frame: Frame, instances: &[Mat4], light_view_proj: Mat4) {
        self.gpu.draw_shadow(gpu, frame, &self.model, &self.bind_pose, instances, light_view_proj);
    }

    pub fn destroy(self, gpu: &Gpu) {
        self.gpu.destroy(gpu);
    }
}
