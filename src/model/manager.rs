use glam::Mat4;

use crate::gpu::{Gpu, Result};
use crate::light::Lights;
use crate::Frame;
use super::ModelAsset;

#[derive(Default)]
pub struct ModelManager {
    assets: Vec<Option<ModelAsset>>,
}

impl ModelManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load(&mut self, name: &str, gpu: &Gpu) -> Result<usize> {
        let asset = ModelAsset::load(name, gpu)?;
        self.assets.push(Some(asset));
        Ok(self.assets.len() - 1)
    }

    pub fn add(&mut self, asset: ModelAsset) -> usize {
        self.assets.push(Some(asset));
        self.assets.len() - 1
    }

    pub fn get(&self, handle: usize) -> Option<&ModelAsset> {
        self.assets.get(handle)?.as_ref()
    }

    pub fn draw(&self, handle: usize, gpu: &Gpu, frame: Frame, instances: &[Mat4], view_proj: Mat4, lights: Lights) {
        if let Some(asset) = self.get(handle) {
            asset.draw(gpu, frame, instances, view_proj, lights);
        }
    }

    pub fn draw_shadow(&self, handle: usize, gpu: &Gpu, frame: Frame, instances: &[Mat4], light_view_proj: Mat4) {
        if let Some(asset) = self.get(handle) {
            asset.draw_shadow(gpu, frame, instances, light_view_proj);
        }
    }

    pub fn free(&mut self, handle: usize, gpu: &Gpu) {
        if let Some(asset) = self.assets.get_mut(handle).and_then(Option::take) {
            asset.destroy(gpu);
        }
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        for asset in self.assets.drain(..).flatten() {
            asset.destroy(gpu);
        }
    }
}
