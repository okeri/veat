pub mod animation;
pub mod asset;
pub mod gpu;
pub mod manager;
pub mod reader;
pub mod types;

pub use animation::Animation;
pub use asset::ModelAsset;
pub use gpu::GpuModel;
pub use manager::ModelManager;
pub use reader::{load, load_slice};
pub use types::*;

pub fn static_transforms(model: &Model) -> Vec<glam::Mat4> {
    Animation::new(model).global_transforms
}

pub fn placed_lights(model: &Model) -> Vec<(&Light, glam::Mat4)> {
    model
        .nodes
        .iter()
        .zip(static_transforms(model))
        .filter_map(|(node, m)| Some((model.lights.get(node.light?)?, m)))
        .collect()
}

impl Light {
    pub fn spot(&self, transform: glam::Mat4) -> crate::SpotLight {
        const FAR: f32 = 500.0;
        let at = transform.transform_point3(glam::Vec3::ZERO);
        let dir = transform.transform_vector3(glam::Vec3::NEG_Z).normalize_or(glam::Vec3::NEG_Z);
        let light = crate::SpotLight {
            position:  at.to_array(),
            direction: dir.to_array(),
            color:     self.color,
            intensity: self.intensity,
            radius:    self.range.unwrap_or(FAR),
            ..Default::default()
        };
        match self.kind {
            LightKind::Directional => crate::SpotLight {
                position:  (-dir * FAR).to_array(),
                intensity: self.intensity * 4.0,
                radius:    2.0 * FAR,
                inner_cos: 5_f32.to_radians().cos(),
                outer_cos: 10_f32.to_radians().cos(),
                ..light
            },
            LightKind::Point => crate::SpotLight { inner_cos: -0.98, outer_cos: -1.0, ..light },
            LightKind::Spot { inner_cone, outer_cone } => {
                crate::SpotLight { inner_cos: inner_cone.cos(), outer_cos: outer_cone.cos(), ..light }
            }
        }
    }
}
