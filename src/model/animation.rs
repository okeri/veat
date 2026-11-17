use glam::{Mat4, Quat, Vec3};
use std::ops::{Add, Mul};

use super::types::{AnimSampler, AnimValues, ChannelTarget, Interpolation, Model};

pub struct Animation {
    node_local:            Vec<(Vec3, Quat, Vec3)>,
    pub global_transforms: Vec<Mat4>,
    active:                Option<(usize, f32)>,
}

impl Animation {
    pub fn new(model: &Model) -> Self {
        let node_local = model.nodes.iter().map(|n| (n.translation, n.rotation, n.scale)).collect();
        let mut animator = Self {
            node_local,
            global_transforms: vec![Mat4::IDENTITY; model.nodes.len()],
            active: None,
        };
        animator.compute_globals(model);
        animator
    }

    pub fn play(&mut self, anim_idx: usize) {
        self.active = Some((anim_idx, 0.0));
    }

    pub fn update(&mut self, dt: f32, model: &Model) {
        let Some((anim_idx, ref mut t)) = self.active else { return };
        let Some(anim) = model.animations.get(anim_idx) else {
            self.active = None;
            return;
        };
        *t += dt;
        if anim.duration > 0.0 {
            *t %= anim.duration;
        }
        let time = *t;
        for ch in &anim.channels {
            let (Some(s), Some(local)) = (anim.samplers.get(ch.sampler), self.node_local.get_mut(ch.node)) else {
                continue;
            };
            match (&ch.target, &s.values) {
                (ChannelTarget::Translation, AnimValues::Vec3s(v)) => local.0 = s.sample(v, time, Vec3::lerp),
                (ChannelTarget::Scale, AnimValues::Vec3s(v)) => local.2 = s.sample(v, time, Vec3::lerp),
                (ChannelTarget::Rotation, AnimValues::Quats(v)) => {
                    local.1 = s.sample(v, time, Quat::slerp).normalize();
                }
                _ => {}
            }
        }
        self.compute_globals(model);
    }

    fn compute_globals(&mut self, model: &Model) {
        for &root in &model.roots {
            self.compute_node(root, Mat4::IDENTITY, model);
        }
    }

    fn compute_node(&mut self, idx: usize, parent: Mat4, model: &Model) {
        let (t, r, s) = self.node_local[idx];
        let global = parent * Mat4::from_scale_rotation_translation(s, r, t);
        self.global_transforms[idx] = global;
        for &child in &model.nodes[idx].children {
            self.compute_node(child, global, model);
        }
    }
}

impl AnimSampler {
    fn interval(&self, t: f32) -> usize {
        let times = &self.times;
        match times.binary_search_by(|x| x.total_cmp(&t)) {
            Ok(i) | Err(i) => i.saturating_sub(1).min(times.len().saturating_sub(2)),
        }
    }

    fn sample<T>(&self, vals: &[T], t: f32, lerp: fn(T, T, f32) -> T) -> T
    where
        T: Copy + Default + Add<Output = T> + Mul<f32, Output = T>,
    {
        let (times, interp) = (&self.times, self.interp);
        let cubic = interp == Interpolation::CubicSpline;
        let value = |k: usize| vals.get(if cubic { 3 * k + 1 } else { k }).copied().unwrap_or_default();
        if vals.is_empty() {
            return T::default();
        }
        if times.len() < 2 {
            return value(0);
        }
        let i = self.interval(t);
        let (t0, t1) = (times[i], times[i + 1]);
        let dt = t1 - t0;
        let a = if dt.abs() < 1e-7 { 0.0 } else { ((t - t0) / dt).clamp(0.0, 1.0) };
        match interp {
            Interpolation::Step => value(i),
            Interpolation::Linear => lerp(value(i), value(i + 1), a),
            Interpolation::CubicSpline => {
                let out_tangent = vals.get(3 * i + 2).copied().unwrap_or_default();
                let in_tangent = vals.get(3 * (i + 1)).copied().unwrap_or_default();
                let (a2, a3) = (a * a, a * a * a);
                value(i) * (2.0 * a3 - 3.0 * a2 + 1.0)
                    + out_tangent * (dt * (a3 - 2.0 * a2 + a))
                    + value(i + 1) * (-2.0 * a3 + 3.0 * a2)
                    + in_tangent * (dt * (a3 - a2))
            }
        }
    }
}
