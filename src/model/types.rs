use glam::{Mat4, Quat, Vec3};

use crate::image::Image;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Vertex {
    pub pos:    [f32; 3],
    pub normal: [f32; 3],
    pub uv:     [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SkinVertex {
    pub joints:  [u16; 4],
    pub weights: [f32; 4],
}

impl Default for SkinVertex {
    fn default() -> Self {
        Self { joints: [0; 4], weights: [1.0, 0.0, 0.0, 0.0] }
    }
}

pub struct Primitive {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub material:    usize,
}

pub struct Mesh {
    pub primitives: Vec<Primitive>,
}

pub struct Node {
    pub name:        String,
    pub children:    Vec<usize>,
    pub mesh:        Option<usize>,
    pub skin:        Option<usize>,
    pub light:       Option<usize>,
    pub translation: Vec3,
    pub rotation:    Quat,
    pub scale:       Vec3,
}

pub struct Skin {
    pub joints:        Vec<usize>,
    pub inverse_binds: Vec<Mat4>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Interpolation {
    Linear,
    Step,
    CubicSpline,
}

pub enum AnimValues {
    Vec3s(Vec<Vec3>),
    Quats(Vec<Quat>),
}

pub struct AnimSampler {
    pub times:  Vec<f32>,
    pub values: AnimValues,
    pub interp: Interpolation,
}

pub enum ChannelTarget {
    Translation,
    Rotation,
    Scale,
}

pub struct AnimChannel {
    pub node:    usize,
    pub target:  ChannelTarget,
    pub sampler: usize,
}

pub struct Animation {
    pub name:     String,
    pub samplers: Vec<AnimSampler>,
    pub channels: Vec<AnimChannel>,
    pub duration: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MaterialParams {
    pub base_color_factor: [f32; 4],
}

impl Default for MaterialParams {
    fn default() -> Self {
        Self { base_color_factor: [1.0; 4] }
    }
}

pub struct Material {
    pub params:             MaterialParams,
    pub emissive:           [f32; 3],
    pub base_color_texture: Option<usize>,
}

impl Model {
    pub fn release_source_data(&mut self) {
        self.vertices = Vec::new();
        self.skin = Vec::new();
        self.indices = Vec::new();
        self.textures = Vec::new();
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightKind {
    Directional,
    Point,
    Spot { inner_cone: f32, outer_cone: f32 },
}

#[derive(Clone, Debug)]
pub struct Light {
    pub name:      String,
    pub kind:      LightKind,
    pub color:     [f32; 3],
    pub intensity: f32,
    pub range:     Option<f32>,
    pub extras:    Option<String>,
}

pub struct Model {
    pub vertices:   Vec<Vertex>,
    pub skin:       Vec<SkinVertex>,
    pub indices:    Vec<u32>,
    pub meshes:     Vec<Mesh>,
    pub nodes:      Vec<Node>,
    pub roots:      Vec<usize>,
    pub draw_nodes: Vec<usize>,
    pub skins:      Vec<Skin>,
    pub animations: Vec<Animation>,
    pub materials:  Vec<Material>,
    pub textures:   Vec<Image>,
    pub lights:     Vec<Light>,
}
