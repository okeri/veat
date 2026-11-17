use ash::{Device, vk};
use glam::Mat4;

use crate::gpu::{Bundle, Gpu, Result, Uploader, WHITE_TEXTURE, bytes};
use crate::light::Lights;
use crate::{Frame, pipeline};
use super::types::{Model, SkinVertex, Vertex};

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuMaterial {
    base_color: [f32; 4],
    emissive:   [f32; 3],
    tex:        u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MeshPC {
    view_proj: Mat4,
    instances: u64,
    joints:    u64,
    material:  u64,
    lights:    u64,
}

pub struct GpuModel {
    res:       Bundle,
    vertex:    vk::Buffer,
    skin:      Option<vk::Buffer>,
    index:     vk::Buffer,
    materials: u64,
    textures:  Vec<u32>,
}

impl GpuModel {
    pub(crate) fn pipelines(
        device: &Device,
        cache: vk::PipelineCache,
        target: &pipeline::Target,
        shadow_target: &pipeline::Target,
        layout: vk::PipelineLayout,
    ) -> Result<[vk::Pipeline; 6]> {
        let bindings = [
            pipeline::binding(0, std::mem::size_of::<Vertex>() as u32, vk::VertexInputRate::VERTEX),
            pipeline::binding(1, std::mem::size_of::<SkinVertex>() as u32, vk::VertexInputRate::VERTEX),
        ];
        let attrs = [
            pipeline::attr(0, 0, vk::Format::R32G32B32_SFLOAT, 0),
            pipeline::attr(1, 0, vk::Format::R32G32B32_SFLOAT, 12),
            pipeline::attr(2, 0, vk::Format::R32G32_SFLOAT, 24),
            pipeline::attr(3, 1, vk::Format::R16G16B16A16_UINT, 0),
            pipeline::attr(4, 1, vk::Format::R32G32B32A32_SFLOAT, 8),
        ];
        let mut desc = pipeline::Desc {
            vert: spv!("mesh.vert"),
            frag: spv!("mesh.frag"),
            bindings: &bindings[..1],
            attrs: &attrs[..3],
            cull: true,
            depth_test: true,
            depth_write: true,
            blend: false,
            depth_bias: false,
        };
        let static_pipeline = pipeline::graphics(device, cache, target, layout, &desc)?;
        desc.blend = true;
        desc.depth_write = false;
        let static_blend = pipeline::graphics(device, cache, target, layout, &desc)?;
        desc.vert = spv!("mesh_skinned.vert");
        desc.bindings = &bindings;
        desc.attrs = &attrs;
        let skinned_blend = pipeline::graphics(device, cache, target, layout, &desc)?;
        desc.blend = false;
        desc.depth_write = true;
        let skinned_pipeline = pipeline::graphics(device, cache, target, layout, &desc)?;
        desc.frag = spv!("depth.frag");
        desc.cull = false;
        desc.depth_bias = true;
        let skinned_shadow = pipeline::graphics(device, cache, shadow_target, layout, &desc)?;
        desc.vert = spv!("mesh.vert");
        desc.bindings = &bindings[..1];
        desc.attrs = &attrs[..3];
        let static_shadow = pipeline::graphics(device, cache, shadow_target, layout, &desc)?;
        Ok([static_pipeline, skinned_pipeline, static_blend, skinned_blend, static_shadow, skinned_shadow])
    }

    pub fn upload(gpu: &Gpu, model: &Model) -> Result<Self> {
        let mut res = Bundle::default();
        let mut textures = Vec::new();
        match Self::fill(gpu, model, &mut res, &mut textures) {
            Ok((vertex, skin, index, materials)) => Ok(Self { res, vertex, skin, index, materials, textures }),
            Err(e) => {
                for id in textures {
                    gpu.free_texture(id);
                }
                res.destroy(gpu);
                Err(e)
            }
        }
    }

    fn fill(gpu: &Gpu, model: &Model, res: &mut Bundle, textures: &mut Vec<u32>) -> Result<(vk::Buffer, Option<vk::Buffer>, vk::Buffer, u64)> {
        use vk::BufferUsageFlags as B;
        let vertex = res.buffer(gpu, bytes(&model.vertices).len() as u64, B::VERTEX_BUFFER | B::TRANSFER_DST)?;
        let skin = match model.skin.is_empty() {
            true => None,
            false => Some(res.buffer(gpu, bytes(&model.skin).len() as u64, B::VERTEX_BUFFER | B::TRANSFER_DST)?),
        };
        let index = res.buffer(gpu, bytes(&model.indices).len() as u64, B::INDEX_BUFFER | B::TRANSFER_DST)?;
        let mat_count = model.materials.len() + 1;
        let mat_buf = res.buffer(
            gpu, (mat_count * std::mem::size_of::<GpuMaterial>()) as u64,
            B::STORAGE_BUFFER | B::SHADER_DEVICE_ADDRESS | B::TRANSFER_DST,
        )?;
        let mut used: Vec<usize> = model
            .materials
            .iter()
            .filter_map(|m| m.base_color_texture)
            .filter(|&t| t < model.textures.len())
            .collect();
        used.sort_unstable();
        used.dedup();
        for tex in used.iter().map(|&t| &model.textures[t]) {
            res.image(
                gpu, tex.width, tex.height, vk::Format::R8G8B8A8_SRGB,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST, true,
            )?;
        }
        res.bind(gpu, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;

        for &tex in &res.images {
            textures.push(gpu.register_texture(tex, gpu.sampler_repeat, None)?);
        }
        let materials: Vec<GpuMaterial> = (0..mat_count)
            .map(|i| {
                let m = model.materials.get(i);
                GpuMaterial {
                    base_color: m.map_or([1.0; 4], |m| m.params.base_color_factor),
                    emissive: m.map_or([0.0; 3], |m| m.emissive),
                    tex: m
                        .and_then(|m| m.base_color_texture)
                        .and_then(|t| used.binary_search(&t).ok())
                        .map_or(WHITE_TEXTURE, |k| textures[k]),
                }
            })
            .collect();

        let mut up = Uploader::default();
        up.buffer(&model.vertices, vertex);
        if let Some(skin) = skin {
            up.buffer(&model.skin, skin);
        }
        up.buffer(&model.indices, index);
        up.buffer(&materials, mat_buf);
        for (&t, gpu_tex) in used.iter().zip(&res.images) {
            up.image(&model.textures[t].pixels, *gpu_tex)?;
        }
        up.flush(gpu)?;

        Ok((vertex, skin, index, gpu.address(mat_buf)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, gpu: &Gpu, frame: Frame, model: &Model, nodes: &[Mat4], instances: &[Mat4], view_proj: Mat4, lights: Lights) {
        if lights.0 != 0 {
            self.record(gpu, frame, model, nodes, instances, view_proj, Some(lights));
        }
    }

    pub fn draw_shadow(&self, gpu: &Gpu, frame: Frame, model: &Model, nodes: &[Mat4], instances: &[Mat4], light_view_proj: Mat4) {
        self.record(gpu, frame, model, nodes, instances, light_view_proj, None);
    }

    #[allow(clippy::too_many_arguments)]
    fn record(&self, gpu: &Gpu, frame: Frame, model: &Model, nodes: &[Mat4], instances: &[Mat4], view_proj: Mat4, lights: Option<Lights>) {
        if instances.is_empty() || model.draw_nodes.is_empty() {
            return;
        }
        let dev = &gpu.device;
        let cmd = frame.cmd;
        unsafe {
            dev.cmd_bind_vertex_buffers(cmd, 0, &[self.vertex], &[0]);
            if let Some(skin) = self.skin {
                dev.cmd_bind_vertex_buffers(cmd, 1, &[skin], &[0]);
            }
            dev.cmd_bind_index_buffer(cmd, self.index, 0, vk::IndexType::UINT32);
        }
        let mut pc = MeshPC { view_proj, instances: 0, joints: 0, material: 0, lights: lights.map_or(0, |l| l.0) };
        let shadow = lights.is_none();
        let mut skin_addrs: Vec<Option<u64>> = vec![None; model.skins.len()];
        let mut prepared: Vec<(usize, bool, u64, u64)> = Vec::with_capacity(model.draw_nodes.len());

        for &n in &model.draw_nodes {
            let node = &model.nodes[n];
            let skinned = node.skin.is_some() && self.skin.is_some();
            let local = if skinned { Mat4::IDENTITY } else { nodes[n] };
            let Some((off, p)) = gpu.arena.alloc::<Mat4>(instances.len()) else { return };
            for (k, inst) in instances.iter().enumerate() {
                unsafe { p.add(k).write(*inst * local) };
            }
            let mut joints = 0;
            if let Some(si) = node.skin {
                if skin_addrs[si].is_none() {
                    let skin = &model.skins[si];
                    let Some((off, p)) = gpu.arena.alloc::<Mat4>(skin.joints.len().max(1)) else { return };
                    for (j, &joint) in skin.joints.iter().enumerate() {
                        let inv = skin.inverse_binds.get(j).copied().unwrap_or(Mat4::IDENTITY);
                        unsafe { p.add(j).write(nodes[joint] * inv) };
                    }
                    skin_addrs[si] = Some(gpu.arena.address(off));
                }
                joints = skin_addrs[si].unwrap();
            }
            prepared.push((n, skinned, gpu.arena.address(off), joints));
        }

        let translucent = |mat: usize| model.materials.get(mat).is_some_and(|m| m.params.base_color_factor[3] < 1.0);
        let mut bound: Option<vk::Pipeline> = None;
        for blend in [false, true] {
            if shadow && blend {
                continue;
            }
            for &(n, skinned, inst, joints) in &prepared {
                let Some(mesh_idx) = model.nodes[n].mesh else { continue };
                pc.instances = inst;
                pc.joints = joints;
                for prim in &model.meshes[mesh_idx].primitives {
                    let mat = prim.material.min(model.materials.len());
                    if translucent(mat) != blend {
                        continue;
                    }
                    let pipe = match (shadow, skinned, blend) {
                        (true, false, _) => gpu.shadow_static,
                        (true, true, _) => gpu.shadow_skinned,
                        (false, false, false) => gpu.mesh_static,
                        (false, true, false) => gpu.mesh_skinned,
                        (false, false, true) => gpu.mesh_static_blend,
                        (false, true, true) => gpu.mesh_skinned_blend,
                    };
                    if bound != Some(pipe) {
                        unsafe { dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe) };
                        bound = Some(pipe);
                    }
                    pc.material = self.materials + (mat * std::mem::size_of::<GpuMaterial>()) as u64;
                    gpu.push(cmd, &pc);
                    unsafe {
                        dev.cmd_draw_indexed(cmd, prim.index_count, instances.len() as u32, prim.first_index, prim.base_vertex, 0);
                    }
                }
            }
        }
    }

    pub fn destroy(self, gpu: &Gpu) {
        for &id in &self.textures {
            gpu.free_texture(id);
        }
        gpu.retire(self.res);
    }
}
