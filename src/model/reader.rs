use glam::{Mat4, Quat, Vec3};
use gltf::animation::util::ReadOutputs;
use gltf::animation::Interpolation as GltfInterp;

use crate::gpu::Result;
use crate::image::Image;
use super::types::*;

pub fn load(name: &str) -> Result<Model> {
    load_slice(&crate::asset::read(name)?)
}

pub fn load_slice(data: &[u8]) -> Result<Model> {
    let (doc, buffers, images) = gltf::import_slice(data)?;
    Model::from_gltf(&doc, &buffers, &images)
}

impl Model {
    fn from_gltf(
        doc: &gltf::Document,
        buffers: &[gltf::buffer::Data],
        images: &[gltf::image::Data],
    ) -> Result<Self> {
        let textures: Vec<Image> = images.iter().map(Image::from_gltf).collect();

        let materials: Vec<Material> = doc
            .materials()
            .map(|mat| {
                let pbr = mat.pbr_metallic_roughness();
                let base_color_factor = pbr.base_color_factor();
                let base_color_texture = pbr.base_color_texture()
                    .map(|info| info.texture().source().index());
                Material {
                    params: MaterialParams { base_color_factor },
                    emissive: mat.emissive_factor(),
                    base_color_texture,
                }
            })
            .collect();

        let skinned = doc.skins().next().is_some();
        let mut vertices: Vec<Vertex> = Vec::new();
        let mut skin: Vec<SkinVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut meshes: Vec<Mesh> = Vec::new();

        for mesh in doc.meshes() {
            let mut primitives: Vec<Primitive> = Vec::new();
            for prim in mesh.primitives() {
                if prim.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                let reader = prim.reader(|buf| Some(&buffers[buf.index()]));

                let positions: Vec<[f32; 3]> = reader
                    .read_positions()
                    .map(|it| it.collect())
                    .unwrap_or_default();
                if positions.is_empty() {
                    continue;
                }
                let normals: Vec<[f32; 3]> = reader
                    .read_normals()
                    .map(|it| it.collect())
                    .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
                let uvs: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|it| it.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

                let base_vertex = vertices.len() as i32;
                for i in 0..positions.len() {
                    vertices.push(Vertex { pos: positions[i], normal: normals[i], uv: uvs[i] });
                }
                if skinned {
                    let joints: Vec<[u16; 4]> = reader
                        .read_joints(0)
                        .map(|it| it.into_u16().collect())
                        .unwrap_or_default();
                    let weights: Vec<[f32; 4]> = reader
                        .read_weights(0)
                        .map(|it| it.into_f32().collect())
                        .unwrap_or_default();
                    skin.extend((0..positions.len()).map(|i| match (joints.get(i), weights.get(i)) {
                        (Some(&j), Some(&w)) => SkinVertex { joints: j, weights: w },
                        _ => SkinVertex::default(),
                    }));
                }

                let first_index = indices.len() as u32;
                let idx_vec: Vec<u32> = reader
                    .read_indices()
                    .map(|it| it.into_u32().collect())
                    .unwrap_or_else(|| (0..positions.len() as u32).collect());
                let index_count = idx_vec.len() as u32;
                indices.extend_from_slice(&idx_vec);

                let material = prim.material().index().unwrap_or(usize::MAX);
                primitives.push(Primitive { first_index, index_count, base_vertex, material });
            }
            meshes.push(Mesh { primitives });
        }

        if vertices.is_empty() {
            vertices.push(Vertex::default());
            if skinned {
                skin.push(SkinVertex::default());
            }
        }
        if indices.is_empty() {
            indices.push(0);
        }

        let nodes: Vec<Node> = doc
            .nodes()
            .map(|node| {
                let (translation, rotation, scale) = match node.transform() {
                    gltf::scene::Transform::Matrix { matrix } => {
                        let m = Mat4::from_cols_array_2d(&matrix);
                        let (s, r, t) = m.to_scale_rotation_translation();
                        (t, r, s)
                    }
                    gltf::scene::Transform::Decomposed { translation, rotation, scale } => (
                        Vec3::from(translation),
                        Quat::from_array(rotation),
                        Vec3::from(scale),
                    ),
                };
                Node {
                    name:        node.name().unwrap_or_default().to_string(),
                    children:    node.children().map(|c| c.index()).collect(),
                    mesh:        node.mesh().map(|m| m.index()),
                    skin:        node.skin().map(|s| s.index()),
                    light:       node.light().map(|l| l.index()),
                    translation,
                    rotation,
                    scale,
                }
            })
            .collect();

        let roots: Vec<usize> = doc
            .default_scene()
            .or_else(|| doc.scenes().next())
            .map(|scene| scene.nodes().map(|n| n.index()).collect())
            .unwrap_or_default();

        let mut draw_nodes = Vec::new();
        let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
        while let Some(n) = stack.pop() {
            if nodes[n].mesh.is_some() {
                draw_nodes.push(n);
            }
            stack.extend(nodes[n].children.iter().rev());
        }

        let skins: Vec<Skin> = doc
            .skins()
            .map(|skin| {
                let joints: Vec<usize> = skin.joints().map(|n| n.index()).collect();
                let inverse_binds: Vec<Mat4> = skin
                    .reader(|buf| Some(&buffers[buf.index()]))
                    .read_inverse_bind_matrices()
                    .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                    .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
                Skin { joints, inverse_binds }
            })
            .collect();

        let animations: Vec<Animation> = doc
            .animations()
            .map(|anim| {
                let samplers: Vec<AnimSampler> = anim
                    .samplers()
                    .map(|s| {
                        let reader = anim
                            .channels()
                            .find(|ch| ch.sampler().index() == s.index())
                            .map(|ch| ch.reader(|buf| Some(&buffers[buf.index()])));
                        let Some(reader) = reader else {
                            return AnimSampler {
                                times: vec![0.0],
                                values: AnimValues::Vec3s(vec![Vec3::ZERO]),
                                interp: Interpolation::Linear,
                            };
                        };
                        let times: Vec<f32> = reader
                            .read_inputs()
                            .map(|it| it.collect())
                            .unwrap_or_default();
                        let interp = match s.interpolation() {
                            GltfInterp::Linear      => Interpolation::Linear,
                            GltfInterp::Step        => Interpolation::Step,
                            GltfInterp::CubicSpline => Interpolation::CubicSpline,
                        };
                        let values = match reader.read_outputs() {
                            Some(ReadOutputs::Translations(it) | ReadOutputs::Scales(it)) => {
                                AnimValues::Vec3s(it.map(Vec3::from).collect())
                            }
                            Some(ReadOutputs::Rotations(it)) => {
                                AnimValues::Quats(it.into_f32().map(Quat::from_array).collect())
                            }
                            _ => AnimValues::Vec3s(vec![Vec3::ZERO]),
                        };
                        AnimSampler { times, values, interp }
                    })
                    .collect();

                let channels: Vec<AnimChannel> = anim
                    .channels()
                    .filter_map(|ch| {
                        use gltf::animation::Property;
                        let target = match ch.target().property() {
                            Property::Translation   => ChannelTarget::Translation,
                            Property::Rotation      => ChannelTarget::Rotation,
                            Property::Scale         => ChannelTarget::Scale,
                            Property::MorphTargetWeights => return None,
                        };
                        Some(AnimChannel {
                            node:    ch.target().node().index(),
                            target,
                            sampler: ch.sampler().index(),
                        })
                    })
                    .collect();

                let duration = samplers
                    .iter()
                    .flat_map(|s| s.times.last().copied())
                    .fold(0.0f32, f32::max);

                Animation {
                    name: anim.name().unwrap_or("").to_owned(),
                    samplers,
                    channels,
                    duration,
                }
            })
            .collect();

        let lights = doc
            .lights()
            .map(|lights| {
                lights
                    .map(|l| Light {
                        name:      l.name().unwrap_or("").to_owned(),
                        kind:      match l.kind() {
                            gltf::khr_lights_punctual::Kind::Directional => LightKind::Directional,
                            gltf::khr_lights_punctual::Kind::Point => LightKind::Point,
                            gltf::khr_lights_punctual::Kind::Spot { inner_cone_angle, outer_cone_angle } => {
                                LightKind::Spot { inner_cone: inner_cone_angle, outer_cone: outer_cone_angle }
                            }
                        },
                        color:     l.color(),
                        intensity: l.intensity(),
                        range:     l.range(),
                        extras:    l.extras().as_ref().map(|raw| raw.get().to_owned()),
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(Self { vertices, skin, indices, meshes, nodes, roots, draw_nodes, skins, animations, materials, textures, lights })
    }
}

impl Image {
    fn from_gltf(img: &gltf::image::Data) -> Self {
        use gltf::image::Format as F;
        use image::{DynamicImage as D, ImageBuffer as B};
        let (w, h) = (img.width, img.height);
        let p = &img.pixels;
        let u16s = || p.as_chunks::<2>().0.iter().map(|c| u16::from_ne_bytes(*c)).collect();
        let f32s = || p.as_chunks::<4>().0.iter().map(|c| f32::from_ne_bytes(*c)).collect();
        let dynamic = match img.format {
            F::R8 => B::from_raw(w, h, p.clone()).map(D::ImageLuma8),
            F::R8G8 => B::from_raw(w, h, p.clone()).map(D::ImageLumaA8),
            F::R8G8B8 => B::from_raw(w, h, p.clone()).map(D::ImageRgb8),
            F::R8G8B8A8 => B::from_raw(w, h, p.clone()).map(D::ImageRgba8),
            F::R16 => B::from_raw(w, h, u16s()).map(D::ImageLuma16),
            F::R16G16 => B::from_raw(w, h, u16s()).map(D::ImageLumaA16),
            F::R16G16B16 => B::from_raw(w, h, u16s()).map(D::ImageRgb16),
            F::R16G16B16A16 => B::from_raw(w, h, u16s()).map(D::ImageRgba16),
            F::R32G32B32FLOAT => B::from_raw(w, h, f32s()).map(D::ImageRgb32F),
            F::R32G32B32A32FLOAT => B::from_raw(w, h, f32s()).map(D::ImageRgba32F),
        };
        dynamic.map_or_else(|| Self { pixels: vec![255; (w * h * 4) as usize], width: w, height: h }, Self::from_dynamic)
    }
}
