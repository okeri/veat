use ash::vk;
use glyph_brush::{BrushAction, BrushError, GlyphBrush, GlyphBrushBuilder, ab_glyph::FontArc};
pub use glyph_brush::{FontId, HorizontalAlign, Layout, Section, Text, VerticalAlign};

use crate::gpu::{Gpu, Result, layers};
use crate::{Frame, pipeline};

const TEX_W: u32 = 1024;
const TEX_H: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy)]
struct TextVertex {
    pos:   [f32; 2],
    uv:    [f32; 2],
    color: [f32; 4],
}

impl TextVertex {
    fn quad(gv: glyph_brush::GlyphVertex) -> [TextVertex; 4] {
        let (p, t, c) = (gv.pixel_coords, gv.tex_coords, gv.extra.color);
        [
            TextVertex { pos: [p.min.x, p.min.y], uv: [t.min.x, t.min.y], color: c },
            TextVertex { pos: [p.max.x, p.min.y], uv: [t.max.x, t.min.y], color: c },
            TextVertex { pos: [p.min.x, p.max.y], uv: [t.min.x, t.max.y], color: c },
            TextVertex { pos: [p.max.x, p.max.y], uv: [t.max.x, t.max.y], color: c },
        ]
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    screen: [f32; 2],
    atlas:  u32,
}

pub struct TextRenderer {
    brush:    Option<GlyphBrush<[TextVertex; 4]>>,
    atlas:    u32,
    size:     (u32, u32),
    pipeline: vk::Pipeline,
    verts:    Vec<TextVertex>,
    offset:   u64,
    count:    u32,
}

impl TextRenderer {
    fn create_atlas(gpu: &Gpu, width: u32, height: u32) -> Result<u32> {
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        gpu.blank_texture(width, height, vk::Format::R8_UNORM, usage, gpu.sampler_clamp)
    }

    pub(crate) fn new(gpu: &Gpu) -> Result<Self> {
        let atlas = Self::create_atlas(gpu, TEX_W, TEX_H)?;
        let pipeline = pipeline::graphics(&gpu.device, gpu.pipeline_cache, &gpu.target, gpu.pipeline_layout, &pipeline::Desc {
            vert: spv!("text.vert"),
            frag: spv!("text.frag"),
            bindings: &[pipeline::binding(0, std::mem::size_of::<TextVertex>() as u32, vk::VertexInputRate::VERTEX)],
            attrs: &[
                pipeline::attr(0, 0, vk::Format::R32G32_SFLOAT, 0),
                pipeline::attr(1, 0, vk::Format::R32G32_SFLOAT, 8),
                pipeline::attr(2, 0, vk::Format::R32G32B32A32_SFLOAT, 16),
            ],
            cull: false,
            depth_test: false,
            depth_write: false,
            blend: true,
            depth_bias: false,
        })?;

        Ok(Self { brush: None, atlas, size: (TEX_W, TEX_H), pipeline, verts: Vec::new(), offset: 0, count: 0 })
    }

    pub fn add_font(&mut self, data: &[u8]) -> Result<FontId> {
        let font = FontArc::try_from_vec(data.to_vec())?;
        Ok(match &mut self.brush {
            Some(brush) => brush.add_font(font),
            None => {
                self.brush = Some(GlyphBrushBuilder::using_font(font).initial_cache_size(self.size).build());
                FontId::default()
            }
        })
    }

    pub fn queue(&mut self, section: Section<'_>) {
        if let Some(brush) = &mut self.brush {
            brush.queue(section);
        }
    }

    pub(crate) fn prepare(&mut self, gpu: &Gpu, cmd: vk::CommandBuffer) {
        self.count = 0;
        let Some(brush) = self.brush.as_mut() else { return };
        let mut regions = Vec::new();

        let result = loop {
            regions.clear();
            let result = brush.process_queued(
                |rect, data| {
                    if let Some(offset) = gpu.arena.push(data) {
                        regions.push(
                            vk::BufferImageCopy::default()
                                .buffer_offset(offset)
                                .image_subresource(layers(0))
                                .image_offset(vk::Offset3D { x: rect.min[0] as i32, y: rect.min[1] as i32, z: 0 })
                                .image_extent(vk::Extent3D { width: rect.width(), height: rect.height(), depth: 1 }),
                        );
                    }
                },
                TextVertex::quad,
            );
            let Err(BrushError::TextureTooSmall { suggested }) = result else { break result };
            let max = gpu.limits.max_image_dimension2_d;
            let grown = (suggested.0.min(max), suggested.1.min(max));
            if grown == self.size {
                break result;
            }
            match Self::create_atlas(gpu, grown.0, grown.1) {
                Ok(id) => {
                    gpu.free_texture(self.atlas);
                    self.atlas = id;
                    self.size = grown;
                    brush.resize_texture(grown.0, grown.1);
                }
                Err(e) => {
                    log::error!("text atlas could not grow to {grown:?}: {e}");
                    break result;
                }
            }
        };
        match result {
            Ok(BrushAction::Draw(quads)) => {
                self.verts.clear();
                for q in &quads {
                    self.verts.extend_from_slice(&[q[0], q[1], q[2], q[1], q[3], q[2]]);
                }
            }
            Ok(BrushAction::ReDraw) => {}
            Err(BrushError::TextureTooSmall { suggested }) => {
                log::warn!("text atlas too small, {suggested:?} suggested; text dropped");
                self.verts.clear();
            }
        }

        let Some(tex) = gpu.texture(self.atlas) else { return };
        if !regions.is_empty() {
            use vk::ImageLayout as L;
            gpu.barrier(cmd, tex.image, vk::ImageAspectFlags::COLOR, 0, 1, L::SHADER_READ_ONLY_OPTIMAL, L::TRANSFER_DST_OPTIMAL);
            unsafe {
                gpu.device.cmd_copy_buffer_to_image(cmd, gpu.arena.buffer, tex.image, L::TRANSFER_DST_OPTIMAL, &regions);
            }
            gpu.barrier(cmd, tex.image, vk::ImageAspectFlags::COLOR, 0, 1, L::TRANSFER_DST_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL);
        }
        if let Some(offset) = gpu.arena.push(&self.verts) {
            self.offset = offset;
            self.count = self.verts.len() as u32;
        }
    }

    pub(crate) fn draw(&self, gpu: &Gpu, frame: Frame) {
        if self.count == 0 {
            return;
        }
        let pc = PushConstants { screen: frame.size().to_array(), atlas: self.atlas };
        let dev = &gpu.device;
        unsafe {
            dev.cmd_bind_pipeline(frame.cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            dev.cmd_bind_vertex_buffers(frame.cmd, 0, &[gpu.arena.buffer], &[self.offset]);
            gpu.push(frame.cmd, &pc);
            dev.cmd_draw(frame.cmd, self.count, 1, 0, 0);
        }
    }

    pub(crate) fn destroy(&self, gpu: &Gpu) {
        unsafe { gpu.device.destroy_pipeline(self.pipeline, None) };
        gpu.free_texture(self.atlas);
    }
}
