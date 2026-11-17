use ash::{Device, vk};
use std::slice;

use crate::gpu::Result;

#[derive(Clone, Copy)]
pub struct Shader {
    pub spv:  &'static [u8],
    #[cfg(feature = "vulkan11")]
    pub vk11: &'static [u8],
}

impl Shader {
    #[cfg_attr(not(feature = "vulkan11"), allow(unused_variables))]
    pub const fn new(spv: &'static [u8], vk11: &'static [u8]) -> Self {
        Self {
            spv,
            #[cfg(feature = "vulkan11")]
            vk11,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Target {
    pub color: vk::Format,
    pub depth: vk::Format,
    #[cfg(feature = "vulkan11")]
    pub render_pass: Option<vk::RenderPass>,
}

pub struct Desc<'a> {
    pub vert:        Shader,
    pub frag:        Shader,
    pub bindings:    &'a [vk::VertexInputBindingDescription],
    pub attrs:       &'a [vk::VertexInputAttributeDescription],
    pub cull:        bool,
    pub depth_test:  bool,
    pub depth_write: bool,
    pub blend:       bool,
    pub depth_bias:  bool,
}

impl Desc<'_> {
    fn module(device: &Device, spv: &[u8]) -> Result<vk::ShaderModule> {
        let code: Vec<u32> = spv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        Ok(unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)? })
    }
}

pub fn binding(index: u32, stride: u32, rate: vk::VertexInputRate) -> vk::VertexInputBindingDescription {
    vk::VertexInputBindingDescription { binding: index, stride, input_rate: rate }
}

pub fn attr(location: u32, binding: u32, format: vk::Format, offset: u32) -> vk::VertexInputAttributeDescription {
    vk::VertexInputAttributeDescription { location, binding, format, offset }
}

pub fn graphics(
    device: &Device,
    cache: vk::PipelineCache,
    target: &Target,
    layout: vk::PipelineLayout,
    d: &Desc,
) -> Result<vk::Pipeline> {
    let (color_format, depth_format) = (target.color, target.depth);
    let (vert, frag) = (d.vert.spv, d.frag.spv);
    #[cfg(feature = "vulkan11")]
    let (vert, frag) = if target.render_pass.is_some() { (d.vert.vk11, d.frag.vk11) } else { (vert, frag) };
    let vert = Desc::module(device, vert)?;
    let frag = match Desc::module(device, frag) {
        Ok(frag) => frag,
        Err(e) => {
            unsafe { device.destroy_shader_module(vert, None) };
            return Err(e);
        }
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(c"main"),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(frag).name(c"main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(d.bindings)
        .vertex_attribute_descriptions(d.attrs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .cull_mode(if d.cull { vk::CullModeFlags::BACK } else { vk::CullModeFlags::NONE })
        .depth_bias_enable(d.depth_bias)
        .depth_bias_constant_factor(1.5)
        .depth_bias_slope_factor(2.0)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(d.depth_test)
        .depth_write_enable(d.depth_write)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let blend_att = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(d.blend)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let has_color = color_format != vk::Format::UNDEFINED;
    let blend_atts: &[vk::PipelineColorBlendAttachmentState] = if has_color { slice::from_ref(&blend_att) } else { &[] };
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(blend_atts);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let color_formats: &[vk::Format] = if has_color { slice::from_ref(&color_format) } else { &[] };
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(color_formats)
        .depth_attachment_format(depth_format);

    #[allow(unused_mut)]
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout);
    #[cfg(feature = "vulkan11")]
    let vk11_pass = target.render_pass;
    #[cfg(not(feature = "vulkan11"))]
    let vk11_pass: Option<vk::RenderPass> = None;
    info = match vk11_pass {
        Some(render_pass) => info.render_pass(render_pass).subpass(0),
        None => info.push_next(&mut rendering),
    };
    let pipelines = unsafe { device.create_graphics_pipelines(cache, &[info], None) };
    unsafe {
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
    }
    Ok(pipelines.map_err(|(_, e)| e)?[0])
}
