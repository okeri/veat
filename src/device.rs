use ash::{Entry, Instance, vk};

use crate::gpu::{Gpu, Result, SHADOW_SIZE, Tex, Tier, aspect};
use crate::text::TextRenderer;
use crate::{Frame, Scene};

pub(crate) const MAX_FRAME_TIME: f32 = 0.1;

pub(crate) const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
const CLEAR: [vk::ClearValue; 2] = [
    vk::ClearValue { color: vk::ClearColorValue { float32: [0.01, 0.01, 0.01, 1.0] } },
    vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
];

pub(crate) struct Target {
    pub(crate) extent:       vk::Extent2D,
    pub(crate) color:        Option<(vk::Image, vk::ImageView)>,
    pub(crate) depth:        Tex,
    pub(crate) depth_layout: vk::ImageLayout,
    pub(crate) sampled:      bool,
    #[cfg(feature = "vulkan11")]
    pub(crate) vk11:         Option<(vk::RenderPass, vk::Framebuffer)>,
}

pub(crate) fn init_scene(gpu: &Gpu, scene: &mut dyn Scene, extent: vk::Extent2D) -> Result<()> {
    scene.init(gpu)?;
    gpu.save_pipeline_cache();
    scene.on_resize(extent.width, extent.height);
    Ok(())
}

pub(crate) fn record_scene(gpu: &Gpu, text: &mut TextRenderer, cmd: vk::CommandBuffer, scene: &mut dyn Scene, target: &Target) {
    text.prepare(gpu, cmd);
    if scene.shadows()
        && let Some(map) = gpu.texture(gpu.shadow_map)
    {
        let extent = vk::Extent2D { width: SHADOW_SIZE, height: SHADOW_SIZE };
        let shadow = Target {
            extent,
            color: None,
            depth: map,
            depth_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            sampled: true,
            #[cfg(feature = "vulkan11")]
            vk11: gpu.vk11.as_ref().map(|v| (v.shadow_pass, v.shadow_framebuffer)),
        };
        pass(gpu, cmd, crate::Canvas::Native.resolve(extent), &shadow, |gpu, frame| scene.render_shadows(gpu, frame));
    }
    pass(gpu, cmd, scene.canvas().resolve(target.extent), target, |gpu, frame| {
        scene.render(gpu, frame);
        text.draw(gpu, frame);
    });
}

fn pass(gpu: &Gpu, cmd: vk::CommandBuffer, viewport: crate::Viewport, target: &Target, render: impl FnOnce(&Gpu, Frame)) {
    use vk::ImageLayout as L;
    let dev = &gpu.device;
    let frame = Frame { cmd, extent: target.extent, viewport };
    let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: target.extent };
    let draw = || {
        unsafe {
            dev.cmd_set_viewport(cmd, 0, &[viewport.vk()]);
            dev.cmd_set_scissor(cmd, 0, &[area]);
        }
        gpu.bind_descriptors(cmd, 0);
        render(gpu, frame);
    };
    #[cfg(feature = "vulkan11")]
    if let Some((render_pass, framebuffer)) = target.vk11 {
        let clear = if target.color.is_some() { &CLEAR[..] } else { &CLEAR[1..] };
        unsafe {
            dev.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(area)
                    .clear_values(clear),
                vk::SubpassContents::INLINE,
            );
        }
        draw();
        unsafe { dev.cmd_end_render_pass(cmd) };
        return;
    }
    let depth_aspect = aspect(target.depth.format);
    if let Some((image, _)) = target.color {
        gpu.barrier(cmd, image, vk::ImageAspectFlags::COLOR, 0, 1, L::UNDEFINED, L::COLOR_ATTACHMENT_OPTIMAL);
    }
    gpu.barrier(cmd, target.depth.image, depth_aspect, 0, 1, target.depth_layout, L::DEPTH_ATTACHMENT_OPTIMAL);
    let color_attachment = target.color.map(|(_, view)| {
        vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(CLEAR[0])
    });
    let depth_attachment = vk::RenderingAttachmentInfo::default()
        .image_view(target.depth.view)
        .image_layout(L::DEPTH_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(if target.sampled { vk::AttachmentStoreOp::STORE } else { vk::AttachmentStoreOp::DONT_CARE })
        .clear_value(CLEAR[1]);
    unsafe {
        dev.cmd_begin_rendering(
            cmd,
            &vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(color_attachment.as_slice())
                .depth_attachment(&depth_attachment),
        );
    }
    draw();
    unsafe { dev.cmd_end_rendering(cmd) };
    if let Some((image, _)) = target.color {
        gpu.barrier(cmd, image, vk::ImageAspectFlags::COLOR, 0, 1, L::COLOR_ATTACHMENT_OPTIMAL, gpu.color_final);
    }
    if target.sampled {
        gpu.barrier(cmd, target.depth.image, depth_aspect, 0, 1, L::DEPTH_ATTACHMENT_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL);
    }
}

pub(crate) fn create_instance(entry: &Entry, extensions: &[*const std::ffi::c_char]) -> Result<Instance> {
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"veat")
        .engine_name(c"veat")
        .api_version(vk::API_VERSION_1_3);
    #[allow(unused_mut)]
    let mut layers: Vec<*const std::ffi::c_char> = Vec::new();
    #[cfg(feature = "validation")]
    {
        const VALIDATION: &std::ffi::CStr = c"VK_LAYER_KHRONOS_validation";
        let available = unsafe { entry.enumerate_instance_layer_properties()? };
        if available.iter().any(|l| l.layer_name_as_c_str() == Ok(VALIDATION)) {
            layers.push(VALIDATION.as_ptr());
        } else {
            log::warn!("validation layer requested but not installed");
        }
    }
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(extensions)
        .enabled_layer_names(&layers);
    Ok(unsafe { entry.create_instance(&info, None)? })
}

fn required_features(instance: &Instance, device: vk::PhysicalDevice) -> bool {
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
    unsafe { instance.get_physical_device_features2(device, &mut f2) };
    let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
    unsafe { instance.get_physical_device_properties2(device, &mut p2) };
    let slots = crate::gpu::MAX_TEXTURES;
    if p12.max_per_stage_descriptor_update_after_bind_samplers < slots
        || p12.max_per_stage_descriptor_update_after_bind_sampled_images < slots
        || p12.max_descriptor_set_update_after_bind_samplers < slots
        || p12.max_descriptor_set_update_after_bind_sampled_images < slots
    {
        return false;
    }
    [
        f13.dynamic_rendering,
        f13.synchronization2,
        f12.descriptor_indexing,
        f12.shader_sampled_image_array_non_uniform_indexing,
        f12.descriptor_binding_partially_bound,
        f12.descriptor_binding_sampled_image_update_after_bind,
        f12.buffer_device_address,
    ]
    .iter()
    .all(|&f| f == vk::TRUE)
}

pub(crate) fn pick_physical_device(
    instance: &Instance,
    surface: Option<(&ash::khr::surface::Instance, vk::SurfaceKHR)>,
) -> Result<(vk::PhysicalDevice, u32, Tier)> {
    let rank = |kind: vk::PhysicalDeviceType| match kind {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 4,
        _ => 3,
    };
    let mut best: Option<(i32, vk::PhysicalDevice, u32, Tier)> = None;
    for device in unsafe { instance.enumerate_physical_devices()? } {
        let props = unsafe { instance.get_physical_device_properties(device) };
        #[cfg(feature = "vulkan11")]
        let forced = std::env::var_os("VEAT_VULKAN11").is_some_and(|v| v == "1");
        #[cfg(not(feature = "vulkan11"))]
        let forced = false;
        let tier = if !forced && props.api_version >= vk::API_VERSION_1_3 && required_features(instance, device) {
            Tier::Vk13
        } else {
            #[cfg(feature = "vulkan11")]
            if crate::vk11::Vk11::suitable(instance, device) {
                Tier::Vk11
            } else {
                continue;
            }
            #[cfg(not(feature = "vulkan11"))]
            continue;
        };
        let exts = unsafe { instance.enumerate_device_extension_properties(device)? };
        if surface.is_some() && !exts.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::swapchain::NAME)) {
            continue;
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(device) };
        let family = families.iter().enumerate().position(|(i, f)| {
            f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                && surface.is_none_or(|(loader, surface)| unsafe {
                    loader.get_physical_device_surface_support(device, i as u32, surface).unwrap_or(false)
                })
        });
        let score = rank(props.device_type) + if tier == Tier::Vk13 { 0 } else { 10 };
        if let Some(family) = family && best.is_none_or(|(s, ..)| score < s) {
            best = Some((score, device, family as u32, tier));
        }
    }
    best.map(|(_, device, family, tier)| (device, family, tier)).ok_or_else(|| {
        if cfg!(feature = "vulkan11") {
            "no suitable Vulkan device found (needs 1.3, or 1.1 with buffer device address)".into()
        } else {
            "no suitable Vulkan 1.3 device found".into()
        }
    })
}

