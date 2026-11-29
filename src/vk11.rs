use std::cell::{Cell, RefCell};

use ash::{Device, Instance, vk};

use crate::gpu::{Gpu, MAX_TEXTURES, Result};

pub(crate) struct Vk11 {
    pub render_pass: vk::RenderPass,
    pub shadow_pass: vk::RenderPass,
    pub shadow_framebuffer: vk::Framebuffer,
    pending:         RefCell<Vec<Vec<(u32, vk::DescriptorImageInfo)>>>,
    bound:           Cell<bool>,
    blank:           Cell<Option<vk::DescriptorImageInfo>>,
    bda:             ash::khr::buffer_device_address::Device,
}

impl Vk11 {
    pub(crate) fn new(instance: &Instance, device: &Device, render_pass: vk::RenderPass, shadow_pass: vk::RenderPass, frames: usize) -> Self {
        Self {
            render_pass,
            shadow_pass,
            shadow_framebuffer: vk::Framebuffer::null(),
            pending: RefCell::new(vec![Vec::new(); frames]),
            bound: Cell::new(false),
            blank: Cell::new(None),
            bda: ash::khr::buffer_device_address::Device::new(instance, device),
        }
    }

    pub(crate) fn suitable(instance: &Instance, device: vk::PhysicalDevice) -> bool {
        let props = unsafe { instance.get_physical_device_properties(device) };
        if props.api_version < vk::API_VERSION_1_1 {
            return false;
        }
        let Ok(exts) = (unsafe { instance.enumerate_device_extension_properties(device) }) else { return false };
        if !exts.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::buffer_device_address::NAME)) {
            return false;
        }
        let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut bda);
        unsafe { instance.get_physical_device_features2(device, &mut f2) };
        let dynamic_indexing = f2.features.shader_sampled_image_array_dynamic_indexing == vk::TRUE;
        let limits = props.limits;
        bda.buffer_device_address == vk::TRUE
            && dynamic_indexing
            && limits.max_per_stage_descriptor_samplers >= MAX_TEXTURES
            && limits.max_per_stage_descriptor_sampled_images >= MAX_TEXTURES
            && limits.max_descriptor_set_samplers >= MAX_TEXTURES
            && limits.max_descriptor_set_sampled_images >= MAX_TEXTURES
    }

    pub(crate) fn render_pass(device: &Device, color: Option<(vk::Format, vk::ImageLayout)>, depth: vk::Format) -> Result<vk::RenderPass> {
        use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
        let attachment = |format, store, final_layout| {
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(store)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(L::UNDEFINED)
                .final_layout(final_layout)
        };
        let depth_ref = vk::AttachmentReference { attachment: color.is_some() as u32, layout: L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let color_ref = [vk::AttachmentReference { attachment: 0, layout: L::COLOR_ATTACHMENT_OPTIMAL }];
        let tests = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
        let depth_rw = A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
        let (attachments, color_refs, mut dependencies): (Vec<_>, &[_], Vec<_>) = match color {
            Some((color, color_final)) => (
                vec![
                    attachment(color, vk::AttachmentStoreOp::STORE, color_final),
                    attachment(depth, vk::AttachmentStoreOp::DONT_CARE, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                ],
                &color_ref,
                vec![vk::SubpassDependency::default()
                    .src_subpass(vk::SUBPASS_EXTERNAL)
                    .dst_subpass(0)
                    .src_stage_mask(S::COLOR_ATTACHMENT_OUTPUT | tests)
                    .dst_stage_mask(S::COLOR_ATTACHMENT_OUTPUT | tests)
                    .src_access_mask(A::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_access_mask(A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE)],
            ),
            None => (
                vec![attachment(depth, vk::AttachmentStoreOp::STORE, L::SHADER_READ_ONLY_OPTIMAL)],
                &[],
                vec![
                    vk::SubpassDependency::default()
                        .src_subpass(vk::SUBPASS_EXTERNAL)
                        .dst_subpass(0)
                        .src_stage_mask(S::FRAGMENT_SHADER)
                        .dst_stage_mask(tests)
                        .src_access_mask(A::SHADER_READ)
                        .dst_access_mask(depth_rw),
                    vk::SubpassDependency::default()
                        .src_subpass(0)
                        .dst_subpass(vk::SUBPASS_EXTERNAL)
                        .src_stage_mask(tests)
                        .dst_stage_mask(S::FRAGMENT_SHADER)
                        .src_access_mask(depth_rw)
                        .dst_access_mask(A::SHADER_READ),
                ],
            ),
        };
        if matches!(color, Some((_, L::TRANSFER_SRC_OPTIMAL))) {
            dependencies.push(
                vk::SubpassDependency::default()
                    .src_subpass(0)
                    .dst_subpass(vk::SUBPASS_EXTERNAL)
                    .src_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(S::TRANSFER)
                    .src_access_mask(A::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(A::TRANSFER_READ),
            );
        }
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(color_refs)
            .depth_stencil_attachment(&depth_ref)];
        let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpass).dependencies(&dependencies);
        Ok(unsafe { device.create_render_pass(&info, None)? })
    }

    pub(crate) fn framebuffer(
        device: &Device,
        render_pass: vk::RenderPass,
        attachments: &[vk::ImageView],
        extent: vk::Extent2D,
    ) -> Result<vk::Framebuffer> {
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(attachments)
            .width(extent.width)
            .height(extent.height)
            .layers(1);
        Ok(unsafe { device.create_framebuffer(&info, None)? })
    }

    pub(crate) fn address(&self, buffer: vk::Buffer) -> u64 {
        unsafe { self.bda.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) }
    }

    fn fill(&self, device: &Device, sets: &[vk::DescriptorSet], white: vk::DescriptorImageInfo) {
        let all: Vec<_> = (0..MAX_TEXTURES).map(|id| (id, white)).collect();
        for &set in sets {
            Gpu::write_textures(device, set, &all);
        }
        self.blank.set(Some(white));
    }

    pub(crate) fn set_slot(&self, device: &Device, sets: &[vk::DescriptorSet], frame: usize, id: u32, info: Option<vk::DescriptorImageInfo>) {
        let Some(info) = info.or(self.blank.get()) else { return };
        if self.blank.get().is_none() {
            return self.fill(device, sets, info);
        }
        let mut pending = self.pending.borrow_mut();
        for (f, queue) in pending.iter_mut().enumerate() {
            if f == frame && !self.bound.get() {
                Gpu::write_textures(device, sets[f], &[(id, info)]);
            } else {
                queue.retain(|(slot, _)| *slot != id);
                queue.push((id, info));
            }
        }
    }

    pub(crate) fn begin_frame(&self, device: &Device, sets: &[vk::DescriptorSet], frame: usize) {
        self.bound.set(false);
        let slots = std::mem::take(&mut self.pending.borrow_mut()[frame]);
        if !slots.is_empty() {
            Gpu::write_textures(device, sets[frame], &slots);
        }
    }

    pub(crate) fn mark_bound(&self) {
        self.bound.set(true);
    }

    pub(crate) fn draw_runs(device: &Device, cmd: vk::CommandBuffer, vertices: u32, count: usize, tex: impl Fn(usize) -> u32) {
        let mut start = 0;
        while start < count {
            let t = tex(start);
            let end = (start..count).find(|&i| tex(i) != t).unwrap_or(count);
            unsafe { device.cmd_draw(cmd, vertices, (end - start) as u32, 0, start as u32) };
            start = end;
        }
    }

    pub(crate) fn destroy(&self, device: &Device) {
        unsafe {
            device.destroy_framebuffer(self.shadow_framebuffer, None);
            device.destroy_render_pass(self.render_pass, None);
            device.destroy_render_pass(self.shadow_pass, None);
        }
    }
}
