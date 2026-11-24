use ash::{Device, Entry, Instance, vk};
use glam::Mat4;
use std::cell::{Cell, RefCell};

use crate::image::Image;
use crate::sprite::Sprite;

pub type Error = Box<dyn std::error::Error>;
pub type Result<T> = std::result::Result<T, Error>;

pub const MAX_FRAMES: usize = 2;
pub const MAX_TEXTURES: u32 = 1024;
pub const WHITE_TEXTURE: u32 = 0;
pub const PUSH_SIZE: u32 = 128;
pub const SHADOW_SIZE: u32 = 2048;
pub const SHADOW_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
const ARENA_FRAME_SIZE: u64 = 8 << 20;
const ARENA_ALIGN: u64 = 256;

type Retired = (Vec<Bundle>, Vec<u32>, Vec<vk::Pipeline>);

pub fn bytes<T: Copy>(data: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

pub fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

pub fn aspect(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::D24_UNORM_S8_UINT => {
            vk::ImageAspectFlags::DEPTH
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}

pub fn layers(mip: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: mip,
        base_array_layer: 0,
        layer_count: 1,
    }
}

pub fn range(aspect: vk::ImageAspectFlags, base_mip: u32, mips: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspect,
        base_mip_level: base_mip,
        level_count: mips,
        base_array_layer: 0,
        layer_count: 1,
    }
}

type TextureSlot = (Tex, Option<Bundle>);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Tier {
    Vk13,
    #[cfg(feature = "vulkan11")]
    Vk11,
}

impl Tier {
    pub(crate) fn create_device(self, instance: &Instance, physical_device: vk::PhysicalDevice, family: u32) -> Result<Device> {
        let priority = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priority)];
        let mut features = vk::PhysicalDeviceFeatures2::default().features(vk::PhysicalDeviceFeatures {
            shader_sampled_image_array_dynamic_indexing: vk::TRUE,
            ..Default::default()
        });
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info).push_next(&mut features);
        let create = |info: vk::DeviceCreateInfo| -> Result<Device> {
            Ok(unsafe { instance.create_device(physical_device, &info, None)? })
        };
        match self {
            Tier::Vk13 => {
                let extensions = [ash::khr::swapchain::NAME.as_ptr()];
                let mut f12 = vk::PhysicalDeviceVulkan12Features {
                    descriptor_indexing: vk::TRUE,
                    shader_sampled_image_array_non_uniform_indexing: vk::TRUE,
                    descriptor_binding_partially_bound: vk::TRUE,
                    descriptor_binding_sampled_image_update_after_bind: vk::TRUE,
                    buffer_device_address: vk::TRUE,
                    ..Default::default()
                };
                let mut f13 = vk::PhysicalDeviceVulkan13Features {
                    dynamic_rendering: vk::TRUE,
                    synchronization2: vk::TRUE,
                    ..Default::default()
                };
                create(info.enabled_extension_names(&extensions).push_next(&mut f12).push_next(&mut f13))
            }
            #[cfg(feature = "vulkan11")]
            Tier::Vk11 => {
                let extensions = [ash::khr::swapchain::NAME.as_ptr(), ash::khr::buffer_device_address::NAME.as_ptr()];
                let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeaturesKHR { buffer_device_address: vk::TRUE, ..Default::default() };
                create(info.enabled_extension_names(&extensions).push_next(&mut bda))
            }
        }
    }

    fn descriptors(self, device: &Device) -> Result<(vk::DescriptorSetLayout, vk::DescriptorPool, Vec<vk::DescriptorSet>)> {
        let frames = match self {
            Tier::Vk13 => 1,
            #[cfg(feature = "vulkan11")]
            Tier::Vk11 => MAX_FRAMES as u32,
        };
        let bindless = self == Tier::Vk13;
        let cis = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let ubo = vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(cis)
                .descriptor_count(MAX_TEXTURES)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(ubo)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(cis)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let sizes = [
            vk::DescriptorPoolSize { ty: cis, descriptor_count: (MAX_TEXTURES + 1) * frames },
            vk::DescriptorPoolSize { ty: ubo, descriptor_count: frames },
        ];
        let binding_flags = [
            vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::empty(),
        ];
        let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let mut layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let mut pool_info = vk::DescriptorPoolCreateInfo::default().max_sets(frames).pool_sizes(&sizes);
        if bindless {
            layout_info = layout_info.flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).push_next(&mut flags_info);
            pool_info = pool_info.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
        }
        unsafe {
            let layout = device.create_descriptor_set_layout(&layout_info, None)?;
            let pool = device.create_descriptor_pool(&pool_info, None)?;
            let layouts = vec![layout; frames as usize];
            let sets = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts),
            )?;
            Ok((layout, pool, sets))
        }
    }
}

pub struct Gpu {
    pub entry:              Entry,
    pub instance:           Instance,
    pub physical_device:    vk::PhysicalDevice,
    pub device:             Device,
    pub queue_family:       u32,
    pub queue:              vk::Queue,
    pub command_pool:       vk::CommandPool,
    pub color_format:       vk::Format,
    pub depth_format:       vk::Format,
    pub limits:             vk::PhysicalDeviceLimits,
    pub sampler_repeat:     vk::Sampler,
    pub sampler_clamp:      vk::Sampler,
    pub sampler_nearest:    vk::Sampler,
    pub(crate) sampler_shadow: vk::Sampler,
    pub shadow_map:         u32,
    pub arena:              Arena,
    pub pipeline_layout:    vk::PipelineLayout,
    pub(crate) desc_set:    vk::DescriptorSet,
    pub pipeline_cache:     vk::PipelineCache,
    pub(crate) target:      crate::pipeline::Target,
    desc_layout:            vk::DescriptorSetLayout,
    desc_pool:              vk::DescriptorPool,
    pub(crate) mesh_static: vk::Pipeline,
    pub(crate) mesh_skinned: vk::Pipeline,
    pub(crate) mesh_static_blend: vk::Pipeline,
    pub(crate) mesh_skinned_blend: vk::Pipeline,
    pub(crate) shadow_static: vk::Pipeline,
    pub(crate) shadow_skinned: vk::Pipeline,
    sprite_pipeline:        vk::Pipeline,
    textures:               RefCell<Vec<Option<TextureSlot>>>,
    free_ids:               RefCell<Vec<u32>>,
    graveyard:              RefCell<Vec<Retired>>,
    frame:                  Cell<usize>,
    mem_props:              vk::PhysicalDeviceMemoryProperties,
    #[cfg(feature = "vulkan11")]
    pub(crate) vk11:        Option<crate::vk11::Vk11>,
}

impl Gpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        entry: Entry,
        instance: Instance,
        physical_device: vk::PhysicalDevice,
        device: Device,
        queue_family: u32,
        color_format: vk::Format,
        depth_format: vk::Format,
        tier: Tier,
    ) -> Result<Self> {
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let limits = props.limits;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(queue_family),
                None,
            )?
        };
        let sampler = |mode, filter| unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(filter)
                    .min_filter(filter)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(mode)
                    .address_mode_v(mode)
                    .max_lod(vk::LOD_CLAMP_NONE),
                None,
            )
        };
        let sampler_repeat = sampler(vk::SamplerAddressMode::REPEAT, vk::Filter::LINEAR)?;
        let sampler_clamp = sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::Filter::LINEAR)?;
        let sampler_nearest = sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::Filter::NEAREST)?;
        let sampler_shadow = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .compare_enable(true)
                    .compare_op(vk::CompareOp::LESS_OR_EQUAL),
                None,
            )?
        };

        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .size(PUSH_SIZE)];
        let (desc_layout, desc_pool, sets) = tier.descriptors(&device)?;
        let desc_set = sets[0];
        let all_sets = sets.clone();
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&desc_layout))
                    .push_constant_ranges(&push),
                None,
            )?
        };
        let pipeline_cache = Self::load_pipeline_cache(&device, &props)?;
        #[cfg(feature = "vulkan11")]
        let vk11 = match tier {
            Tier::Vk11 => {
                let render_pass = crate::vk11::Vk11::render_pass(&device, Some(color_format), depth_format)?;
                let shadow_pass = crate::vk11::Vk11::render_pass(&device, None, SHADOW_FORMAT)?;
                Some(crate::vk11::Vk11::new(&instance, &device, render_pass, shadow_pass, sets))
            }
            Tier::Vk13 => None,
        };
        let target = crate::pipeline::Target {
            color: color_format,
            depth: depth_format,
            #[cfg(feature = "vulkan11")]
            render_pass: vk11.as_ref().map(|v| v.render_pass),
        };
        let shadow_target = crate::pipeline::Target {
            color: vk::Format::UNDEFINED,
            depth: SHADOW_FORMAT,
            #[cfg(feature = "vulkan11")]
            render_pass: vk11.as_ref().map(|v| v.shadow_pass),
        };
        let [mesh_static, mesh_skinned, mesh_static_blend, mesh_skinned_blend, shadow_static, shadow_skinned] =
            crate::model::GpuModel::pipelines(&device, pipeline_cache, &target, &shadow_target, pipeline_layout)?;
        let sprite_pipeline = Sprite::pipeline(&device, pipeline_cache, &target, pipeline_layout)?;

        let mut gpu = Self {
            entry, instance, physical_device, device, queue_family, queue, command_pool,
            color_format, depth_format, limits, sampler_repeat, sampler_clamp, sampler_nearest, sampler_shadow, shadow_map: WHITE_TEXTURE,
            arena: Arena::default(), pipeline_layout, desc_set, pipeline_cache, target, desc_layout, desc_pool,
            mesh_static, mesh_skinned, mesh_static_blend, mesh_skinned_blend, shadow_static, shadow_skinned, sprite_pipeline,
            textures: RefCell::new(Vec::new()),
            free_ids: RefCell::new(Vec::new()),
            graveyard: RefCell::new((0..MAX_FRAMES).map(|_| (Vec::new(), Vec::new(), Vec::new())).collect()),
            frame: Cell::new(0),
            mem_props,
            #[cfg(feature = "vulkan11")]
            vk11,
        };
        let arena = Arena::new(&gpu)?;
        gpu.arena = arena;
        let info = [vk::DescriptorBufferInfo { buffer: gpu.arena.buffer, offset: 0, range: crate::light::UBO_SIZE }];
        let writes: Vec<_> = all_sets.iter().map(|&set| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .buffer_info(&info)
        }).collect();
        unsafe { gpu.device.update_descriptor_sets(&writes, &[]) };
        let white = gpu.add_texture(&Image { pixels: vec![255; 4], width: 1, height: 1 })?;
        debug_assert_eq!(white, WHITE_TEXTURE);
        gpu.shadow_map = gpu.blank_texture(
            SHADOW_SIZE, SHADOW_SIZE, SHADOW_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED, gpu.sampler_nearest,
        )?;
        let map = gpu.texture(gpu.shadow_map).ok_or("shadow map missing")?;
        let info = [vk::DescriptorImageInfo { sampler: gpu.sampler_shadow, image_view: map.view, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }];
        let writes: Vec<_> = all_sets.iter().map(|&set| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&info)
        }).collect();
        unsafe { gpu.device.update_descriptor_sets(&writes, &[]) };
        Ok(gpu)
    }

    pub(crate) fn bind_descriptors(&self, cmd: vk::CommandBuffer, lights_offset: u32) {
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_layout, 0, &[self.descriptor_set()], &[lights_offset],
            );
        }
    }

    pub(crate) fn descriptor_set(&self) -> vk::DescriptorSet {
        #[cfg(feature = "vulkan11")]
        if let Some(vk11) = &self.vk11 {
            return vk11.set_for(self.frame.get());
        }
        self.desc_set
    }

    pub fn address(&self, buffer: vk::Buffer) -> u64 {
        #[cfg(feature = "vulkan11")]
        if let Some(vk11) = &self.vk11 {
            return vk11.address(buffer);
        }
        unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) }
    }

    pub fn push<T: Copy>(&self, cmd: vk::CommandBuffer, pc: &T) {
        debug_assert!(std::mem::size_of::<T>() as u32 <= PUSH_SIZE);
        unsafe {
            self.device.cmd_push_constants(
                cmd, self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0, bytes(std::slice::from_ref(pc)),
            );
        }
    }

    pub(crate) fn begin_frame(&self, frame: usize) {
        self.frame.set(frame);
        let (bundles, ids, pipelines) = std::mem::take(&mut self.graveyard.borrow_mut()[frame]);
        for bundle in bundles {
            bundle.destroy(self);
        }
        for pipeline in pipelines {
            unsafe { self.device.destroy_pipeline(pipeline, None) };
        }
        self.free_ids.borrow_mut().extend(ids);
        self.arena.begin(frame);
        #[cfg(feature = "vulkan11")]
        if let Some(vk11) = &self.vk11 {
            vk11.begin_frame(&self.device, frame);
        }
    }

    pub fn retire(&self, bundle: Bundle) {
        self.graveyard.borrow_mut()[self.frame.get()].0.push(bundle);
    }

    pub(crate) fn retire_pipeline(&self, pipeline: vk::Pipeline) {
        self.graveyard.borrow_mut()[self.frame.get()].2.push(pipeline);
    }

    pub fn register_texture(&self, tex: Tex, sampler: vk::Sampler, owner: Option<Bundle>) -> Result<u32> {
        let mut textures = self.textures.borrow_mut();
        let id = match self.free_ids.borrow_mut().pop() {
            Some(id) => id,
            None if textures.len() < MAX_TEXTURES as usize => {
                textures.push(None);
                textures.len() as u32 - 1
            }
            None => {
                if let Some(bundle) = owner {
                    bundle.destroy(self);
                }
                return Err("texture slots exhausted".into());
            }
        };
        textures[id as usize] = Some((tex, owner));
        let info = [vk::DescriptorImageInfo {
            sampler,
            image_view: tex.view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        #[cfg(feature = "vulkan11")]
        if let Some(vk11) = &self.vk11 {
            vk11.set_slot(&self.device, self.frame.get(), id, Some(info[0]));
            return Ok(id);
        }
        Self::write_textures(&self.device, self.desc_set, &[(id, info[0])]);
        Ok(id)
    }

    pub(crate) fn write_textures(device: &Device, set: vk::DescriptorSet, slots: &[(u32, vk::DescriptorImageInfo)]) {
        let writes: Vec<vk::WriteDescriptorSet> = slots
            .iter()
            .map(|(id, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .dst_array_element(*id)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    pub(crate) fn view(&self, image: vk::Image, format: vk::Format, mips: u32) -> Result<vk::ImageView> {
        Ok(unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(range(aspect(format), 0, mips)),
                None,
            )?
        })
    }

    pub fn add_texture(&self, img: &Image) -> Result<u32> {
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let res = Bundle::texture(self, img.width, img.height, vk::Format::R8G8B8A8_SRGB, usage, true, |tex| {
            let mut up = Uploader::default();
            up.image(&img.pixels, tex)?;
            up.flush(self)
        })?;
        self.register_texture(res.images[0], self.sampler_clamp, Some(res))
    }

    pub fn blank_texture(&self, width: u32, height: u32, format: vk::Format, usage: vk::ImageUsageFlags, sampler: vk::Sampler) -> Result<u32> {
        let res = Bundle::texture(self, width, height, format, usage, false, |tex| {
            self.one_shot(|cmd| {
                self.barrier(cmd, tex.image, aspect(format), 0, 1, vk::ImageLayout::UNDEFINED, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            })
        })?;
        self.register_texture(res.images[0], sampler, Some(res))
    }

    pub fn texture(&self, id: u32) -> Option<Tex> {
        self.textures.borrow().get(id as usize)?.as_ref().map(|slot| slot.0)
    }

    pub fn free_texture(&self, id: u32) {
        if id == WHITE_TEXTURE {
            return;
        }
        if let Some((_, owner)) = self.textures.borrow_mut().get_mut(id as usize).and_then(Option::take) {
            #[cfg(feature = "vulkan11")]
            if let Some(vk11) = &self.vk11 {
                vk11.set_slot(&self.device, self.frame.get(), id, None);
            }
            let mut graveyard = self.graveyard.borrow_mut();
            let slot = &mut graveyard[self.frame.get()];
            slot.1.push(id);
            if let Some(bundle) = owner {
                slot.0.push(bundle);
            }
        }
    }

    pub fn draw_sprites(&self, frame: crate::Frame, view: Mat4, proj: Mat4, sprites: &[Sprite]) {
        Sprite::draw(self, self.sprite_pipeline, frame, view, proj, sprites);
    }

    pub fn memory_type(&self, type_bits: u32, props: vk::MemoryPropertyFlags) -> Result<u32> {
        (0..self.mem_props.memory_type_count)
            .find(|&i| {
                type_bits & (1 << i) != 0
                    && self.mem_props.memory_types[i as usize].property_flags.contains(props)
            })
            .ok_or_else(|| "no suitable memory type".into())
    }

    pub fn one_shot(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        unsafe {
            let cmd = self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .command_buffer_count(1),
            )?[0];
            let cmds = [cmd];
            let run = || -> Result<()> {
                self.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                f(cmd);
                self.device.end_command_buffer(cmd)?;
                self.device.queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                    vk::Fence::null(),
                )?;
                self.device.queue_wait_idle(self.queue)?;
                Ok(())
            };
            let result = run();
            self.device.free_command_buffers(self.command_pool, &cmds);
            result
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn barrier(
        &self,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mips: u32,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) {
        let (src_stage, src_access) = Self::sync(old);
        let (dst_stage, dst_access) = Self::sync(new);
        let range = range(aspect, base_mip, mips);
        #[cfg(feature = "vulkan11")]
        if self.vk11.is_some() {
            let stage = |s: vk::PipelineStageFlags2| vk::PipelineStageFlags::from_raw(s.as_raw() as u32);
            let access = |a: vk::AccessFlags2| vk::AccessFlags::from_raw(a.as_raw() as u32);
            let barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(access(src_access))
                .dst_access_mask(access(dst_access))
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range);
            unsafe {
                self.device.cmd_pipeline_barrier(
                    cmd, stage(src_stage), stage(dst_stage), vk::DependencyFlags::empty(), &[], &[],
                    std::slice::from_ref(&barrier),
                );
            }
            return;
        }
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(old)
            .new_layout(new)
            .image(image)
            .subresource_range(range);
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier)),
            );
        }
    }

    fn sync(layout: vk::ImageLayout) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
        match layout {
            L::TRANSFER_DST_OPTIMAL => (S::TRANSFER, A::TRANSFER_WRITE),
            L::TRANSFER_SRC_OPTIMAL => (S::TRANSFER, A::TRANSFER_READ),
            L::SHADER_READ_ONLY_OPTIMAL => (S::FRAGMENT_SHADER, A::SHADER_READ),
            L::COLOR_ATTACHMENT_OPTIMAL => (
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
            ),
            L::DEPTH_ATTACHMENT_OPTIMAL | L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            L::PRESENT_SRC_KHR => (S::BOTTOM_OF_PIPE, A::NONE),
            _ => (S::TOP_OF_PIPE, A::NONE),
        }
    }

    fn cache_path() -> Option<std::path::PathBuf> {
        #[cfg(feature = "android")]
        {
            crate::platform::android::Android::data_path().map(|p| p.join("pipeline.cache"))
        }
        #[cfg(not(feature = "android"))]
        {
            std::env::var_os("XDG_CACHE_HOME")
                .map(std::path::PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
                .map(|p| p.join("veat/pipeline.cache"))
        }
    }

    fn load_pipeline_cache(device: &Device, props: &vk::PhysicalDeviceProperties) -> Result<vk::PipelineCache> {
        let data = Self::cache_path().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
        let field = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        let valid = data.len() >= 32
            && field(4) == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
            && field(8) == props.vendor_id
            && field(12) == props.device_id
            && data[16..32] == props.pipeline_cache_uuid;
        let initial = if valid { data.as_slice() } else { &[] };
        Ok(unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(initial), None)? })
    }

    pub(crate) fn save_pipeline_cache(&self) {
        let Some(path) = Self::cache_path() else { return };
        if let Ok(data) = unsafe { self.device.get_pipeline_cache_data(self.pipeline_cache) } {
            let _ = path.parent().map(std::fs::create_dir_all);
            if let Err(e) = std::fs::write(&path, data) {
                log::warn!("could not save pipeline cache to {}: {e}", path.display());
            }
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for (bundles, _, pipelines) in self.graveyard.take() {
                for pipeline in pipelines {
                    self.device.destroy_pipeline(pipeline, None);
                }
                for bundle in bundles {
                    bundle.destroy(self);
                }
            }
            for bundle in self.textures.take().into_iter().flatten().filter_map(|(_, owner)| owner) {
                bundle.destroy(self);
            }
            self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            self.device.destroy_pipeline(self.sprite_pipeline, None);
            self.device.destroy_pipeline(self.mesh_skinned_blend, None);
            self.device.destroy_pipeline(self.mesh_static_blend, None);
            self.device.destroy_pipeline(self.mesh_skinned, None);
            self.device.destroy_pipeline(self.mesh_static, None);
            self.device.destroy_pipeline(self.shadow_static, None);
            self.device.destroy_pipeline(self.shadow_skinned, None);
            self.device.destroy_pipeline_layout(self.pipeline_layout, None);
            #[cfg(feature = "vulkan11")]
            if let Some(vk11) = &self.vk11 {
                vk11.destroy(&self.device);
            }
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.desc_layout, None);
            self.arena.res.destroy(self);
            self.device.destroy_sampler(self.sampler_repeat, None);
            self.device.destroy_sampler(self.sampler_clamp, None);
            self.device.destroy_sampler(self.sampler_nearest, None);
            self.device.destroy_sampler(self.sampler_shadow, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Tex {
    pub image:  vk::Image,
    pub view:   vk::ImageView,
    pub width:  u32,
    pub height: u32,
    pub mips:   u32,
    pub format: vk::Format,
}

impl Tex {
    fn bytes_per_pixel(&self) -> usize {
        match self.format {
            vk::Format::R8_UNORM => 1,
            _ => 4,
        }
    }
}

enum Res {
    Buf(vk::Buffer),
    Img(usize),
}

pub struct Bundle {
    memory:      vk::DeviceMemory,
    pub buffers: Vec<vk::Buffer>,
    pub images:  Vec<Tex>,
    pub ptr:     *mut u8,
    pending:     Vec<(Res, vk::MemoryRequirements)>,
    addressable: bool,
}

unsafe impl Send for Bundle {}

impl Default for Bundle {
    fn default() -> Self {
        Self {
            memory: vk::DeviceMemory::null(),
            buffers: Vec::new(),
            images: Vec::new(),
            ptr: std::ptr::null_mut(),
            pending: Vec::new(),
            addressable: false,
        }
    }
}

impl Bundle {
    #[allow(clippy::too_many_arguments)]
    fn texture(
        gpu: &Gpu,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        mipmapped: bool,
        fill: impl FnOnce(Tex) -> Result<()>,
    ) -> Result<Self> {
        let mut res = Self::default();
        let made = res
            .image(gpu, width, height, format, usage, mipmapped)
            .and_then(|_| res.bind(gpu, vk::MemoryPropertyFlags::DEVICE_LOCAL))
            .and_then(|_| fill(res.images[0]));
        match made {
            Ok(()) => Ok(res),
            Err(e) => {
                res.destroy(gpu);
                Err(e)
            }
        }
    }

    pub fn buffer(&mut self, gpu: &Gpu, size: u64, usage: vk::BufferUsageFlags) -> Result<vk::Buffer> {
        let buffer = unsafe {
            gpu.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size.max(1)).usage(usage),
                None,
            )?
        };
        let req = unsafe { gpu.device.get_buffer_memory_requirements(buffer) };
        self.addressable |= usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        self.buffers.push(buffer);
        self.pending.push((Res::Buf(buffer), req));
        Ok(buffer)
    }

    pub fn image(
        &mut self,
        gpu: &Gpu,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        mipmapped: bool,
    ) -> Result<usize> {
        let mips = if mipmapped { 32 - width.max(height).leading_zeros() } else { 1 };
        let usage = if mips > 1 { usage | vk::ImageUsageFlags::TRANSFER_SRC } else { usage };
        let image = unsafe {
            gpu.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(mips)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage),
                None,
            )?
        };
        let req = unsafe { gpu.device.get_image_memory_requirements(image) };
        let idx = self.images.len();
        self.images.push(Tex { image, view: vk::ImageView::null(), width, height, mips, format });
        self.pending.push((Res::Img(idx), req));
        Ok(idx)
    }

    pub fn bind(&mut self, gpu: &Gpu, props: vk::MemoryPropertyFlags) -> Result<()> {
        let granularity = gpu.limits.buffer_image_granularity;
        let (mut size, mut type_bits, mut offsets) = (0u64, !0u32, Vec::new());
        for (_, req) in &self.pending {
            size = align_up(size, req.alignment.max(granularity));
            offsets.push(size);
            size += req.size;
            type_bits &= req.memory_type_bits;
        }
        let type_index = gpu.memory_type(type_bits, props)?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(if self.addressable {
            vk::MemoryAllocateFlags::DEVICE_ADDRESS
        } else {
            vk::MemoryAllocateFlags::empty()
        });
        unsafe {
            self.memory = gpu.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(size.max(1))
                    .memory_type_index(type_index)
                    .push_next(&mut flags),
                None,
            )?;
            for ((res, _), offset) in self.pending.drain(..).zip(offsets) {
                match res {
                    Res::Buf(b) => gpu.device.bind_buffer_memory(b, self.memory, offset)?,
                    Res::Img(i) => {
                        let tex = &mut self.images[i];
                        gpu.device.bind_image_memory(tex.image, self.memory, offset)?;
                        tex.view = gpu.view(tex.image, tex.format, tex.mips)?;
                    }
                }
            }
            if props.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                self.ptr = gpu.device.map_memory(
                    self.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty(),
                )? as *mut u8;
            }
        }
        Ok(())
    }

    pub fn destroy(&self, gpu: &Gpu) {
        unsafe {
            for tex in &self.images {
                gpu.device.destroy_image_view(tex.view, None);
                gpu.device.destroy_image(tex.image, None);
            }
            for &buffer in &self.buffers {
                gpu.device.destroy_buffer(buffer, None);
            }
            if !self.ptr.is_null() {
                gpu.device.unmap_memory(self.memory);
            }
            gpu.device.free_memory(self.memory, None);
        }
    }
}

#[derive(Default)]
pub struct Arena {
    res:        Bundle,
    pub buffer: vk::Buffer,
    base:       u64,
    head:       Cell<u64>,
    end:        Cell<u64>,
}

impl Arena {
    fn new(gpu: &Gpu) -> Result<Self> {
        let mut res = Bundle::default();
        let buffer = res.buffer(
            gpu,
            ARENA_FRAME_SIZE * MAX_FRAMES as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        res.bind(gpu, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        let base = gpu.address(buffer);
        Ok(Self { res, buffer, base, head: Cell::new(0), end: Cell::new(0) })
    }

    pub fn address(&self, offset: u64) -> u64 {
        self.base + offset
    }

    pub(crate) fn begin(&self, frame: usize) {
        let base = frame as u64 * ARENA_FRAME_SIZE;
        self.head.set(base);
        self.end.set(base + ARENA_FRAME_SIZE);
    }

    pub fn alloc<T: Copy>(&self, count: usize) -> Option<(u64, *mut T)> {
        let size = (count * std::mem::size_of::<T>()) as u64;
        let offset = align_up(self.head.get(), ARENA_ALIGN.max(std::mem::align_of::<T>() as u64));
        if offset + size > self.end.get() {
            log::warn!("frame arena exhausted ({} bytes requested)", size);
            return None;
        }
        self.head.set(offset + size);
        Some((offset, unsafe { self.res.ptr.add(offset as usize) } as *mut T))
    }

    pub fn push<T: Copy>(&self, data: &[T]) -> Option<u64> {
        let (offset, ptr) = self.alloc::<T>(data.len())?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len()) };
        Some(offset)
    }
}

#[derive(Default)]
pub struct Uploader {
    data:    Vec<u8>,
    buffers: Vec<(u64, vk::Buffer, u64)>,
    images:  Vec<(u64, Tex)>,
}

impl Uploader {
    fn append(&mut self, bytes: &[u8]) -> u64 {
        self.data.resize(align_up(self.data.len() as u64, 16) as usize, 0);
        let offset = self.data.len() as u64;
        self.data.extend_from_slice(bytes);
        offset
    }

    pub fn buffer<T: Copy>(&mut self, data: &[T], dst: vk::Buffer) {
        let b = bytes(data);
        let offset = self.append(b);
        self.buffers.push((offset, dst, b.len() as u64));
    }

    pub fn image(&mut self, pixels: &[u8], tex: Tex) -> Result<()> {
        let expected = tex.width as usize * tex.height as usize * tex.bytes_per_pixel();
        if pixels.len() != expected {
            return Err(format!("image data is {} bytes, {}x{} needs {expected}", pixels.len(), tex.width, tex.height).into());
        }
        let offset = self.append(pixels);
        self.images.push((offset, tex));
        Ok(())
    }

    pub fn flush(self, gpu: &Gpu) -> Result<()> {
        if self.buffers.is_empty() && self.images.is_empty() {
            return Ok(());
        }
        let mut staging = Bundle::default();
        let src = staging.buffer(gpu, self.data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
        if let Err(e) = staging.bind(gpu, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT) {
            staging.destroy(gpu);
            return Err(e);
        }
        unsafe { std::ptr::copy_nonoverlapping(self.data.as_ptr(), staging.ptr, self.data.len()) };

        use vk::ImageLayout as L;
        let color = vk::ImageAspectFlags::COLOR;
        let copied = gpu.one_shot(|cmd| unsafe {
            let dev = &gpu.device;
            for &(offset, dst, size) in &self.buffers {
                dev.cmd_copy_buffer(cmd, src, dst, &[vk::BufferCopy { src_offset: offset, dst_offset: 0, size }]);
            }
            for &(offset, t) in &self.images {
                gpu.barrier(cmd, t.image, color, 0, t.mips, L::UNDEFINED, L::TRANSFER_DST_OPTIMAL);
                dev.cmd_copy_buffer_to_image(
                    cmd, src, t.image, L::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .image_subresource(layers(0))
                        .image_extent(vk::Extent3D { width: t.width, height: t.height, depth: 1 })],
                );
                let dim = |level: u32| vk::Offset3D {
                    x: (t.width >> level).max(1) as i32,
                    y: (t.height >> level).max(1) as i32,
                    z: 1,
                };
                for level in 1..t.mips {
                    gpu.barrier(cmd, t.image, color, level - 1, 1, L::TRANSFER_DST_OPTIMAL, L::TRANSFER_SRC_OPTIMAL);
                    dev.cmd_blit_image(
                        cmd, t.image, L::TRANSFER_SRC_OPTIMAL, t.image, L::TRANSFER_DST_OPTIMAL,
                        &[vk::ImageBlit {
                            src_subresource: layers(level - 1),
                            src_offsets: [vk::Offset3D::default(), dim(level - 1)],
                            dst_subresource: layers(level),
                            dst_offsets: [vk::Offset3D::default(), dim(level)],
                        }],
                        vk::Filter::LINEAR,
                    );
                    gpu.barrier(cmd, t.image, color, level - 1, 1, L::TRANSFER_SRC_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL);
                }
                gpu.barrier(cmd, t.image, color, t.mips - 1, 1, L::TRANSFER_DST_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL);
            }
        });
        staging.destroy(gpu);
        copied
    }
}
