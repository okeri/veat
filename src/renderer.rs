use ash::{Entry, vk};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::device::{DEPTH_FORMAT, MAX_FRAME_TIME, Target};
use crate::gpu::{Bundle, Gpu, MAX_FRAMES, Result, SHADOW_SIZE, Tier};
use crate::{Event, Scene, text::TextRenderer};

pub struct Renderer {
    surface_loader:   ash::khr::surface::Instance,
    surface:          vk::SurfaceKHR,
    surface_format:   vk::SurfaceFormatKHR,
    swapchain_loader: ash::khr::swapchain::Device,
    swapchain:        vk::SwapchainKHR,
    images:           Vec<vk::Image>,
    views:            Vec<vk::ImageView>,
    extent:           vk::Extent2D,
    depth:            Bundle,
    command_buffers:  Vec<vk::CommandBuffer>,
    image_available:  Vec<vk::Semaphore>,
    render_finished:  Vec<vk::Semaphore>,
    in_flight:        Vec<vk::Fence>,
    frame:            usize,
    depth_ready:      bool,
    fallback:         (u32, u32),
    display:          RawDisplayHandle,
    window:           RawWindowHandle,
    #[cfg(feature = "vulkan11")]
    framebuffers:     Vec<vk::Framebuffer>,
    #[cfg(feature = "vulkan11")]
    shadow_framebuffer: vk::Framebuffer,
    pub text:         TextRenderer,
    pub gpu:          Gpu,
}

impl Renderer {
    pub fn new(display: RawDisplayHandle, window: RawWindowHandle, width: u32, height: u32) -> Result<Self> {
        let entry = unsafe { Entry::load()? };
        let instance = crate::device::create_instance(&entry, ash_window::enumerate_required_extensions(display)?)?;
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let surface = unsafe { ash_window::create_surface(&entry, &instance, display, window, None)? };
        let (physical_device, queue_family, tier) = crate::device::pick_physical_device(&instance, Some((&surface_loader, surface)))?;
        let surface_format = Self::choose_format(&surface_loader, physical_device, surface)?;
        if tier != Tier::Vk13 {
            log::info!("no Vulkan 1.3 device; using the Vulkan 1.1 path");
        }
        let device = tier.create_device(&instance, physical_device, queue_family, true)?;
        let gpu = Gpu::new(
            entry, instance, physical_device, device, queue_family, surface_format.format, vk::ImageLayout::PRESENT_SRC_KHR, DEPTH_FORMAT, tier,
        )?;
        let swapchain_loader = ash::khr::swapchain::Device::new(&gpu.instance, &gpu.device);
        let text = TextRenderer::new(&gpu)?;

        let command_buffers = unsafe {
            gpu.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(gpu.command_pool)
                    .command_buffer_count(MAX_FRAMES as u32),
            )?
        };
        let mut image_available = Vec::new();
        let mut in_flight = Vec::new();
        for _ in 0..MAX_FRAMES {
            unsafe {
                image_available.push(gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?);
                in_flight.push(gpu.device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None,
                )?);
            }
        }

        let mut r = Self {
            surface_loader, surface, surface_format, swapchain_loader,
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(), views: Vec::new(), extent: vk::Extent2D::default(),
            depth: Bundle::default(), command_buffers, image_available,
            render_finished: Vec::new(), in_flight, frame: 0, depth_ready: false,
            fallback: (width, height), display, window,
            #[cfg(feature = "vulkan11")]
            framebuffers: Vec::new(),
            #[cfg(feature = "vulkan11")]
            shadow_framebuffer: vk::Framebuffer::null(),
            text, gpu,
        };
        #[cfg(feature = "vulkan11")]
        if let Some(vk11) = &r.gpu.vk11 {
            let map = r.gpu.texture(r.gpu.shadow_map).ok_or("shadow map missing")?;
            let extent = vk::Extent2D { width: SHADOW_SIZE, height: SHADOW_SIZE };
            r.shadow_framebuffer = crate::vk11::Vk11::framebuffer(&r.gpu.device, vk11.shadow_pass, &[map.view], extent)?;
        }
        r.create_swapchain()?;
        Ok(r)
    }

    pub fn init_scene(&self, scene: &mut dyn Scene) -> Result<()> {
        scene.init(&self.gpu)?;
        self.gpu.save_pipeline_cache();
        self.notify_resize(scene);
        Ok(())
    }

    pub fn notify_resize(&self, scene: &mut dyn Scene) {
        scene.on_resize(self.extent.width, self.extent.height);
    }

    pub fn input(&self, scene: &mut dyn Scene, event: Event) {
        let vp = scene.canvas().resolve(self.extent);
        scene.on_event(event.map_position(|x, y| vp.to_canvas(x, y)));
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        self.fallback = (width, height);
        self.recreate_swapchain()
    }

    pub fn render_frame(&mut self, scene: &mut dyn Scene, dt: f32) -> Result<()> {
        if self.swapchain == vk::SwapchainKHR::null() {
            return Ok(());
        }
        let f = self.frame;
        unsafe { self.gpu.device.wait_for_fences(&[self.in_flight[f]], true, u64::MAX)? };

        const ACQUIRE_TIMEOUT: u64 = 500_000_000;
        let (idx, mut stale) = match unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain, ACQUIRE_TIMEOUT, self.image_available[f], vk::Fence::null(),
            )
        } {
            Ok((idx, suboptimal)) => (idx as usize, suboptimal),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return self.recreate_swapchain(),
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => return self.recreate_surface(),
            Err(vk::Result::TIMEOUT) | Err(vk::Result::NOT_READY) => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        self.gpu.begin_frame(f);
        scene.update(dt.min(MAX_FRAME_TIME), &self.gpu, &mut self.text);

        let cmd = self.command_buffers[f];
        let submitted = unsafe { self.gpu.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()) }
            .map_err(Into::into)
            .and_then(|_| self.record(cmd, idx, scene))
            .and_then(|_| self.submit(cmd, f, idx));
        if let Err(e) = submitted {
            self.reset_sync(f)?;
            self.recreate_swapchain()?;
            return Err(e);
        }

        let present_result = unsafe {
            let signal = [self.render_finished[idx]];
            let swapchains = [self.swapchain];
            let indices = [idx as u32];
            self.swapchain_loader.queue_present(
                self.gpu.queue,
                &vk::PresentInfoKHR::default()
                    .wait_semaphores(&signal)
                    .swapchains(&swapchains)
                    .image_indices(&indices),
            )
        };
        self.frame = (f + 1) % MAX_FRAMES;
        let outdated = match present_result {
            Ok(suboptimal) => {
                stale |= suboptimal;
                false
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => true,
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => return self.recreate_surface(),
            Err(e) => return Err(e.into()),
        };
        if outdated || (stale && self.surface_resized()) { self.recreate_swapchain() } else { Ok(()) }
    }

    fn recreate_surface(&mut self) -> Result<()> {
        log::warn!("surface lost; recreating");
        self.suspend();
        self.resume(self.display, self.window, self.fallback.0, self.fallback.1)
    }

    pub fn suspend(&mut self) {
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            self.destroy_swapchain();
            self.surface_loader.destroy_surface(self.surface, None);
        }
        self.surface = vk::SurfaceKHR::null();
    }

    pub fn resume(&mut self, display: RawDisplayHandle, window: RawWindowHandle, width: u32, height: u32) -> Result<()> {
        if self.surface != vk::SurfaceKHR::null() {
            self.suspend();
        }
        self.display = display;
        self.window = window;
        self.fallback = (width, height);
        self.surface = unsafe { ash_window::create_surface(&self.gpu.entry, &self.gpu.instance, display, window, None)? };
        let supported = unsafe {
            self.surface_loader.get_physical_device_surface_support(self.gpu.physical_device, self.gpu.queue_family, self.surface)?
        };
        if !supported {
            return Err("device cannot present to the new surface".into());
        }
        let format = Self::choose_format(&self.surface_loader, self.gpu.physical_device, self.surface)?;
        if format.format != self.surface_format.format || format.color_space != self.surface_format.color_space {
            return Err("surface format changed".into());
        }
        self.create_swapchain()
    }

    #[cfg(feature = "android")]
    pub fn has_surface(&self) -> bool {
        self.surface != vk::SurfaceKHR::null()
    }

    fn surface_resized(&self) -> bool {
        let caps = unsafe {
            self.surface_loader.get_physical_device_surface_capabilities(self.gpu.physical_device, self.surface)
        };
        match caps {
            Ok(caps) => {
                let current = caps.current_extent;
                current.width != u32::MAX && (current.width != self.extent.width || current.height != self.extent.height)
            }
            Err(_) => true,
        }
    }

    fn submit(&self, cmd: vk::CommandBuffer, f: usize, idx: usize) -> Result<()> {
        let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let wait = [self.image_available[f]];
        let signal = [self.render_finished[idx]];
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&cmds)
            .signal_semaphores(&signal);
        unsafe {
            self.gpu.device.reset_fences(&[self.in_flight[f]])?;
            self.gpu.device.queue_submit(self.gpu.queue, &[submit], self.in_flight[f])?;
        }
        Ok(())
    }

    fn reset_sync(&mut self, f: usize) -> Result<()> {
        let dev = &self.gpu.device;
        unsafe {
            dev.device_wait_idle()?;
            dev.destroy_fence(self.in_flight[f], None);
            dev.destroy_semaphore(self.image_available[f], None);
            self.in_flight[f] = dev.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None,
            )?;
            self.image_available[f] = dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
        }
        Ok(())
    }

    fn record(&mut self, cmd: vk::CommandBuffer, idx: usize, scene: &mut dyn Scene) -> Result<()> {
        use vk::ImageLayout as L;
        unsafe { self.gpu.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())? };
        self.text.prepare(&self.gpu, cmd);
        if scene.shadows()
            && let Some(map) = self.gpu.texture(self.gpu.shadow_map)
        {
            let extent = vk::Extent2D { width: SHADOW_SIZE, height: SHADOW_SIZE };
            let target = Target {
                extent,
                color: None,
                depth: map,
                depth_layout: L::SHADER_READ_ONLY_OPTIMAL,
                sampled: true,
                #[cfg(feature = "vulkan11")]
                vk11: self.gpu.vk11.as_ref().map(|v| (v.shadow_pass, self.shadow_framebuffer)),
            };
            crate::device::pass(&self.gpu, cmd, crate::Canvas::Native.resolve(extent), &target, |gpu, frame| scene.render_shadows(gpu, frame));
        }
        let target = Target {
            extent: self.extent,
            color: Some((self.images[idx], self.views[idx])),
            depth: self.depth.images[0],
            depth_layout: if self.depth_ready { L::DEPTH_ATTACHMENT_OPTIMAL } else { L::UNDEFINED },
            sampled: false,
            #[cfg(feature = "vulkan11")]
            vk11: self.gpu.vk11.as_ref().map(|v| (v.render_pass, self.framebuffers[idx])),
        };
        self.depth_ready = true;
        crate::device::pass(&self.gpu, cmd, scene.canvas().resolve(self.extent), &target, |gpu, frame| {
            scene.render(gpu, frame);
            self.text.draw(gpu, frame);
        });
        unsafe { self.gpu.device.end_command_buffer(cmd)? };
        Ok(())
    }

    fn create_swapchain(&mut self) -> Result<()> {
        let gpu = &self.gpu;
        let caps = unsafe {
            self.surface_loader.get_physical_device_surface_capabilities(gpu.physical_device, self.surface)?
        };
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: self.fallback.0.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: self.fallback.1.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        log::debug!("swapchain {}x{}", extent.width, extent.height);
        self.extent = extent;
        self.depth_ready = false;
        if extent.width == 0 || extent.height == 0 {
            return Ok(());
        }
        let mut image_count = caps.min_image_count + 1;
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }
        use vk::CompositeAlphaFlagsKHR as Alpha;
        let composite = [Alpha::OPAQUE, Alpha::INHERIT, Alpha::PRE_MULTIPLIED, Alpha::POST_MULTIPLIED]
            .into_iter()
            .find(|&a| caps.supported_composite_alpha.contains(a))
            .unwrap_or(Alpha::OPAQUE);
        let transform = if caps.supported_transforms.contains(vk::SurfaceTransformFlagsKHR::IDENTITY) {
            vk::SurfaceTransformFlagsKHR::IDENTITY
        } else {
            caps.current_transform
        };
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(self.surface_format.format)
            .image_color_space(self.surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(transform)
            .composite_alpha(composite)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true);
        self.swapchain = unsafe { self.swapchain_loader.create_swapchain(&info, None)? };
        self.images = unsafe { self.swapchain_loader.get_swapchain_images(self.swapchain)? };
        self.views = self
            .images
            .iter()
            .map(|&image| gpu.view(image, self.surface_format.format, 1))
            .collect::<Result<_>>()?;
        while self.render_finished.len() < self.images.len() {
            self.render_finished.push(unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? });
        }
        let mut depth = Bundle::default();
        depth.image(gpu, extent.width, extent.height, DEPTH_FORMAT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, false)?;
        depth.bind(gpu, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        #[cfg(feature = "vulkan11")]
        if let Some(vk11) = &gpu.vk11 {
            self.framebuffers = self
                .views
                .iter()
                .map(|&view| crate::vk11::Vk11::framebuffer(&gpu.device, vk11.render_pass, &[view, depth.images[0].view], extent))
                .collect::<Result<_>>()?;
        }
        self.depth = depth;
        Ok(())
    }

    fn destroy_swapchain(&mut self) {
        unsafe {
            #[cfg(feature = "vulkan11")]
            for fb in self.framebuffers.drain(..) {
                self.gpu.device.destroy_framebuffer(fb, None);
            }
            self.depth.destroy(&self.gpu);
            for &v in &self.views {
                self.gpu.device.destroy_image_view(v, None);
            }
            self.swapchain_loader.destroy_swapchain(self.swapchain, None);
        }
        self.depth = Bundle::default();
        self.swapchain = vk::SwapchainKHR::null();
        self.views.clear();
        self.images.clear();
    }

    fn recreate_swapchain(&mut self) -> Result<()> {
        unsafe { self.gpu.device.device_wait_idle()? };
        self.destroy_swapchain();
        self.create_swapchain()
    }

    fn choose_format(
        surface_loader: &ash::khr::surface::Instance,
        device: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
    ) -> Result<vk::SurfaceFormatKHR> {
        let formats = unsafe { surface_loader.get_physical_device_surface_formats(device, surface)? };
        let pick = |want: vk::Format| {
            formats
                .iter()
                .copied()
                .find(|f| f.format == want && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
        };
        let chosen = pick(vk::Format::B8G8R8A8_SRGB)
            .or_else(|| pick(vk::Format::R8G8B8A8_SRGB))
            .or(formats.first().copied())
            .ok_or("surface has no formats")?;
        if !matches!(chosen.format, vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB) {
            log::warn!("no sRGB surface format; colors will be off ({:?})", chosen.format);
        }
        Ok(chosen)
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            for &s in self.image_available.iter().chain(&self.render_finished) {
                self.gpu.device.destroy_semaphore(s, None);
            }
            for &f in &self.in_flight {
                self.gpu.device.destroy_fence(f, None);
            }
            self.destroy_swapchain();
            #[cfg(feature = "vulkan11")]
            self.gpu.device.destroy_framebuffer(self.shadow_framebuffer, None);
            self.text.destroy(&self.gpu);
            self.surface_loader.destroy_surface(self.surface, None);
        }
    }
}

