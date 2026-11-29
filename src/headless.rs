use ash::{Entry, vk};

use crate::gpu::{Bundle, Gpu, MAX_FRAMES, Result, SHADOW_SIZE};
use crate::device::{self, DEPTH_FORMAT, MAX_FRAME_TIME, Target};
use crate::{Event, Scene, text::TextRenderer};

pub const FORMAT: vk::Format = vk::Format::B8G8R8A8_SRGB;

pub struct Headless {
    extent:          vk::Extent2D,
    colors:          Vec<Bundle>,
    readback:        Vec<Bundle>,
    depth:           Bundle,
    depth_ready:     bool,
    command_buffers: Vec<vk::CommandBuffer>,
    in_flight:       Vec<vk::Fence>,
    filled:          [bool; MAX_FRAMES],
    frame:           usize,
    pixels:          Vec<u8>,
    #[cfg(feature = "vulkan11")]
    framebuffers:    Vec<vk::Framebuffer>,
    #[cfg(feature = "vulkan11")]
    shadow_framebuffer: vk::Framebuffer,
    pub text:        TextRenderer,
    pub gpu:         Gpu,
}

impl Headless {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let entry = unsafe { Entry::load()? };
        let instance = device::create_instance(&entry, &[])?;
        let (physical_device, queue_family, tier) = device::pick_physical_device(&instance, None)?;
        let device = tier.create_device(&instance, physical_device, queue_family, false)?;
        let gpu = Gpu::new(
            entry, instance, physical_device, device, queue_family, FORMAT, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, DEPTH_FORMAT, tier,
        )?;
        let text = TextRenderer::new(&gpu)?;
        let command_buffers = unsafe {
            gpu.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(gpu.command_pool)
                    .command_buffer_count(MAX_FRAMES as u32),
            )?
        };
        let in_flight = (0..MAX_FRAMES)
            .map(|_| unsafe {
                gpu.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut h = Self {
            extent: vk::Extent2D::default(),
            colors: Vec::new(),
            readback: Vec::new(),
            depth: Bundle::default(),
            depth_ready: false,
            command_buffers,
            in_flight,
            filled: [false; MAX_FRAMES],
            frame: 0,
            pixels: Vec::new(),
            #[cfg(feature = "vulkan11")]
            framebuffers: Vec::new(),
            #[cfg(feature = "vulkan11")]
            shadow_framebuffer: vk::Framebuffer::null(),
            text,
            gpu,
        };
        #[cfg(feature = "vulkan11")]
        if let Some(vk11) = &h.gpu.vk11 {
            let map = h.gpu.texture(h.gpu.shadow_map).ok_or("shadow map missing")?;
            let extent = vk::Extent2D { width: SHADOW_SIZE, height: SHADOW_SIZE };
            h.shadow_framebuffer = crate::vk11::Vk11::framebuffer(&h.gpu.device, vk11.shadow_pass, &[map.view], extent)?;
        }
        h.create_targets(width, height)?;
        Ok(h)
    }

    pub fn width(&self) -> u32 {
        self.extent.width
    }

    pub fn height(&self) -> u32 {
        self.extent.height
    }

    pub fn init_scene(&self, scene: &mut dyn Scene) -> Result<()> {
        scene.init(&self.gpu)?;
        self.gpu.save_pipeline_cache();
        scene.on_resize(self.extent.width, self.extent.height);
        Ok(())
    }

    pub fn input(&self, scene: &mut dyn Scene, event: Event) {
        let vp = scene.canvas().resolve(self.extent);
        scene.on_event(event.map_position(|x, y| vp.to_canvas(x, y)));
    }

    pub fn resize(&mut self, scene: &mut dyn Scene, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 || (width == self.extent.width && height == self.extent.height) {
            return Ok(());
        }
        unsafe { self.gpu.device.device_wait_idle()? };
        self.destroy_targets();
        self.create_targets(width, height)?;
        scene.on_resize(width, height);
        Ok(())
    }

    pub fn frame(&mut self, scene: &mut dyn Scene, dt: f32) -> Result<&[u8]> {
        let f = self.frame;
        unsafe { self.gpu.device.wait_for_fences(&[self.in_flight[f]], true, u64::MAX)? };
        if self.filled[f] {
            let src = self.readback[f].ptr;
            let len = self.pixels.len();
            unsafe { std::ptr::copy_nonoverlapping(src, self.pixels.as_mut_ptr(), len) };
        }
        self.gpu.begin_frame(f);
        scene.update(dt.min(MAX_FRAME_TIME), &self.gpu, &mut self.text);
        let cmd = self.command_buffers[f];
        unsafe { self.gpu.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())? };
        self.record(cmd, f, scene)?;
        unsafe {
            self.gpu.device.reset_fences(&[self.in_flight[f]])?;
            let cmds = [cmd];
            self.gpu.device.queue_submit(self.gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.in_flight[f])?;
        }
        self.filled[f] = true;
        self.frame = (f + 1) % MAX_FRAMES;
        Ok(&self.pixels)
    }

    fn record(&mut self, cmd: vk::CommandBuffer, f: usize, scene: &mut dyn Scene) -> Result<()> {
        use vk::ImageLayout as L;
        let dev = &self.gpu.device;
        unsafe { dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())? };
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
            device::pass(&self.gpu, cmd, crate::Canvas::Native.resolve(extent), &target, |gpu, frame| scene.render_shadows(gpu, frame));
        }
        let color = self.colors[f].images[0];
        let target = Target {
            extent: self.extent,
            color: Some((color.image, color.view)),
            depth: self.depth.images[0],
            depth_layout: if self.depth_ready { L::DEPTH_ATTACHMENT_OPTIMAL } else { L::UNDEFINED },
            sampled: false,
            #[cfg(feature = "vulkan11")]
            vk11: self.gpu.vk11.as_ref().map(|v| (v.render_pass, self.framebuffers[f])),
        };
        self.depth_ready = true;
        let text = &self.text;
        device::pass(&self.gpu, cmd, scene.canvas().resolve(self.extent), &target, |gpu, frame| {
            scene.render(gpu, frame);
            text.draw(gpu, frame);
        });
        let region = vk::BufferImageCopy::default()
            .image_subresource(crate::gpu::layers(0))
            .image_extent(vk::Extent3D { width: self.extent.width, height: self.extent.height, depth: 1 });
        let to_host = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.readback[f].buffers[0])
            .size(vk::WHOLE_SIZE);
        unsafe {
            dev.cmd_copy_image_to_buffer(cmd, color.image, L::TRANSFER_SRC_OPTIMAL, self.readback[f].buffers[0], &[region]);
            dev.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(),
                &[], &[to_host], &[],
            );
            dev.end_command_buffer(cmd)?;
        }
        Ok(())
    }

    fn create_targets(&mut self, width: u32, height: u32) -> Result<()> {
        let gpu = &self.gpu;
        self.extent = vk::Extent2D { width, height };
        self.depth_ready = false;
        self.filled = [false; MAX_FRAMES];
        self.pixels = vec![0; (width * height * 4) as usize];
        for _ in 0..MAX_FRAMES {
            let mut color = Bundle::default();
            color.image(gpu, width, height, FORMAT, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC, false)?;
            color.bind(gpu, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            self.colors.push(color);
            let mut readback = Bundle::default();
            readback.buffer(gpu, self.pixels.len() as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
            let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            readback
                .bind(gpu, visible | vk::MemoryPropertyFlags::HOST_CACHED)
                .or_else(|_| readback.bind(gpu, visible))?;
            self.readback.push(readback);
        }
        let mut depth = Bundle::default();
        depth.image(gpu, width, height, DEPTH_FORMAT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, false)?;
        depth.bind(gpu, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        #[cfg(feature = "vulkan11")]
        if let Some(vk11) = &gpu.vk11 {
            self.framebuffers = self
                .colors
                .iter()
                .map(|c| crate::vk11::Vk11::framebuffer(&gpu.device, vk11.render_pass, &[c.images[0].view, depth.images[0].view], self.extent))
                .collect::<Result<_>>()?;
        }
        self.depth = depth;
        Ok(())
    }

    fn destroy_targets(&mut self) {
        #[cfg(feature = "vulkan11")]
        for fb in self.framebuffers.drain(..) {
            unsafe { self.gpu.device.destroy_framebuffer(fb, None) };
        }
        for b in self.colors.drain(..).chain(self.readback.drain(..)) {
            b.destroy(&self.gpu);
        }
        self.depth.destroy(&self.gpu);
        self.depth = Bundle::default();
    }
}

impl Drop for Headless {
    fn drop(&mut self) {
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            for &f in &self.in_flight {
                self.gpu.device.destroy_fence(f, None);
            }
            self.destroy_targets();
            #[cfg(feature = "vulkan11")]
            self.gpu.device.destroy_framebuffer(self.shadow_framebuffer, None);
            self.text.destroy(&self.gpu);
        }
    }
}
