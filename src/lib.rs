pub use ash;
pub use glam;

macro_rules! spv {
    ($name:literal) => {
        $crate::pipeline::Shader {
            spv: include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")),
            #[cfg(feature = "vulkan11")]
            vk11: include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".vk11.spv")),
        }
    };
}

pub mod asset;
#[cfg(feature = "audio")]
pub mod audio;
pub mod effect;
pub mod gpu;
pub mod image;
pub mod light;
pub mod model;
pub mod pipeline;
pub mod sprite;
pub mod state_machine;
pub mod text;
mod platform;
#[cfg(feature = "vulkan11")]
mod vk11;
mod renderer;

use glam::{Mat4, Vec2, Vec3, Vec4};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

pub use effect::{Effect, EffectDesc};
pub use gpu::{Arena, Bundle, Gpu, Result, Tex, Uploader, WHITE_TEXTURE};

pub use platform::{data_dir, multicast};
pub use light::{Lights, SpotLight};
pub use pipeline::Shader;
pub use sprite::Sprite;
pub use text::{FontId, HorizontalAlign, Layout, Section, Text, TextRenderer, VerticalAlign};

#[derive(Clone, Copy, Debug)]
pub enum Event {
    Pause,
    Resume,
    Back,
    TouchDown(f32, f32),
    TouchUp(f32, f32),
    Move(f32, f32),
    PointerDown(u32, f32, f32),
    PointerMove(u32, f32, f32),
    PointerUp(u32, f32, f32),
    Scroll(f32),
    Key(Key, bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Letter(char),
    Up,
    Down,
    Left,
    Right,
    Space,
    Enter,
    Shift,
}

impl Event {
    pub fn map_position(self, f: impl FnOnce(f32, f32) -> (f32, f32)) -> Event {
        match self {
            Event::TouchDown(x, y) => { let (x, y) = f(x, y); Event::TouchDown(x, y) }
            Event::TouchUp(x, y)   => { let (x, y) = f(x, y); Event::TouchUp(x, y) }
            Event::Move(x, y)      => { let (x, y) = f(x, y); Event::Move(x, y) }
            Event::PointerDown(id, x, y) => { let (x, y) = f(x, y); Event::PointerDown(id, x, y) }
            Event::PointerMove(id, x, y) => { let (x, y) = f(x, y); Event::PointerMove(id, x, y) }
            Event::PointerUp(id, x, y)   => { let (x, y) = f(x, y); Event::PointerUp(id, x, y) }
            other => other,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    Cover,
    Fit,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Canvas {
    Native,
    Fixed { width: f32, height: f32, fill: Fill },
}

impl Canvas {
    pub const fn fixed(width: f32, height: f32) -> Self {
        Canvas::Fixed { width, height, fill: Fill::Cover }
    }

    pub fn resolve(self, extent: ash::vk::Extent2D) -> Viewport {
        let surface = Vec2::new(extent.width.max(1) as f32, extent.height.max(1) as f32);
        match self {
            Canvas::Native => Viewport { size: surface, scale: 1.0, offset: Vec2::ZERO },
            Canvas::Fixed { width, height, fill } => {
                let size = Vec2::new(width, height);
                let s = surface / size;
                let scale = match fill { Fill::Cover => s.max_element(), Fill::Fit => s.min_element() };
                Viewport { size, scale, offset: (surface - size * scale) * 0.5 }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub size:   Vec2,
    pub scale:  f32,
    pub offset: Vec2,
}

impl Viewport {
    pub fn to_canvas(&self, x: f32, y: f32) -> (f32, f32) {
        ((x - self.offset.x) / self.scale, (y - self.offset.y) / self.scale)
    }

    pub fn aspect(&self) -> f32 {
        self.size.x / self.size.y
    }

    pub fn ortho(&self) -> Mat4 {
        orthographic(self.size.x, self.size.y)
    }

    pub(crate) fn vk(&self) -> ash::vk::Viewport {
        ash::vk::Viewport {
            x: self.offset.x, y: self.offset.y,
            width: self.size.x * self.scale, height: self.size.y * self.scale,
            min_depth: 0.0, max_depth: 1.0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Frame {
    pub cmd:      ash::vk::CommandBuffer,
    pub extent:   ash::vk::Extent2D,
    pub viewport: Viewport,
}

impl Frame {
    pub fn size(&self) -> Vec2 {
        self.viewport.size
    }

    pub fn aspect(&self) -> f32 {
        self.viewport.aspect()
    }

    pub fn ortho(&self) -> Mat4 {
        self.viewport.ortho()
    }
}

pub fn perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y * 0.5).tan();
    Mat4::from_cols(
        Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, far / (far - near), 1.0),
        Vec4::new(0.0, 0.0, -far * near / (far - near), 0.0),
    )
}

pub fn orthographic(width: f32, height: f32) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(2.0 / width, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / height, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(-1.0, -1.0, 0.0, 1.0),
    )
}

pub fn look_at(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    let f = (center - eye).normalize();
    let r = f.cross(up).normalize();
    let d = f.cross(r);
    Mat4::from_cols(
        Vec4::new(r.x, d.x, f.x, 0.0),
        Vec4::new(r.y, d.y, f.y, 0.0),
        Vec4::new(r.z, d.z, f.z, 0.0),
        Vec4::new(-r.dot(eye), -d.dot(eye), -f.dot(eye), 1.0),
    )
}

pub trait Scene {
    fn init(&mut self, _gpu: &Gpu) -> Result<()> { Ok(()) }
    fn cleanup(&mut self, _gpu: &Gpu) {}
    fn update(&mut self, _dt: f32, _gpu: &Gpu, _text: &mut TextRenderer) {}
    fn render(&mut self, gpu: &Gpu, frame: Frame);
    fn shadows(&self) -> bool { false }
    fn render_shadows(&mut self, _gpu: &Gpu, _frame: Frame) {}
    fn on_event(&mut self, _event: Event) {}
    fn on_resize(&mut self, _w: u32, _h: u32) {}
    fn canvas(&self) -> Canvas { Canvas::Native }
}

#[cfg(all(feature = "desktop", not(feature = "android")))]
pub use platform::desktop::run;

#[cfg(feature = "android")]
pub use platform::android::run;

const MAX_FRAME_TIME: f32 = 0.1;

struct App {
    renderer: Option<renderer::Renderer>,
}

impl App {
    fn new() -> Self {
        Self { renderer: None }
    }

    fn init_surface(
        &mut self,
        display: RawDisplayHandle,
        window: RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<()> {
        self.renderer = Some(renderer::Renderer::new(display, window, width, height)?);
        Ok(())
    }

    #[cfg(feature = "android")]
    fn has_surface(&self) -> bool {
        self.renderer.as_ref().is_some_and(|r| r.has_surface())
    }

    #[cfg(feature = "android")]
    fn restore_surface(
        &mut self,
        scene: &mut dyn Scene,
        display: RawDisplayHandle,
        window: RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<()> {
        if let Some(r) = &mut self.renderer {
            match r.resume(display, window, width, height) {
                Ok(()) => {
                    self.notify_resize(scene);
                    return Ok(());
                }
                Err(e) => {
                    log::warn!("surface resume failed: {e}; rebuilding the device");
                    self.cleanup_scene(scene);
                    self.renderer = None;
                }
            }
        }
        self.init_surface(display, window, width, height)?;
        self.init_scene(scene)
    }

    #[cfg(feature = "android")]
    fn suspend_surface(&mut self) {
        if let Some(r) = &mut self.renderer {
            r.suspend();
        }
    }

    fn destroy_surface(&mut self) {
        self.renderer = None;
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        if let Some(r) = &mut self.renderer {
            r.resize(width, height)?;
        }
        Ok(())
    }

    fn init_scene(&self, scene: &mut dyn Scene) -> Result<()> {
        if let Some(r) = &self.renderer {
            scene.init(&r.gpu)?;
            r.gpu.save_pipeline_cache();
            self.notify_resize(scene);
        }
        Ok(())
    }

    fn notify_resize(&self, scene: &mut dyn Scene) {
        if let Some(r) = &self.renderer {
            let extent = r.extent();
            scene.on_resize(extent.width, extent.height);
        }
    }

    fn input(&self, scene: &mut dyn Scene, event: Event) {
        let event = match &self.renderer {
            Some(r) => {
                let vp = scene.canvas().resolve(r.extent());
                event.map_position(|x, y| vp.to_canvas(x, y))
            }
            None => event,
        };
        scene.on_event(event);
    }

    fn cleanup_scene(&self, scene: &mut dyn Scene) {
        if let Some(r) = &self.renderer {
            scene.cleanup(&r.gpu);
        }
    }

    fn render_frame(&mut self, scene: &mut dyn Scene, dt: f32) -> Result<()> {
        if let Some(r) = &mut self.renderer {
            r.render_frame(scene, dt.min(MAX_FRAME_TIME))?;
        }
        Ok(())
    }
}
