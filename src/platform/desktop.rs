use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::time::Instant;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, KeyCode, NamedKey, PhysicalKey},
    window::{Window, WindowId},
};

use crate::renderer::Renderer;
use crate::{Event, Scene};

impl crate::Key {
    fn from_physical(key: PhysicalKey) -> Option<Self> {
        use KeyCode as K;
        let PhysicalKey::Code(code) = key else { return None };
        const LETTERS: [(KeyCode, char); 26] = [
            (K::KeyA, 'a'), (K::KeyB, 'b'), (K::KeyC, 'c'), (K::KeyD, 'd'), (K::KeyE, 'e'), (K::KeyF, 'f'),
            (K::KeyG, 'g'), (K::KeyH, 'h'), (K::KeyI, 'i'), (K::KeyJ, 'j'), (K::KeyK, 'k'), (K::KeyL, 'l'),
            (K::KeyM, 'm'), (K::KeyN, 'n'), (K::KeyO, 'o'), (K::KeyP, 'p'), (K::KeyQ, 'q'), (K::KeyR, 'r'),
            (K::KeyS, 's'), (K::KeyT, 't'), (K::KeyU, 'u'), (K::KeyV, 'v'), (K::KeyW, 'w'), (K::KeyX, 'x'),
            (K::KeyY, 'y'), (K::KeyZ, 'z'),
        ];
        if let Some(&(_, c)) = LETTERS.iter().find(|(k, _)| *k == code) {
            return Some(crate::Key::Letter(c));
        }
        Some(match code {
            K::ArrowUp => crate::Key::Up,
            K::ArrowDown => crate::Key::Down,
            K::ArrowLeft => crate::Key::Left,
            K::ArrowRight => crate::Key::Right,
            K::Space => crate::Key::Space,
            K::Enter | K::NumpadEnter => crate::Key::Enter,
            K::ShiftLeft | K::ShiftRight => crate::Key::Shift,
            K::ControlLeft | K::ControlRight => crate::Key::Ctrl,
            K::Backspace => crate::Key::Backspace,
            _ => return None,
        })
    }
}

struct Runner<S: Scene> {
    window:        Option<Window>,
    renderer:      Option<Renderer>,
    scene:         S,
    mouse_pressed: bool,
    ctrl:          bool,
    cursor_pos:    (f32, f32),
    last_frame:    Instant,
    configured:    bool,
}

impl<S: Scene> Runner<S> {
    fn input(&mut self, event: Event) {
        match &self.renderer {
            Some(r) => r.input(&mut self.scene, event),
            None => self.scene.on_event(event),
        }
    }
}

impl<S: Scene + Send + 'static> ApplicationHandler for Runner<S> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let created = event_loop
            .create_window(Window::default_attributes().with_title("veat"))
            .map_err(crate::gpu::Error::from)
            .and_then(|window| {
                let size = window.inner_size();
                let display = window.display_handle()?.as_raw();
                let win = window.window_handle()?.as_raw();
                Ok((window, Renderer::new(display, win, size.width, size.height)?))
            });
        let (window, renderer) = match created {
            Ok(created) => created,
            Err(e) => {
                log::error!("window or surface creation failed: {e}");
                event_loop.exit();
                return;
            }
        };

        if let Err(e) = renderer.init_scene(&mut self.scene) {
            log::error!("scene init failed: {e}");
        }
        self.last_frame = Instant::now();
        self.renderer = Some(renderer);
        self.window = Some(window);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let drawable = self.window.is_some() && self.configured;
        event_loop.set_control_flow(if drawable { ControlFlow::Poll } else { ControlFlow::Wait });
        if !drawable {
            return;
        }
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        if let Some(r) = &mut self.renderer
            && let Err(e) = r.render_frame(&mut self.scene, dt)
        {
            log::error!("render failed: {e}");
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                if let Some(r) = self.renderer.take() {
                    self.scene.cleanup(&r.gpu);
                }
                event_loop.exit();
            }
            WindowEvent::RedrawRequested => {
                let size = self.window.as_ref().map(|w| w.inner_size()).unwrap_or_default();
                self.configured = size.width > 0 && size.height > 0;
            }
            WindowEvent::Resized(size) => {
                log::debug!("resized to {}x{}", size.width, size.height);
                self.configured = size.width > 0 && size.height > 0;
                if let Some(r) = &mut self.renderer {
                    match r.resize(size.width, size.height) {
                        Ok(()) => r.notify_resize(&mut self.scene),
                        Err(e) => log::error!("resize failed: {e}"),
                    }
                }
            }
            WindowEvent::Focused(focused) => {
                self.scene.on_event(if focused { Event::Resume } else { Event::Pause });
            }
            WindowEvent::KeyboardInput {
                event: winit::event::KeyEvent {
                    logical_key: Key::Named(NamedKey::Escape),
                    state: ElementState::Pressed,
                    ..
                },
                ..
            } => {
                self.scene.on_event(Event::Back);
            }
            WindowEvent::KeyboardInput {
                event: winit::event::KeyEvent { physical_key, state, repeat, text, .. },
                ..
            } => {
                let pressed = state == ElementState::Pressed;
                if let Some(key) = crate::Key::from_physical(physical_key)
                    && (!repeat || key == crate::Key::Backspace)
                {
                    self.scene.on_event(Event::Key(key, pressed));
                }
                if pressed && !self.ctrl {
                    for c in text.iter().flat_map(|t| t.chars()).filter(|c| !c.is_control()) {
                        self.scene.on_event(Event::Char(c));
                    }
                }
            }
            WindowEvent::ModifiersChanged(modifiers) => self.ctrl = modifiers.state().control_key(),
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                self.mouse_pressed = state == ElementState::Pressed;
                let (x, y) = self.cursor_pos;
                self.input(if self.mouse_pressed { Event::TouchDown(x, y) } else { Event::TouchUp(x, y) });
                self.input(if self.mouse_pressed { Event::PointerDown(0, x, y) } else { Event::PointerUp(0, x, y) });
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 0.1,
                };
                self.scene.on_event(Event::Scroll(lines));
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x as f32, position.y as f32);
                if self.mouse_pressed {
                    self.input(Event::Move(self.cursor_pos.0, self.cursor_pos.1));
                    self.input(Event::PointerMove(0, self.cursor_pos.0, self.cursor_pos.1));
                } else {
                    self.input(Event::Hover(self.cursor_pos.0, self.cursor_pos.1));
                }
            }
            _ => {}
        }
    }
}

pub fn run<S: Scene + Send + 'static>(scene: S) {
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop
        .run_app(&mut Runner {
            window: None,
            renderer: None,
            scene,
            mouse_pressed: false,
            ctrl: false,
            cursor_pos: (0.0, 0.0),
            last_frame: Instant::now(),
            configured: false,
        })
        .expect("event loop error");
}
