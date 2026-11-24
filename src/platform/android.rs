use android_activity::{AndroidApp, InputStatus, MainEvent, PollEvent, WindowManagerFlags};
use android_activity::input::{InputEvent, KeyAction, Keycode, MotionAction};
use raw_window_handle::{AndroidDisplayHandle, HasWindowHandle, RawDisplayHandle};
use std::sync::Mutex;

use super::android_wifi::MulticastLock;
use crate::{App, Event, Scene};

static ANDROID_APP: Mutex<Option<AndroidApp>> = Mutex::new(None);
static SUSPENDED: Mutex<Option<Box<dyn Scene + Send>>> = Mutex::new(None);
static MULTICAST: Mutex<(usize, Option<MulticastLock>)> = Mutex::new((0, None));

unsafe extern "Rust" {
    fn main();
}

#[unsafe(no_mangle)]
pub fn android_main(app: AndroidApp) {
    *ANDROID_APP.lock().unwrap() = Some(app);
    let suspended = SUSPENDED.lock().unwrap().take();
    match suspended {
        Some(scene) => Android::run_loop(scene),
        None => unsafe { main() },
    }
}

pub fn run<S: Scene + Send + 'static>(scene: S) {
    Android::run_loop(Box::new(scene))
}

pub(crate) struct Android;

impl Android {
    fn app() -> Option<AndroidApp> {
        ANDROID_APP.lock().unwrap().clone()
    }

    pub(crate) fn data_path() -> Option<std::path::PathBuf> {
        Self::app()?.internal_data_path()
    }

    pub(crate) fn multicast(enable: bool) {
        let Some(app) = Self::app() else { return };
        let mut wanted = MULTICAST.lock().unwrap();
        if enable {
            wanted.0 += 1;
            if wanted.1.is_none() {
                match MulticastLock::acquire(app.vm_as_ptr(), app.activity_as_ptr()) {
                    Ok(lock) => wanted.1 = Some(lock),
                    Err(e) => log::warn!("multicast lock: {e}"),
                }
            }
        } else {
            wanted.0 = wanted.0.saturating_sub(1);
            if wanted.0 == 0
                && let Some(lock) = wanted.1.take()
                && let Err(e) = lock.release(app.vm_as_ptr())
            {
                log::warn!("multicast unlock: {e}");
            }
        }
    }

    pub(crate) fn read_asset(name: &str) -> crate::Result<Vec<u8>> {
        let app = Self::app().ok_or("read_asset called before android_main")?;
        let cname = std::ffi::CString::new(name)?;
        let mut asset = app.asset_manager().open(&cname).ok_or_else(|| format!("asset not found: {name}"))?;
        let mut data = Vec::new();
        std::io::Read::read_to_end(&mut asset, &mut data)?;
        Ok(data)
    }

    fn run_loop(mut scene: Box<dyn Scene + Send>) {
        let app = Self::app().expect("run must be called from android_main");
        app.set_window_flags(WindowManagerFlags::FULLSCREEN, WindowManagerFlags::empty());
        let mut renderer = App::new();
        let mut quit       = false;
        let mut paused     = false;
        let mut last_frame = std::time::Instant::now();
        let mut primary: Option<i32> = None;

        while !quit {
            let mut init_window  = false;
            let mut term_window  = false;
            let mut resize_flag  = false;
            let mut scene_events: Vec<Event> = Vec::new();

            let timeout = (renderer.has_surface() && !paused).then_some(std::time::Duration::ZERO);
            app.poll_events(timeout, |event| {
                if let PollEvent::Main(me) = event {
                    match me {
                        MainEvent::InitWindow { .. }    => init_window = true,
                        MainEvent::TerminateWindow { .. }=> term_window = true,
                        MainEvent::WindowResized { .. } => resize_flag = true,
                        MainEvent::Pause                => scene_events.push(Event::Pause),
                        MainEvent::Resume { .. }        => scene_events.push(Event::Resume),
                        MainEvent::Destroy              => quit = true,
                        _ => {}
                    }
                }
            });

            if init_window {
                if let Some(window) = app.native_window() {
                    let display = RawDisplayHandle::Android(AndroidDisplayHandle::new());
                    let win = window.window_handle().expect("window handle").as_raw();
                    match renderer.restore_surface(&mut *scene, display, win, window.width() as u32, window.height() as u32) {
                        Ok(()) => last_frame = std::time::Instant::now(),
                        Err(e) => log::error!("surface init failed: {e}"),
                    }
                }
            }

            if term_window {
                renderer.suspend_surface();
            }

            if resize_flag {
                if let Some(window) = app.native_window() {
                    let w = window.width() as u32;
                    let h = window.height() as u32;
                    match renderer.resize(w, h) {
                        Ok(()) => renderer.notify_resize(&mut *scene),
                        Err(e) => log::error!("resize failed: {e}"),
                    }
                }
            }

            for ev in &scene_events {
                match ev {
                    Event::Pause => paused = true,
                    Event::Resume => {
                        paused = false;
                        last_frame = std::time::Instant::now();
                    }
                    _ => {}
                }
                scene.on_event(*ev);
            }

            if let Ok(mut iter) = app.input_events_iter() {
                loop {
                    let has_more = iter.next(|event| match event {
                        InputEvent::MotionEvent(me) => {
                            let at = |i: usize| {
                                let p = me.pointer_at_index(i);
                                (p.pointer_id(), p.x(), p.y())
                            };
                            let mut events = Vec::new();
                            match me.action() {
                                MotionAction::Down | MotionAction::PointerDown => {
                                    let (id, x, y) = at(me.pointer_index());
                                    events.push(Event::PointerDown(id as u32, x, y));
                                    if primary.is_none() {
                                        primary = Some(id);
                                        events.push(Event::TouchDown(x, y));
                                    }
                                }
                                MotionAction::Up | MotionAction::PointerUp => {
                                    let (id, x, y) = at(me.pointer_index());
                                    events.push(Event::PointerUp(id as u32, x, y));
                                    if primary == Some(id) {
                                        primary = None;
                                        events.push(Event::TouchUp(x, y));
                                    }
                                }
                                MotionAction::Cancel => {
                                    for i in 0..me.pointer_count() {
                                        let (id, x, y) = at(i);
                                        events.push(Event::PointerUp(id as u32, x, y));
                                        if primary == Some(id) {
                                            events.push(Event::TouchUp(x, y));
                                        }
                                    }
                                    primary = None;
                                }
                                MotionAction::Move => {
                                    for i in 0..me.pointer_count() {
                                        let (id, x, y) = at(i);
                                        events.push(Event::PointerMove(id as u32, x, y));
                                        if primary == Some(id) {
                                            events.push(Event::Move(x, y));
                                        }
                                    }
                                }
                                _ => return InputStatus::Unhandled,
                            }
                            for event in events {
                                renderer.input(&mut *scene, event);
                            }
                            InputStatus::Handled
                        }
                        InputEvent::KeyEvent(ke) => {
                            if ke.key_code() == Keycode::Back && ke.action() == KeyAction::Up {
                                scene.on_event(Event::Back);
                                InputStatus::Handled
                            } else {
                                InputStatus::Unhandled
                            }
                        }
                        _ => InputStatus::Unhandled,
                    });
                    if !has_more {
                        break;
                    }
                }
            }

            if !quit && !paused {
                let now = std::time::Instant::now();
                let dt = now.duration_since(last_frame).as_secs_f32();
                last_frame = now;
                if let Err(e) = renderer.render_frame(&mut *scene, dt) {
                    log::error!("render failed: {e}");
                }
            }
        }

        renderer.cleanup_scene(&mut *scene);
        renderer.destroy_surface();
        *SUSPENDED.lock().unwrap() = Some(scene);
    }
}
