pub use kira;

use std::io::Cursor;

use kira::sound::FromFileError;
use kira::sound::static_sound::StaticSoundData;
use kira::sound::streaming::StreamingSoundData;
use kira::{AudioManager, AudioManagerSettings};

use crate::Result;

#[cfg(not(feature = "audio-pull"))]
pub type Backend = kira::DefaultBackend;
#[cfg(feature = "audio-pull")]
pub type Backend = pull::Pull;

pub type Manager = AudioManager<Backend>;

#[cfg(feature = "audio-pull")]
pub use pull::{RATE, pull};

#[cfg(feature = "audio-pull")]
mod pull {
    use std::sync::Mutex;

    use kira::backend::Renderer;

    pub const RATE: u32 = 48_000;

    static RENDERER: Mutex<Option<Renderer>> = Mutex::new(None);

    pub struct Pull;

    impl kira::backend::Backend for Pull {
        type Settings = ();
        type Error = std::convert::Infallible;

        fn setup(_: (), _: usize) -> Result<(Self, u32), Self::Error> {
            Ok((Pull, RATE))
        }

        fn start(&mut self, renderer: Renderer) -> Result<(), Self::Error> {
            *RENDERER.lock().unwrap_or_else(|e| e.into_inner()) = Some(renderer);
            Ok(())
        }
    }

    pub fn pull(out: &mut [f32]) {
        let mut renderer = RENDERER.lock().unwrap_or_else(|e| e.into_inner());
        match renderer.as_mut() {
            Some(r) => {
                r.on_start_processing();
                r.process(out, 2);
            }
            None => out.fill(0.0),
        }
    }
}

pub type Sound = StaticSoundData;

pub type Music = StreamingSoundData<FromFileError>;

pub fn open() -> Result<Manager> {
    Ok(Manager::new(AudioManagerSettings::default())?)
}

pub fn sound(name: &str) -> Result<Sound> {
    Ok(Sound::from_cursor(Cursor::new(crate::asset::read(name)?))?)
}

pub fn music(name: &str) -> Result<Music> {
    Ok(StreamingSoundData::from_cursor(Cursor::new(crate::asset::read(name)?))?)
}
