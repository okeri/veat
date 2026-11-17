pub use kira;

use std::io::Cursor;

use kira::sound::FromFileError;
use kira::sound::static_sound::StaticSoundData;
use kira::sound::streaming::StreamingSoundData;
use kira::{AudioManager, AudioManagerSettings, DefaultBackend};

use crate::Result;

pub type Manager = AudioManager<DefaultBackend>;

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
