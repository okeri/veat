use std::path::Path;

#[derive(Clone)]
pub struct Image {
    pub pixels: Vec<u8>,
    pub width:  u32,
    pub height: u32,
}

impl Image {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self::from_dynamic(image::open(path)?))
    }

    pub fn load(name: &str) -> Result<Self, Box<dyn std::error::Error>> {
        Self::from_memory(&crate::asset::read(name)?)
    }

    pub fn from_memory(bytes: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self::from_dynamic(image::load_from_memory(bytes)?))
    }

    pub(crate) fn from_dynamic(img: image::DynamicImage) -> Self {
        let img = img.into_rgba8();
        let (width, height) = img.dimensions();
        Self { pixels: img.into_raw(), width, height }
    }
}
