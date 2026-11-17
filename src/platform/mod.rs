#[cfg(all(feature = "desktop", not(feature = "android")))]
pub mod desktop;

#[cfg(feature = "android")]
pub mod android;
#[cfg(feature = "android")]
mod android_wifi;

pub fn multicast(enable: bool) {
    #[cfg(feature = "android")]
    android::Android::multicast(enable);
    #[cfg(not(feature = "android"))]
    let _ = enable;
}

pub fn data_dir() -> Option<std::path::PathBuf> {
    #[cfg(feature = "android")]
    let dir = android::Android::data_path();
    #[cfg(not(feature = "android"))]
    let dir = {
        let program = std::env::current_exe().ok()?.file_stem()?.to_string_lossy().into_owned();
        std::env::var_os("XDG_DATA_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local/share")))
            .map(|p| p.join(program))
    };
    let dir = dir?;
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}
