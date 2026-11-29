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

static PROGRAM: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

pub fn set_program(name: &str) {
    *PROGRAM.lock().unwrap_or_else(|e| e.into_inner()) = Some(name.to_string());
}

#[cfg(not(feature = "android"))]
fn user_dir(var: &str, fallback: &str) -> Option<std::path::PathBuf> {
    let program = match PROGRAM.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        Some(name) => name,
        None => std::env::current_exe().ok()?.file_stem()?.to_string_lossy().into_owned(),
    };
    std::env::var_os(var)
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(fallback)))
        .map(|p| p.join(program))
}

pub(crate) fn cache_dir() -> Option<std::path::PathBuf> {
    #[cfg(feature = "android")]
    return android::Android::data_path();
    #[cfg(not(feature = "android"))]
    user_dir("XDG_CACHE_HOME", ".cache")
}

pub fn data_dir() -> Option<std::path::PathBuf> {
    #[cfg(feature = "android")]
    let dir = android::Android::data_path()?;
    #[cfg(not(feature = "android"))]
    let dir = user_dir("XDG_DATA_HOME", ".local/share")?;
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}
