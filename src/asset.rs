use crate::gpu::Result;

static ROOT: std::sync::Mutex<Option<std::path::PathBuf>> = std::sync::Mutex::new(None);

pub fn set_root(dir: impl Into<std::path::PathBuf>) {
    *ROOT.lock().unwrap_or_else(|e| e.into_inner()) = Some(dir.into());
}

pub fn read(name: &str) -> Result<Vec<u8>> {
    #[cfg(feature = "android")]
    {
        crate::platform::android::Android::read_asset(name)
    }
    #[cfg(not(feature = "android"))]
    {
        let exe = std::env::current_exe().unwrap_or_default();
        let root = ROOT.lock().unwrap_or_else(|e| e.into_inner()).clone().into_iter()
            .chain(std::iter::once(std::path::PathBuf::from("assets")))
            .chain(exe.ancestors().skip(1).map(|dir| dir.join("assets")))
            .find(|dir| dir.is_dir())
            .ok_or_else(|| format!("asset {name}: no assets directory found"))?;
        Ok(std::fs::read(root.join(name)).map_err(|e| format!("asset {name}: {e}"))?)
    }
}
