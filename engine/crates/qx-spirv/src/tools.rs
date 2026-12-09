//! Tool lookup shared by the kernel build and the reflection fixtures.

use std::path::{Path, PathBuf};

/// Find a Vulkan SDK tool using an explicit override, the SDK, or the workspace tools.
pub fn find(env_var: &str, name: &str, crate_dir: &Path) -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os(env_var) {
        return Ok(path.into());
    }

    let exe = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
        let candidate = PathBuf::from(sdk).join("Bin").join(&exe);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    let vendored = crate_dir.join("../../../tools/VulkanSDK/Bin").join(exe);
    if vendored.is_file() {
        return Ok(vendored);
    }
    Err(format!(
        "could not find {name}; set {env_var} or VULKAN_SDK (also checked {})",
        vendored.display()
    ))
}
