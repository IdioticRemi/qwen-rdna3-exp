//! System-wide dedicated-VRAM accounting (the WDDM spill cliff, see repo `AGENTS.md` §2).
//!
//! `VK_EXT_memory_budget` reports only this process. To avoid silently spilling to shared memory
//! (decode collapses ~5x), the engine also reads the Windows PDH counter
//! `\GPU Adapter Memory(*)\Dedicated Usage` (all processes, same source as
//! `scripts/vram_bench.py`) and caps itself at [`wddm_ceiling`] minus what others hold.

use std::process::Command;

/// Practical WDDM dedicated-VRAM ceiling on the RX 7900 XTX (~23.1 GiB), overridable with
/// `QX_VRAM_CEILING_MIB`.
pub fn wddm_ceiling() -> u64 {
    std::env::var("QX_VRAM_CEILING_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(23_600)
        << 20
}

/// Total dedicated VRAM in use on the busiest adapter, in bytes (all processes), or `None` if the
/// counter cannot be read. Takes ~1 s (spawns PowerShell), so call sparingly.
pub fn system_dedicated_usage() -> Option<u64> {
    let out = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples | \
             Measure-Object -Property CookedValue -Maximum | ForEach-Object { [uint64]$_.Maximum }",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    #[test]
    fn ceiling_default_is_23600_mib() {
        if std::env::var("QX_VRAM_CEILING_MIB").is_err() {
            assert_eq!(super::wddm_ceiling(), 23_600 << 20);
        }
    }
}
