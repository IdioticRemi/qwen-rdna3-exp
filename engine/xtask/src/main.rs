//! `cargo xtask <command>` — the single entry point for agents working on the engine.
//!
//! | command               | does                                                                    |
//! |-----------------------|-------------------------------------------------------------------------|
//! | `check`               | fmt --check, clippy -D warnings (all targets), unit tests (no GPU)       |
//! | `test-gpu [filter]`   | GPU tests one at a time with Vulkan validation on (`--no-validation`)   |
//! | `caps`                | live device capabilities + WDDM VRAM budget                             |
//!
//! GPU commands never start while a `llama-*` process is alive (the user's server); `qx-vk`
//! enforces the same rule in-process and holds a machine-wide GPU lock.

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (cmd, rest) = args
        .split_first()
        .map(|(c, r)| (c.as_str(), r))
        .unwrap_or(("help", &[]));
    match cmd {
        "check" => check(),
        "test-gpu" => test_gpu(rest),
        "caps" => caps(),
        "help" | "-h" | "--help" => {
            println!("usage: cargo xtask <check | test-gpu [--no-validation] [filter] | caps>");
            Ok(())
        }
        other => bail!("unknown xtask command `{other}` (try `cargo xtask help`)"),
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in engine/xtask")
        .to_path_buf()
}

fn repo_root() -> PathBuf {
    workspace_root()
        .parent()
        .expect("engine/ lives in the repo root")
        .to_path_buf()
}

fn cargo() -> Command {
    let mut c = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
    c.current_dir(workspace_root());
    c
}

fn run(mut c: Command, what: &str) -> Result<()> {
    eprintln!("xtask: {what}");
    let status = c.status().with_context(|| format!("spawning {what}"))?;
    if !status.success() {
        bail!("{what} failed ({status})");
    }
    Ok(())
}

fn check() -> Result<()> {
    let mut fmt = cargo();
    fmt.args(["fmt", "--all", "--check"]);
    run(fmt, "cargo fmt --check")?;
    let mut clippy = cargo();
    clippy.args(["clippy", "--workspace", "--all-targets", "--", "-D", "warnings"]);
    run(clippy, "cargo clippy -D warnings")?;
    let mut test = cargo();
    test.args(["test", "--workspace", "--quiet"]);
    run(test, "cargo test (CPU only)")
}

/// Environment every GPU child gets: overlay layers off, validation layer discoverable.
fn gpu_env(c: &mut Command, validation: bool) {
    let sdk_bin = repo_root().join("tools").join("VulkanSDK").join("Bin");
    c.env("DISABLE_VK_LAYER_VALVE_steam_overlay_1", "1")
        .env("DISABLE_VK_LAYER_VALVE_steam_fossilize_1", "1")
        .env("EOS_OVERLAY_DISABLE", "1")
        .env("VK_ADD_LAYER_PATH", sdk_bin)
        .env("QX_VK_VALIDATION", if validation { "1" } else { "0" });
}

fn refuse_if_llama_running() -> Result<()> {
    let out = Command::new("tasklist")
        .args(["/FO", "CSV", "/NH"])
        .output()
        .context("running tasklist")?;
    let text = String::from_utf8_lossy(&out.stdout);
    let llama: Vec<&str> = text
        .lines()
        .filter_map(|l| l.split(',').next())
        .map(|img| img.trim_matches('"'))
        .filter(|img| img.to_ascii_lowercase().starts_with("llama-"))
        .collect();
    if !llama.is_empty() {
        bail!(
            "refusing to use the GPU: {} running. Never kill the user's server; wait for it to close.",
            llama.join(", ")
        );
    }
    Ok(())
}

fn test_gpu(rest: &[String]) -> Result<()> {
    refuse_if_llama_running()?;
    let validation = !rest.iter().any(|a| a == "--no-validation");
    let filter: Vec<&String> = rest.iter().filter(|a| !a.starts_with("--")).collect();
    let mut c = cargo();
    c.args([
        "test",
        "--workspace",
        "--",
        "--ignored",
        "--test-threads=1",
        "--nocapture",
    ]);
    c.args(filter);
    gpu_env(&mut c, validation);
    run(
        c,
        &format!("GPU tests (validation {})", if validation { "on" } else { "off" }),
    )
}

fn caps() -> Result<()> {
    refuse_if_llama_running()?;
    let mut c = cargo();
    c.args(["run", "--quiet", "--release", "-p", "qx-lab", "--", "caps"]);
    gpu_env(&mut c, false);
    run(c, "qx-lab caps")
}
