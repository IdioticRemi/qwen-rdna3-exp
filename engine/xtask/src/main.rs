//! `cargo xtask <command>` — the single entry point for agents working on the engine.
//!
//! | command               | does                                                                    |
//! |-----------------------|-------------------------------------------------------------------------|
//! | `check`               | fmt --check, clippy -D warnings (all targets), unit tests (no GPU)       |
//! | `test-gpu [-p pkg] [--test bin] [filter]` | GPU tests one at a time, validation on (`--no-validation`) |
//! | `caps`                | live device capabilities + WDDM VRAM budget                             |
//! | `oracle check <case>` | validate `bench_results/engine/oracle/<case>` (structure, hashes, model) |
//! | `oracle diff <a> <b>` | bit-reproducibility / numeric diff of two dumps of one case             |
//! | `oracle layer <case> <step> <layer>` | ordered tensor table of one layer                         |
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
        "oracle" => oracle(rest),
        "help" | "-h" | "--help" => {
            println!(
                "usage: cargo xtask <check | test-gpu [--no-validation] [-p pkg] [--test bin] [filter] | caps | \
                 oracle check <case> | oracle diff <a> <b> | oracle layer <case> <step> <layer>>"
            );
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
        .env("QX_VK_VALIDATION", if validation { "1" } else { "0" })
        // queue behind other engine GPU processes (parallel agents) instead of failing
        .env(
            "QX_GPU_WAIT_SECS",
            std::env::var("QX_GPU_WAIT_SECS").unwrap_or_else(|_| "900".into()),
        );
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
    let validation = !rest.iter().any(|a| a == "--no-validation");
    // `-p <pkg>` / `--test <bin>` narrow the build to those targets (so one workstream's
    // half-edited test file does not block another's); without them, the whole workspace.
    let mut targets: Vec<&str> = Vec::new();
    let mut filter: Vec<&str> = Vec::new();
    let mut it = rest.iter().map(String::as_str);
    while let Some(a) = it.next() {
        match a {
            "-p" | "--package" | "--test" => {
                let v = it.next().with_context(|| format!("{a} needs a value"))?;
                targets.extend([a, v]);
            }
            "--no-validation" => {}
            f if f.starts_with("--") => bail!("unknown test-gpu flag {f}"),
            f => filter.push(f),
        }
    }
    if targets.contains(&"--test") && !targets.iter().any(|a| *a == "-p" || *a == "--package") {
        targets.extend(["-p", "qx-model"]);
    }
    let mut c = cargo();
    c.arg("test");
    if targets.is_empty() {
        c.arg("--workspace");
    } else {
        c.args(&targets);
    }
    c.args(["--", "--ignored", "--test-threads=1", "--nocapture"]);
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

/// Oracle dumps live in `bench_results/engine/oracle/<case>` (gitignored). CPU only.
fn oracle(rest: &[String]) -> Result<()> {
    let dir = |case: &str| {
        repo_root()
            .join("bench_results")
            .join("engine")
            .join("oracle")
            .join(case)
            .display()
            .to_string()
    };
    let lab_args: Vec<String> = match rest.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["check", case] => vec!["oracle-check".into(), dir(case)],
        ["diff", a, b] => vec!["oracle-diff".into(), dir(a), dir(b)],
        ["layer", case, step, layer] => {
            vec!["oracle-layer".into(), dir(case), (*step).into(), (*layer).into()]
        }
        _ => bail!("usage: cargo xtask oracle check <case> | diff <a> <b> | layer <case> <step> <layer>"),
    };
    let mut c = cargo();
    c.args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(workspace_root().join("Cargo.toml"))
        .args(["-p", "qx-lab", "--"])
        .args(&lab_args);
    c.current_dir(repo_root()); // manifest model paths are repo-relative
    run(c, &format!("qx-lab {}", lab_args[0]))
}
