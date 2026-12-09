//! Process-level GPU guard implementing the repo's single-GPU-process rule (AGENTS.md §4):
//! never run concurrently with `llama-*` processes (the user's live server) or another `qx` GPU
//! process, and never kill anything.
//!
//! The lock is an exclusively opened file (`share_mode(0)`), held for the life of the process.
//! Windows releases it automatically when the process exits, even on crash.

use crate::error::{Error, Result};
use std::fs::{File, OpenOptions};
use std::os::windows::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Mutex, OnceLock};

static LOCK: OnceLock<Mutex<Option<File>>> = OnceLock::new();

/// Path of the machine-wide (per-user) GPU lock file.
pub fn lock_path() -> PathBuf {
    std::env::temp_dir().join("qx-rdna3-gpu.lock")
}

/// Acquire the process-wide GPU lock (idempotent within a process) after checking that no
/// `llama-*` process is alive.
pub fn acquire() -> Result<()> {
    let slot = LOCK.get_or_init(|| Mutex::new(None));
    let mut held = slot
        .lock()
        .map_err(|_| Error::Guard("GPU lock mutex poisoned".into()))?;
    if held.is_some() {
        return Ok(());
    }

    // Optional queueing: with QX_GPU_WAIT_SECS=N, wait up to N seconds for a busy GPU (another
    // qx process or a llama-* process) instead of failing immediately. Never kills anything.
    let wait = std::env::var("QX_GPU_WAIT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(wait);
    let file = loop {
        match try_lock() {
            Ok(file) => break file,
            Err(e) if std::time::Instant::now() < deadline => {
                let _ = e;
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
            Err(e) => return Err(e),
        }
    };
    *held = Some(file);
    Ok(())
}

/// One attempt: no `llama-*` process alive and the lock file opened exclusively.
fn try_lock() -> Result<File> {
    let llama = running_llama_processes()?;
    if !llama.is_empty() {
        return Err(Error::Guard(format!(
            "llama-* process(es) running: {}. The user may be using their server; \
             do NOT kill it. Wait until it is closed, then retry.",
            llama.join(", ")
        )));
    }
    let path = lock_path();
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .share_mode(0)
        .open(&path)
        .map_err(|e| {
            Error::Guard(format!(
                "GPU lock {} is held by another qx process ({e}). Run GPU work strictly one process at a time.",
                path.display()
            ))
        })
}

/// Names (`image (pid)`) of running processes whose image name starts with `llama-`.
pub fn running_llama_processes() -> Result<Vec<String>> {
    let out = Command::new("tasklist")
        .args(["/FO", "CSV", "/NH"])
        .output()
        .map_err(|e| Error::Guard(format!("cannot run tasklist to check for llama-* processes: {e}")))?;
    if !out.status.success() {
        return Err(Error::Guard(format!("tasklist failed with {}", out.status)));
    }
    Ok(parse_tasklist_csv(&String::from_utf8_lossy(&out.stdout)))
}

fn parse_tasklist_csv(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.split("\",\"");
            let image = fields.next()?.trim_start_matches('"');
            let pid = fields.next()?;
            image
                .to_ascii_lowercase()
                .starts_with("llama-")
                .then(|| format!("{image} ({pid})"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llama_processes_from_tasklist_csv() {
        let csv = "\"System Idle Process\",\"0\",\"Services\",\"0\",\"8 K\"\r\n\
                   \"llama-server.exe\",\"4242\",\"Console\",\"1\",\"20,000 K\"\r\n\
                   \"notllama-x.exe\",\"7\",\"Console\",\"1\",\"1 K\"\r\n\
                   \"LLAMA-bench.exe\",\"99\",\"Console\",\"1\",\"1 K\"\r\n";
        assert_eq!(
            parse_tasklist_csv(csv),
            vec![
                "llama-server.exe (4242)".to_string(),
                "LLAMA-bench.exe (99)".to_string()
            ]
        );
    }
}
