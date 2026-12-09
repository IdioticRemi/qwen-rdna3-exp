//! `qx-lab`: kernel lab CLI.
//!
//! - `caps`: live GPU capabilities (uses the GPU guard)
//! - `gguf-info <model.gguf>`: metadata + tensor-type summary of a (split) model
//! - `oracle-check <dump-dir> [--model <gguf>]`: validate an oracle dump (structure, hashes, model)
//! - `oracle-diff <dump-a> <dump-b>`: reproducibility / numeric diff of two dumps of one case
//! - `oracle-layer <dump-dir> <step> <layer>`: ordered name/op/type/ne table of one layer

mod oracle;

use anyhow::{Result, bail};
use qx_vk::{Gpu, GpuOptions};

const USAGE: &str = "usage: qx-lab caps | gguf-info <gguf> | oracle-check <dir> [--model <gguf>] | \
                     oracle-diff <dir-a> <dir-b> | oracle-layer <dir> <step> <layer>";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["caps"] => caps(),
        ["gguf-info", path] => oracle::gguf_info(path),
        ["oracle-check", dir] => oracle::check(dir, None),
        ["oracle-check", dir, "--model", model] => oracle::check(dir, Some(model)),
        ["oracle-diff", a, b] => oracle::diff(a, b),
        ["oracle-layer", dir, step, layer] => oracle::layer(dir, step.parse()?, layer.parse()?),
        _ => bail!("{USAGE}"),
    }
}

fn caps() -> Result<()> {
    let gpu = Gpu::new(GpuOptions::default())?;
    let c = gpu.caps();
    let v = gpu.vram();
    const MIB: u64 = 1 << 20;
    println!(
        "device        {} [{:04x}:{:04x}]",
        c.device_name, c.vendor_id, c.device_id
    );
    println!(
        "api           {}.{}.{}",
        c.api_version.0, c.api_version.1, c.api_version.2
    );
    println!("driver        {} {}", c.driver_name, c.driver_info);
    println!(
        "subgroup      default {} (range {}..={})",
        c.subgroup_size, c.min_subgroup_size, c.max_subgroup_size
    );
    println!(
        "shared mem    {} KiB / workgroup",
        c.max_shared_memory_bytes / 1024
    );
    println!(
        "workgroup     max {} invocations, size {:?}",
        c.max_workgroup_invocations, c.max_workgroup_size
    );
    println!("push consts   {} B", c.max_push_constants_bytes);
    println!(
        "ssbo range    {} MiB",
        u64::from(c.max_storage_buffer_range) / MIB
    );
    println!(
        "timestamps    {} ns/tick, {} valid bits",
        c.timestamp_period_ns, c.timestamp_valid_bits
    );
    println!(
        "queue family  {} (compute-only: {})",
        c.queue_family, c.compute_only_queue
    );
    println!(
        "vram          heap {} MiB, WDDM budget {} MiB, in use {} MiB, free {} MiB",
        v.heap_size / MIB,
        v.budget / MIB,
        v.usage / MIB,
        v.budget.saturating_sub(v.usage) / MIB
    );
    println!("coop matrix   (M x N x K: A B C -> R, scope)");
    for s in &c.coop_matrix {
        println!(
            "  {:>2}x{:>2}x{:>2}: {} {} {} -> {} {}",
            s.m, s.n, s.k, s.a, s.b, s.c, s.result, s.scope
        );
    }
    Ok(())
}
