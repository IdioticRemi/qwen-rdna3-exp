//! `qx-lab`: kernel lab CLI. Phase 0 exposes `caps`; microbenchmarks and layer replay follow.

use anyhow::{Result, bail};
use qx_vk::{Gpu, GpuOptions};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("caps") => caps(),
        _ => bail!("usage: qx-lab caps"),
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
