//! Phase 0 GPU gate: real dispatches on the RX 7900 XTX checked against `qx-ref`.
//!
//! All tests are `#[ignore]`d so plain `cargo test` never touches the GPU. Run them with
//! `cargo xtask test-gpu`, which enables validation layers and runs them one at a time.

use qx_kernels::{coopmat_gemm_f16, vec_add};
use qx_ref::f16;
use qx_vk::{Buffer, Error, Gpu, GpuOptions, Kernel, KernelOptions, MemoryKind, SpecValue};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::sync::atomic::{AtomicU32, Ordering};

/// Validation-error count when the current test opened its `Gpu` (the counter is process-wide
/// and tests run sequentially under `cargo xtask test-gpu`).
static VALIDATION_BASE: AtomicU32 = AtomicU32::new(0);

fn gpu() -> Gpu {
    VALIDATION_BASE.store(qx_vk::validation_error_count(), Ordering::SeqCst);
    Gpu::new(GpuOptions::default()).expect("open RX 7900 XTX")
}

fn assert_no_validation_errors() {
    assert_eq!(
        qx_vk::validation_error_count(),
        VALIDATION_BASE.load(Ordering::SeqCst),
        "Vulkan validation layer reported errors (see stderr)"
    );
}

fn random_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n).map(|_| rng.random_range(-1.0f32..1.0)).collect()
}

#[test]
#[ignore = "needs the RX 7900 XTX; run via `cargo xtask test-gpu`"]
fn caps_match_rx_7900_xtx() {
    let gpu = gpu();
    let c = gpu.caps();
    println!("{c:#?}");
    println!("{:#?}", gpu.vram());
    assert_eq!(
        (c.vendor_id, c.device_id),
        (qx_vk::VENDOR_AMD, qx_vk::DEVICE_NAVI31)
    );
    assert_eq!((c.min_subgroup_size, c.max_subgroup_size), (32, 64));
    assert!(c.max_shared_memory_bytes >= 32 * 1024);
    assert!(
        c.coop_matrix
            .iter()
            .any(|s| (s.m, s.n, s.k) == (16, 16, 16) && s.a == "f16" && s.result == "f32"),
        "no 16x16x16 f16->f32 cooperative matrix shape: {:?}",
        c.coop_matrix
    );
    assert!(c.timestamp_valid_bits > 0);
}

#[test]
#[ignore = "needs the RX 7900 XTX; run via `cargo xtask test-gpu`"]
fn vec_add_rebar_mapped() {
    let mut gpu = gpu();
    let n = 1_000_003usize; // deliberately not a multiple of the workgroup size
    let (a, b, alpha) = (random_f32(n, 1), random_f32(n, 2), 0.75f32);
    let kernel = Kernel::new(&gpu, &vec_add::META, &KernelOptions::default()).unwrap();
    assert_eq!(kernel.local_size(), [256, 1, 1]);

    let ba = Buffer::from_slice(&gpu, MemoryKind::DeviceMapped, &a).unwrap();
    let bb = Buffer::from_slice(&gpu, MemoryKind::DeviceMapped, &b).unwrap();
    let bc = Buffer::new(&gpu, (n * 4) as u64, MemoryKind::DeviceMapped).unwrap();
    let push = vec_add::Push { n: n as u32, alpha };
    let groups = kernel.groups_x(n as u32);
    gpu.run(|r| r.dispatch(&kernel, &[&ba, &bb, &bc], &push, [groups, 1, 1]))
        .unwrap();

    let got: Vec<f32> = bc.to_vec().unwrap();
    let want = qx_ref::vec_add(&a, &b, alpha);
    qx_ref::compare(&got, &want, 1e-6, 1e-6).assert_ok("vec_add (ReBAR)", &got, &want);
    assert_no_validation_errors();
}

#[test]
#[ignore = "needs the RX 7900 XTX; run via `cargo xtask test-gpu`"]
fn vec_add_device_local_wave32_spec_override() {
    let mut gpu = gpu();
    let n = 70_001usize;
    let (a, b, alpha) = (random_f32(n, 3), random_f32(n, 4), -2.0f32);
    let opts = KernelOptions {
        spec: vec![(vec_add::spec::BLOCK_SIZE, SpecValue::U32(64))],
        subgroup_size: Some(32),
        full_subgroups: true,
    };
    let kernel = Kernel::new(&gpu, &vec_add::META, &opts).unwrap();
    assert_eq!(kernel.local_size(), [64, 1, 1]);

    let bytes = (n * 4) as u64;
    let mut ba = Buffer::new(&gpu, bytes, MemoryKind::Device).unwrap();
    let mut bb = Buffer::new(&gpu, bytes, MemoryKind::Device).unwrap();
    let bc = Buffer::new(&gpu, bytes, MemoryKind::Device).unwrap();
    gpu.upload(&mut ba, &a).unwrap();
    gpu.upload(&mut bb, &b).unwrap();
    let push = vec_add::Push { n: n as u32, alpha };
    let groups = kernel.groups_x(n as u32);
    gpu.run(|r| r.dispatch(&kernel, &[&ba, &bb, &bc], &push, [groups, 1, 1]))
        .unwrap();

    let got: Vec<f32> = gpu.download(&bc).unwrap();
    let want = qx_ref::vec_add(&a, &b, alpha);
    qx_ref::compare(&got, &want, 1e-6, 1e-6).assert_ok("vec_add (device, wave32)", &got, &want);
    assert_no_validation_errors();
}

fn run_gemm(subgroup: u32, m: usize, n: usize, k: usize) {
    let mut gpu = gpu();
    let mut rng = StdRng::seed_from_u64(42 + subgroup as u64);
    let a: Vec<f16> = (0..m * k)
        .map(|_| f16::from_f32(rng.random_range(-1.0f32..1.0)))
        .collect();
    let b: Vec<f16> = (0..k * n)
        .map(|_| f16::from_f32(rng.random_range(-1.0f32..1.0)))
        .collect();

    let opts = KernelOptions {
        spec: vec![(coopmat_gemm_f16::spec::SUBGROUP_SIZE, SpecValue::U32(subgroup))],
        subgroup_size: Some(subgroup),
        full_subgroups: true,
    };
    let kernel = Kernel::new(&gpu, &coopmat_gemm_f16::META, &opts).unwrap();
    let a_bits: Vec<u16> = a.iter().map(|v| v.to_bits()).collect();
    let b_bits: Vec<u16> = b.iter().map(|v| v.to_bits()).collect();
    let ba = Buffer::from_slice(&gpu, MemoryKind::DeviceMapped, &a_bits).unwrap();
    let bb = Buffer::from_slice(&gpu, MemoryKind::DeviceMapped, &b_bits).unwrap();
    let bc = Buffer::new(&gpu, (m * n * 4) as u64, MemoryKind::DeviceMapped).unwrap();
    let push = coopmat_gemm_f16::Push {
        m: m as u32,
        n: n as u32,
        k: k as u32,
    };
    let report = gpu
        .run(|r| {
            r.timestamp("start")?;
            r.dispatch(
                &kernel,
                &[&ba, &bb, &bc],
                &push,
                [(n / 16) as u32, (m / 16) as u32, 1],
            )?;
            r.timestamp("end")
        })
        .unwrap();

    let got: Vec<f32> = bc.to_vec().unwrap();
    let want = qx_ref::gemm_f16(&a, &b, m, n, k);
    let stats = qx_ref::compare(&got, &want, 1e-4, 1e-4);
    println!(
        "coopmat gemm wave{subgroup} {m}x{n}x{k}: {:.1} us GPU, max_abs {:.2e}",
        report.span_ns("start", "end").unwrap() / 1e3,
        stats.max_abs
    );
    stats.assert_ok(&format!("coopmat_gemm_f16 wave{subgroup}"), &got, &want);
    assert_no_validation_errors();
}

#[test]
#[ignore = "needs the RX 7900 XTX; run via `cargo xtask test-gpu`"]
fn coopmat_gemm_f16_wave64() {
    run_gemm(64, 128, 96, 512);
}

#[test]
#[ignore = "needs the RX 7900 XTX; run via `cargo xtask test-gpu`"]
fn coopmat_gemm_f16_wave32() {
    run_gemm(32, 128, 96, 512);
}

#[test]
#[ignore = "needs the RX 7900 XTX; run via `cargo xtask test-gpu`"]
fn vec_add_bandwidth_with_timestamps() {
    let mut gpu = gpu();
    let n: usize = 64 << 20; // 64 Mi floats: 256 MiB per buffer, 768 MiB moved per pass
    let kernel = Kernel::new(&gpu, &vec_add::META, &KernelOptions::default()).unwrap();
    let ba = Buffer::new(&gpu, (n * 4) as u64, MemoryKind::Device).unwrap();
    let bb = Buffer::new(&gpu, (n * 4) as u64, MemoryKind::Device).unwrap();
    let bc = Buffer::new(&gpu, (n * 4) as u64, MemoryKind::Device).unwrap();
    let push = vec_add::Push {
        n: n as u32,
        alpha: 1.0,
    };
    let groups = kernel.groups_x(n as u32);
    let iters = 10;
    let report = gpu
        .run(|r| {
            r.fill(&ba, 0x3f80_0000)?; // 1.0f
            r.fill(&bb, 0x4000_0000)?; // 2.0f
            r.barrier();
            for i in 0..iters {
                r.timestamp(format!("t{i}"))?;
                r.dispatch(&kernel, &[&ba, &bb, &bc], &push, [groups, 1, 1])?;
                r.barrier();
            }
            r.timestamp(format!("t{iters}"))
        })
        .unwrap();
    let best_ns = (0..iters)
        .filter_map(|i| report.span_ns(&format!("t{i}"), &format!("t{}", i + 1)))
        .fold(f64::INFINITY, f64::min);
    let gbps = (3 * 4 * n) as f64 / best_ns;
    println!(
        "vec_add 64Mi f32: best {:.1} us -> {gbps:.0} GB/s (peak 960)",
        best_ns / 1e3
    );
    assert!(
        gbps > 300.0,
        "streaming bandwidth implausibly low: {gbps:.0} GB/s"
    );

    let got: Vec<f32> = gpu.download(&bc).unwrap();
    assert!(got.iter().all(|&v| v == 3.0), "vec_add fill result wrong");
    assert_no_validation_errors();
}

#[test]
#[ignore = "needs the RX 7900 XTX; run via `cargo xtask test-gpu`"]
fn misuse_is_rejected_not_executed() {
    let mut gpu = gpu();
    let kernel = Kernel::new(&gpu, &vec_add::META, &KernelOptions::default()).unwrap();
    let buf = Buffer::new(&gpu, 1024, MemoryKind::DeviceMapped).unwrap();
    let push = vec_add::Push { n: 256, alpha: 1.0 };

    // wrong buffer count
    let err = gpu
        .run(|r| r.dispatch(&kernel, &[&buf, &buf], &push, [1, 1, 1]))
        .unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err}");
    // wrong spec-constant type
    let bad = KernelOptions {
        spec: vec![(vec_add::spec::BLOCK_SIZE, SpecValue::F32(1.0))],
        ..Default::default()
    };
    assert!(matches!(
        Kernel::new(&gpu, &vec_add::META, &bad),
        Err(Error::Invalid(_))
    ));
    // 64 GiB of VRAM must be refused by the WDDM budget check, not attempted
    let err = Buffer::new(&gpu, 64 << 30, MemoryKind::Device).unwrap_err();
    assert!(matches!(err, Error::VramBudget { .. }), "{err}");
    // 3 GiB fits the budget but exceeds maxBufferSize (2 GiB): rejected before vkCreateBuffer
    let err = Buffer::new(&gpu, 3 << 30, MemoryKind::Device).unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err}");
    // host-side out-of-bounds write
    let mut small = Buffer::new(&gpu, 16, MemoryKind::HostUpload).unwrap();
    assert!(matches!(small.write(8, &[0u32; 4]), Err(Error::Invalid(_))));
    assert_no_validation_errors();
}

#[test]
#[ignore = "needs the RX 7900 XTX; run via `cargo xtask test-gpu`"]
fn vec_add_on_buffer_slices_and_offset_upload() {
    let mut gpu = gpu();
    let align = gpu.caps().min_storage_buffer_offset_alignment.max(4);
    let n = 1000usize;
    let bytes = (n * 4) as u64;
    let (a, b) = (random_f32(n, 7), random_f32(n, 8));
    // a and b live at aligned offsets inside one device-local buffer; c is a slice of another
    let off_b = bytes.next_multiple_of(align);
    let mut packed = Buffer::new(&gpu, off_b + bytes, MemoryKind::Device).unwrap();
    gpu.upload_at(&mut packed, 0, &a).unwrap();
    gpu.upload_at(&mut packed, off_b, &b).unwrap();
    let out = Buffer::new(&gpu, align + bytes, MemoryKind::DeviceMapped).unwrap();
    let kernel = Kernel::new(&gpu, &vec_add::META, &KernelOptions::default()).unwrap();
    let push = vec_add::Push {
        n: n as u32,
        alpha: 0.5,
    };
    let refs = [
        packed.slice(0, bytes).unwrap(),
        packed.slice(off_b, bytes).unwrap(),
        out.slice(align, bytes).unwrap(),
    ];
    gpu.run(|r| r.dispatch_ranges(&kernel, &refs, &push, [kernel.groups_x(n as u32), 1, 1]))
        .unwrap();
    let all: Vec<f32> = out.to_vec().unwrap();
    let got = &all[(align / 4) as usize..];
    let want = qx_ref::vec_add(&a, &b, 0.5);
    qx_ref::compare(got, &want, 1e-6, 1e-6).assert_ok("vec_add on slices", got, &want);
    // misaligned slices are rejected before reaching Vulkan
    if align > 4 {
        assert!(matches!(packed.slice(4, 16), Err(Error::Invalid(_))));
    }
    assert_no_validation_errors();
}
