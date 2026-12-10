//! GPU verification and warm replay timing for workstream `opt` prototypes.
//!
//! All tests are `#[ignore]`d and run only through `cargo xtask test-gpu --test opt_gpu`
//! when the GPU is free. Do NOT run while the user is gaming or `llama-server` is alive.

use qx_gguf::GgmlType;
use qx_kernels::vec_add;
use qx_model::ops::{
    hc_gdn::{
        Concat, Gdn, GdnInputs, GdnPreWeights, RmsMode, RmsNorm, SsmConv, StateOutput, Unary, UnaryKernel,
        View,
    },
    matvec::{
        Dense, ExpertRoutes, ExpertShape, Indexed, MatrixShape, MultiAdd, QuantizeQ8_1, RouterOutputs,
        RouterTop8, SharedDotAdd, SharedDotInputs, SharedGlu, q8_1_bytes,
    },
    opt::{
        GdnMegaBuffers, GdnMegaStep, MoeDownSharedBuffers, MoeDownSharedFuse, MoeRouterQ8,
        MoeRouterQ8Buffers, QsaDecodeAttnBuffers, QsaDecodeAttnFwhtGate, QsaDecodeSelection, QsaQkvPrep,
        QsaQkvPrepBuffers,
    },
    qsa::{AttentionSelection, CacheIndices, CacheWrite, FlashAttention, Qsa},
};
use qx_ref::{dequant, gdn as ref_gdn, ops as ref_ops, qsa as ref_qsa};
use qx_vk::{BufRef, Buffer, Gpu, GpuOptions, Kernel, KernelOptions, MemoryKind};
use rand::{RngExt, SeedableRng, rngs::StdRng};

const WIDTH: u32 = 2048;
const FFN: u32 = 512;
const EXPERTS: u32 = 256;
const SLOTS: u32 = 8;
const QKV: u32 = 8192;
const QKVZ: u32 = 12_288;
const EPS: f32 = 1e-6;
const WARM_WORDS: u32 = 12 * 1024 * 1024;
const WARM_DISPATCHES: u32 = 16;

fn assert_no_validation_errors() {
    let errors = qx_vk::validation_error_count();
    assert_eq!(errors, 0, "Vulkan validation reported {errors} errors");
}

fn device_buf(gpu: &Gpu, bytes: u64) -> Buffer {
    Buffer::new(gpu, bytes, MemoryKind::Device).unwrap()
}

fn upload<T: bytemuck::Pod>(gpu: &mut Gpu, data: &[T]) -> Buffer {
    let mut buf = device_buf(gpu, std::mem::size_of_val(data) as u64);
    gpu.upload(&mut buf, data).unwrap();
    buf
}

fn rand_f32(rng: &mut StdRng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.random_range(-scale..scale)).collect()
}

#[allow(clippy::cast_possible_truncation)]
fn to_f32(v: f64) -> f32 {
    v as f32
}

/// Generate valid finite Q4_K blocks (144 B per 256 elems) for synthetic kernel tests.
fn rand_q4_k(rng: &mut StdRng, blocks: usize) -> Vec<u8> {
    let mut out = vec![0u8; blocks * 144];
    for blk in out.as_chunks_mut::<144>().0 {
        let d = qx_ref::f16::from_f32(rng.random_range(0.005f32..0.03)).to_le_bytes();
        let dmin = qx_ref::f16::from_f32(rng.random_range(0.002f32..0.02)).to_le_bytes();
        blk[0..2].copy_from_slice(&d);
        blk[2..4].copy_from_slice(&dmin);
        for b in &mut blk[4..16] {
            *b = rng.random_range(0u8..=255);
        }
        for b in &mut blk[16..144] {
            *b = rng.random_range(0u8..=255);
        }
    }
    out
}

/// Generate valid finite Q8_0 blocks (34 B per 32 elems) for synthetic kernel tests.
fn rand_q8_0(rng: &mut StdRng, blocks: usize) -> Vec<u8> {
    let mut out = vec![0u8; blocks * 34];
    for blk in out.as_chunks_mut::<34>().0 {
        let d = qx_ref::f16::from_f32(rng.random_range(0.005f32..0.03)).to_le_bytes();
        blk[0..2].copy_from_slice(&d);
        for b in &mut blk[2..34] {
            *b = rng.random_range(-127i8..=127).to_ne_bytes()[0];
        }
    }
    out
}

fn view(buf: BufRef<'_>, width: u32, rows: u32) -> View<'_> {
    View::contiguous(buf, [width, rows, 1, 1]).unwrap()
}

fn sub(buf: &Buffer, offset: u32, words: u32) -> BufRef<'_> {
    buf.slice(4 * u64::from(offset), 4 * u64::from(words)).unwrap()
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    f64::midpoint(samples[(samples.len() - 1) / 2], samples[mid])
}

struct Warmup {
    kernel: Kernel,
    a: Buffer,
    b: Buffer,
    c: Buffer,
}

impl Warmup {
    fn new(gpu: &mut Gpu) -> Self {
        let alloc = || device_buf(gpu, 4 * u64::from(WARM_WORDS));
        let warm = Self {
            kernel: Kernel::new(gpu, &vec_add::META, &KernelOptions::default()).unwrap(),
            a: alloc(),
            b: alloc(),
            c: alloc(),
        };
        gpu.run(|r| {
            r.fill(&warm.a, 1.0f32.to_bits())?;
            r.fill(&warm.b, 2.0f32.to_bits())
        })
        .unwrap();
        warm
    }

    fn spin(&self, gpu: &mut Gpu) {
        let push = vec_add::Push {
            n: WARM_WORDS,
            alpha: 1.0,
        };
        let groups = self.kernel.groups_x(WARM_WORDS);
        let mut ns = 0.0;
        while ns < 200_000_000.0 {
            let report = gpu
                .run(|r| {
                    r.timestamp("s")?;
                    for _ in 0..WARM_DISPATCHES {
                        r.dispatch(&self.kernel, &[&self.a, &self.b, &self.c], &push, [groups, 1, 1])?;
                        r.barrier();
                    }
                    r.timestamp("e")
                })
                .unwrap();
            ns += report.span_ns("s", "e").unwrap();
        }
    }
}

// ---------------------------------------------------------------------------
// Test 1: Prototype 1 (`opt_gdn_mega_step`) vs qx-ref & 5-dispatch baseline
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires gfx1100 through cargo xtask test-gpu"]
fn opt_gdn_mega_step_matches_ref_and_baseline() {
    let mut rng = StdRng::seed_from_u64(0x0001_6D65_6761);
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();

    let mega = GdnMegaStep::new(&gpu).unwrap();
    let concat = Concat::new(&gpu).unwrap();
    let copy = UnaryKernel::new(&gpu, Unary::CopyF32, false).unwrap();
    let conv = SsmConv::new(&gpu, true).unwrap();
    let scan = Gdn::new(&gpu, true).unwrap();
    let norm = RmsNorm::new(&gpu, 128, RmsMode::SigmoidGate).unwrap();

    let conv_w_cpu = rand_f32(&mut rng, 4 * QKV as usize, 0.25);
    let dt_cpu = rand_f32(&mut rng, 32, 0.5);
    let a_cpu: Vec<f32> = (0..32).map(|_| rng.random_range(-1.5f32..-0.1)).collect();
    let gamma_cpu = rand_f32(&mut rng, 128, 1.0);
    let init_state = rand_f32(&mut rng, ref_gdn::STATE_LEN, 0.05);

    let conv_w = upload(&mut gpu, &conv_w_cpu);
    let dt = upload(&mut gpu, &dt_cpu);
    let ssm_a = upload(&mut gpu, &a_cpu);
    let gamma = upload(&mut gpu, &gamma_cpu);

    let state_opt = upload(&mut gpu, &init_state);
    let state_base = upload(&mut gpu, &init_state);
    let conv_ring = device_buf(&gpu, GdnMegaStep::CONV_RING_BYTES);
    let scratch = device_buf(&gpu, GdnMegaStep::SCRATCH_BYTES);
    let out_opt = device_buf(&gpu, 4096 * 4);

    let history_base = device_buf(&gpu, 3 * u64::from(QKV) * 4);
    let padded_base = device_buf(&gpu, 4 * u64::from(QKV) * 4);
    let convolved_base = device_buf(&gpu, u64::from(QKV) * 4);
    let scanned_base = device_buf(&gpu, 4096 * 4);
    let out_base = device_buf(&gpu, 4096 * 4);
    gpu.run(|r| {
        r.fill(&conv_ring, 0)?;
        r.fill(&scratch, 0)?;
        r.fill(&history_base, 0)
    })
    .unwrap();

    let mut ref_hist = vec![0.0f32; 3 * QKV as usize];
    let mut ref_state = init_state;

    // Run 5 consecutive steps to exercise full 4-slot conv ring wraparound.
    for step in 0..5u32 {
        let qkvz_cpu = rand_f32(&mut rng, QKVZ as usize, 0.5);
        let ba_cpu = rand_f32(&mut rng, 64, 0.5);
        let qkvz = upload(&mut gpu, &qkvz_cpu);
        let ba = upload(&mut gpu, &ba_cpu);

        // CPU reference step
        let (padded_cpu, next_hist) = ref_gdn::conv_window(&ref_hist, &qkvz_cpu[..QKV as usize]);
        ref_hist = next_hist;
        let conv_silu: Vec<f32> = ref_gdn::conv_raw(&padded_cpu, &conv_w_cpu, 1)
            .into_iter()
            .map(|v| to_f32(ref_ops::silu(v)))
            .collect();
        let q_ref: Vec<f32> = ref_gdn::qk_scale(
            &ref_gdn::qk_rms(&conv_silu[..2048])
                .into_iter()
                .map(to_f32)
                .collect::<Vec<_>>(),
        )
        .into_iter()
        .map(to_f32)
        .collect();
        let k_ref: Vec<f32> = ref_gdn::qk_scale(
            &ref_gdn::qk_rms(&conv_silu[2048..4096])
                .into_iter()
                .map(to_f32)
                .collect::<Vec<_>>(),
        )
        .into_iter()
        .map(to_f32)
        .collect();
        let beta_ref: Vec<f32> = ba_cpu[..32]
            .iter()
            .map(|&v| to_f32(ref_ops::sigmoid(f64::from(v))))
            .collect();
        let alpha_bias: Vec<f32> = ref_gdn::alpha_bias(&ba_cpu[32..], &dt_cpu)
            .into_iter()
            .map(to_f32)
            .collect();
        let gate_ref: Vec<f32> = alpha_bias
            .iter()
            .zip(&a_cpu)
            .map(|(&ab, &a)| to_f32(ref_ops::softplus(f64::from(ab)) * f64::from(a)))
            .collect();
        let delta = ref_gdn::state_update(
            &ref_state,
            ref_gdn::DeltaInput {
                q: &q_ref,
                k: &k_ref,
                v: &conv_silu[4096..8192],
                beta: &beta_ref,
                log_decay: &gate_ref,
            },
        );
        ref_state = delta.state.iter().copied().map(to_f32).collect();
        let attn_f32: Vec<f32> = delta.output.iter().copied().map(to_f32).collect();
        let rms_f32: Vec<f32> = ref_gdn::output_rms(&attn_f32).into_iter().map(to_f32).collect();
        let ref_out: Vec<f64> = ref_gdn::output_gamma(&rms_f32, &gamma_cpu)
            .into_iter()
            .zip(&qkvz_cpu[8192..])
            .map(|(y, &z)| y * ref_ops::sigmoid(f64::from(z)))
            .collect();

        let position = Buffer::from_slice(&gpu, MemoryKind::DeviceMapped, &[step]).unwrap();
        // Run prototype 1-dispatch megakernel
        gpu.run(|r| {
            mega.record(
                r,
                (&position).into(),
                GdnMegaBuffers {
                    qkvz: (&qkvz).into(),
                    conv_w: (&conv_w).into(),
                    conv_ring: (&conv_ring).into(),
                    beta_alpha: (&ba).into(),
                    dt_bias: (&dt).into(),
                    ssm_a: (&ssm_a).into(),
                    gamma: (&gamma).into(),
                    state: (&state_opt).into(),
                    scratch: (&scratch).into(),
                    out_norm: (&out_opt).into(),
                },
            )
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))
        })
        .unwrap();

        // Run 5-dispatch ported baseline
        gpu.run(|r| {
            let hist_v = view((&history_base).into(), 3, QKV);
            let cur_v = View {
                strides: [QKV, 1, QKV, QKV],
                ..view((&qkvz).into(), 1, QKV)
            };
            let pad_v = view((&padded_base).into(), 4, QKV);
            concat.record(r, hist_v, cur_v, pad_v)?;
            r.barrier();
            let tail_v = View {
                shape: [3, QKV, 1, 1],
                offset: 1,
                ..pad_v
            };
            copy.record(r, tail_v, hist_v)?;
            r.barrier();
            conv.record(
                r,
                (&padded_base).into(),
                (&conv_w).into(),
                (&convolved_base).into(),
                1,
            )?;
            r.barrier();
            scan.record(
                r,
                GdnInputs {
                    q: view(sub(&convolved_base, 0, 2048), 128, 16),
                    k: view(sub(&convolved_base, 2048, 2048), 128, 16),
                    v: view(sub(&convolved_base, 4096, 4096), 128, 32),
                    beta: view(sub(&ba, 0, 32), 1, 32),
                    decay: view(sub(&ba, 32, 32), 1, 32),
                    state: (&state_base).into(),
                },
                Some(GdnPreWeights {
                    dt: (&dt).into(),
                    a: (&ssm_a).into(),
                }),
                (&scanned_base).into(),
                StateOutput::Cache((&state_base).into()),
                1,
            )?;
            r.barrier();
            norm.record(
                r,
                view((&scanned_base).into(), 128, 32),
                Some(view((&gamma).into(), 128, 1)),
                Some(view(sub(&qkvz, 8192, 4096), 128, 32)),
                view((&out_base).into(), 128, 32),
                EPS,
            )
        })
        .unwrap();

        let got_opt: Vec<f32> = gpu.download(&out_opt).unwrap();
        let got_base: Vec<f32> = gpu.download(&out_base).unwrap();
        let base_f64: Vec<f64> = got_base.iter().map(|&v| f64::from(v)).collect();
        qx_ref::compare(&got_opt, &ref_out, 1e-5, 1e-4).assert_ok(
            &format!("gdn_mega vs ref step {step}"),
            &got_opt,
            &ref_out,
        );
        qx_ref::compare(&got_opt, &base_f64, 2e-6, 2e-5).assert_ok(
            &format!("gdn_mega vs base step {step}"),
            &got_opt,
            &base_f64,
        );
    }

    let final_opt: Vec<f32> = gpu.download(&state_opt).unwrap();
    let final_base: Vec<f32> = gpu.download(&state_base).unwrap();
    let final_base_f64: Vec<f64> = final_base.iter().map(|&v| f64::from(v)).collect();
    qx_ref::compare(&final_opt, &final_base_f64, 2e-6, 2e-5).assert_ok(
        "gdn_mega state vs base",
        &final_opt,
        &final_base_f64,
    );

    drop(gpu);
    assert_no_validation_errors();
}

// ---------------------------------------------------------------------------
// Test 2: Prototype 2 (`opt_moe_router_q8` + `opt_moe_down_shared_fuse`)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires gfx1100 through cargo xtask test-gpu"]
fn opt_moe_router_and_down_match_ref_and_baseline() {
    let mut rng = StdRng::seed_from_u64(0x0002_6D6F_6532);
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();

    // --- 2A: MoeRouterQ8 vs RouterTop8 + QuantizeQ8_1 + qx-ref ---
    let router_opt = MoeRouterQ8::new(&gpu).unwrap();
    let router_base = RouterTop8::new(&gpu).unwrap();
    let quant_base = QuantizeQ8_1::new(&gpu).unwrap();

    let router_w_cpu = rand_f32(&mut rng, (EXPERTS * WIDTH) as usize, 0.2);
    let x_cpu = rand_f32(&mut rng, WIDTH as usize, 0.5);
    let sh_gate_w_cpu = rand_f32(&mut rng, WIDTH as usize, 0.2);

    let router_w = upload(&mut gpu, &router_w_cpu);
    let x_buf = upload(&mut gpu, &x_cpu);
    let sh_gate_w = upload(&mut gpu, &sh_gate_w_cpu);

    let w_opt = device_buf(&gpu, u64::from(SLOTS) * 4);
    let ids_opt = device_buf(&gpu, u64::from(SLOTS) * 4);
    let q8_opt = device_buf(&gpu, MoeRouterQ8::X_Q8_1_BYTES);
    let sh_gate_opt = device_buf(&gpu, 4);
    let scratch_opt = device_buf(&gpu, MoeRouterQ8::SCRATCH_BYTES);

    let w_base = device_buf(&gpu, u64::from(SLOTS) * 4);
    let ids_base = device_buf(&gpu, u64::from(EXPERTS) * 4);
    let q8_base = device_buf(&gpu, q8_1_bytes(WIDTH));
    let scratch_base = device_buf(&gpu, RouterTop8::SCRATCH_BYTES);
    gpu.run(|r| {
        r.fill(&scratch_opt, 0)?;
        r.fill(&scratch_base, 0)
    })
    .unwrap();

    gpu.run(|r| {
        router_opt
            .record(
                r,
                MoeRouterQ8Buffers {
                    router_w: (&router_w).into(),
                    x: (&x_buf).into(),
                    shared_gate_w: (&sh_gate_w).into(),
                    route_weights: (&w_opt).into(),
                    route_ids: (&ids_opt).into(),
                    x_q8_1: (&q8_opt).into(),
                    shared_gate_out: (&sh_gate_opt).into(),
                    scratch: (&scratch_opt).into(),
                },
            )
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
        r.barrier();
        router_base.record(
            r,
            WIDTH,
            (&router_w).into(),
            (&x_buf).into(),
            RouterOutputs {
                weights: (&w_base).into(),
                ids: (&ids_base).into(),
                scratch: (&scratch_base).into(),
            },
        )?;
        quant_base.record(r, (&x_buf).into(), (&q8_base).into(), WIDTH)
    })
    .unwrap();

    let got_ids_opt: Vec<u32> = gpu.download(&ids_opt).unwrap();
    let got_ids_base: Vec<u32> = gpu.download(&ids_base).unwrap();
    assert_eq!(&got_ids_opt[..8], &got_ids_base[..8], "router top-8 IDs differ");

    let got_w_opt: Vec<f32> = gpu.download(&w_opt).unwrap();
    let got_w_base: Vec<f32> = gpu.download(&w_base).unwrap();
    let base_w_f64: Vec<f64> = got_w_base.iter().map(|&v| f64::from(v)).collect();
    qx_ref::compare(&got_w_opt, &base_w_f64, 1e-6, 1e-6).assert_ok(
        "router weights vs base",
        &got_w_opt,
        &base_w_f64,
    );

    let got_q8_opt: Vec<u8> = gpu.download(&q8_opt).unwrap();
    let got_q8_base: Vec<u8> = gpu.download(&q8_base).unwrap();
    assert_eq!(got_q8_opt, got_q8_base, "piggybacked q8_1 must be byte-exact");

    let got_gate: Vec<f32> = gpu.download(&sh_gate_opt).unwrap();
    let dot_ref: f64 = sh_gate_w_cpu
        .iter()
        .zip(&x_cpu)
        .map(|(&w, &v)| f64::from(w) * f64::from(v))
        .sum();
    let gate_ref = [ref_ops::sigmoid(dot_ref)];
    qx_ref::compare(&got_gate, &gate_ref, 1e-6, 1e-5).assert_ok(
        "router shared_gate vs ref",
        &got_gate,
        &gate_ref,
    );

    // --- 2B: MoeDownSharedFuse vs 4-dispatch baseline + qx-ref ---
    const TEST_EXPERTS: u32 = 16;
    const TEST_M: u32 = 256;
    let down_opt = MoeDownSharedFuse::new(&gpu).unwrap();
    let down_base = Indexed::new(
        &gpu,
        ExpertShape {
            matrix: MatrixShape {
                m: TEST_M,
                k: FFN,
                n: 1,
            },
            experts: TEST_EXPERTS,
            slots: SLOTS,
            input_rows: SLOTS,
            id_stride: SLOTS,
        },
        GgmlType::from_id(12).unwrap(),
    )
    .unwrap();
    let sum_base = MultiAdd::new(&gpu, SLOTS as usize).unwrap();
    let sh_down_base = Dense::new(
        &gpu,
        MatrixShape {
            m: TEST_M,
            k: FFN,
            n: 1,
        },
        GgmlType::Q8_0,
    )
    .unwrap();
    let sh_dot_base = SharedDotAdd::new(&gpu).unwrap();

    let routed_w_cpu = rand_q4_k(&mut rng, (TEST_EXPERTS * TEST_M * (FFN / 256)) as usize);
    let routed_x_cpu = rand_f32(&mut rng, (SLOTS * FFN) as usize, 0.5);
    let ids_cpu: [i32; 8] = [0, 3, 5, 7, 9, 11, 13, 15];
    let rw_cpu = [0.22f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];
    let sh_w_cpu = rand_q8_0(&mut rng, (TEST_M * (FFN / 32)) as usize);
    let sh_x_cpu = rand_f32(&mut rng, FFN as usize, 0.5);

    let routed_w_buf = upload(&mut gpu, &routed_w_cpu);
    let routed_x_buf = upload(&mut gpu, &routed_x_cpu);
    let ids_buf = upload(&mut gpu, &ids_cpu);
    let rw_buf = upload(&mut gpu, &rw_cpu);
    let sh_w_buf = upload(&mut gpu, &sh_w_cpu);
    let sh_x_buf = upload(&mut gpu, &sh_x_cpu);

    let dst_opt = device_buf(&gpu, u64::from(TEST_M) * 4);
    let weighted_base = device_buf(&gpu, u64::from(TEST_M * SLOTS) * 4);
    let routed_sum_base = device_buf(&gpu, u64::from(TEST_M) * 4);
    let sh_out_base = device_buf(&gpu, u64::from(TEST_M) * 4);
    let dst_base = device_buf(&gpu, u64::from(TEST_M) * 4);

    gpu.run(|r| {
        down_opt
            .record(
                r,
                TEST_M,
                TEST_EXPERTS,
                MoeDownSharedBuffers {
                    routed_w: (&routed_w_buf).into(),
                    routed_x: (&routed_x_buf).into(),
                    route_ids: (&ids_buf).into(),
                    route_weights: (&rw_buf).into(),
                    shared_w: (&sh_w_buf).into(),
                    shared_x: (&sh_x_buf).into(),
                    shared_gate: (&sh_gate_opt).into(),
                    dst: (&dst_opt).into(),
                },
            )
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
        r.barrier();
        down_base.record(
            r,
            (&routed_w_buf).into(),
            (&routed_x_buf).into(),
            ExpertRoutes {
                ids: (&ids_buf).into(),
                weights: Some((&rw_buf).into()),
            },
            (&weighted_base).into(),
        )?;
        r.barrier();
        let rows: [_; SLOTS as usize] =
            std::array::from_fn(|i| sub(&weighted_base, u32::try_from(i).unwrap() * TEST_M, TEST_M));
        sum_base.record(r, &rows, (&routed_sum_base).into(), TEST_M)?;
        r.barrier();
        sh_down_base.record(r, (&sh_w_buf).into(), (&sh_x_buf).into(), (&sh_out_base).into())?;
        r.barrier();
        sh_dot_base.record(
            r,
            [TEST_M, WIDTH],
            SharedDotInputs {
                routed: (&routed_sum_base).into(),
                shared: (&sh_out_base).into(),
                gate: (&sh_gate_w).into(),
                activation: (&x_buf).into(),
            },
            (&dst_base).into(),
        )
    })
    .unwrap();

    // CPU f64 reference
    let expert_bytes = (TEST_M * (FFN / 256) * 144) as usize;
    let mut want = vec![0.0f64; TEST_M as usize];
    for (s, (&id, &w_s)) in ids_cpu.iter().zip(&rw_cpu).enumerate() {
        let e = usize::try_from(id).unwrap();
        let e_w = &routed_w_cpu[e * expert_bytes..(e + 1) * expert_bytes];
        let e_x = &routed_x_cpu[s * FFN as usize..(s + 1) * FFN as usize];
        let y = ref_ops::matvec(dequant::QType::Q4K, e_w, FFN as usize, TEST_M as usize, e_x).unwrap();
        for (acc, v) in want.iter_mut().zip(y) {
            *acc += f64::from(w_s) * v;
        }
    }
    let sh_y = ref_ops::matvec(
        dequant::QType::Q8_0,
        &sh_w_cpu,
        FFN as usize,
        TEST_M as usize,
        &sh_x_cpu,
    )
    .unwrap();
    for (acc, v) in want.iter_mut().zip(sh_y) {
        *acc += gate_ref[0] * v;
    }

    let got_opt: Vec<f32> = gpu.download(&dst_opt).unwrap();
    let got_base: Vec<f32> = gpu.download(&dst_base).unwrap();
    let base_f64: Vec<f64> = got_base.iter().map(|&v| f64::from(v)).collect();
    qx_ref::compare(&got_opt, &want, 1e-5, 1e-5).assert_ok("moe_down_fuse vs ref", &got_opt, &want);
    qx_ref::compare(&got_opt, &base_f64, 1e-5, 1e-5).assert_ok("moe_down_fuse vs base", &got_opt, &base_f64);

    drop(gpu);
    assert_no_validation_errors();
}

// ---------------------------------------------------------------------------
// Test 3: Prototype 3 (`opt_qsa_qkv_prep` + `opt_qsa_decode_attn_fwht_gate`)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires gfx1100 through cargo xtask test-gpu"]
fn opt_qsa_qkv_prep_and_decode_attn_match_ref_and_baseline() {
    const CAP: u32 = 64;
    const POS: u32 = 17;
    let mut rng = StdRng::seed_from_u64(0x0003_7173_6133);
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();

    let prep_opt = QsaQkvPrep::new(&gpu).unwrap();
    let attn_opt = QsaDecodeAttnFwhtGate::new(&gpu).unwrap();
    let qsa_base = Qsa::new(&gpu).unwrap();
    let norm256 = RmsNorm::new(&gpu, 256, RmsMode::Weighted).unwrap();

    // Seed KV cache cells 0..POS with valid Q8_0 data so attention has real history.
    let mut k_cache_cpu = rand_q8_0(&mut rng, (CAP * 16) as usize);
    let mut v_cache_cpu = rand_q8_0(&mut rng, (CAP * 16) as usize);
    let q_full_cpu = rand_f32(&mut rng, 8192, 0.5);
    let k_proj_cpu = rand_f32(&mut rng, 512, 0.5);
    let v_proj_cpu = rand_f32(&mut rng, 512, 0.5);
    let q_norm_cpu = rand_f32(&mut rng, 256, 1.0);
    let k_norm_cpu = rand_f32(&mut rng, 256, 1.0);
    let pos_cpu = ref_qsa::text_position(POS as i32);
    let row_id_cpu = [POS, 0u32];

    let q_full = upload(&mut gpu, &q_full_cpu);
    let k_proj = upload(&mut gpu, &k_proj_cpu);
    let v_proj = upload(&mut gpu, &v_proj_cpu);
    let q_norm = upload(&mut gpu, &q_norm_cpu);
    let k_norm = upload(&mut gpu, &k_norm_cpu);
    let pos_buf = upload(&mut gpu, &pos_cpu);
    let row_id_buf = upload(&mut gpu, &row_id_cpu);

    let k_cache_opt = upload(&mut gpu, &k_cache_cpu);
    let v_cache_opt = upload(&mut gpu, &v_cache_cpu);
    let k_cache_base = upload(&mut gpu, &k_cache_cpu);
    let v_cache_base = upload(&mut gpu, &v_cache_cpu);
    let q_rot_opt = device_buf(&gpu, 4096 * 4);
    let q_norm_base = device_buf(&gpu, 4096 * 4);
    let q_rope_base = device_buf(&gpu, 4096 * 4);
    let q_rot_base = device_buf(&gpu, 4096 * 4);
    let k_norm_base = device_buf(&gpu, 512 * 4);
    let k_rope_base = device_buf(&gpu, 512 * 4);
    let k_rot_base = device_buf(&gpu, 512 * 4);
    let v_rot_base = device_buf(&gpu, 512 * 4);

    // Run fused QsaQkvPrep vs 9-dispatch ported baseline
    gpu.run(|r| {
        prep_opt
            .record(
                r,
                CAP,
                QsaQkvPrepBuffers {
                    q_full: (&q_full).into(),
                    k_proj: (&k_proj).into(),
                    v_proj: (&v_proj).into(),
                    q_norm: (&q_norm).into(),
                    k_norm: (&k_norm).into(),
                    pos: (&pos_buf).into(),
                    row_id: (&row_id_buf).into(),
                    q_rot: (&q_rot_opt).into(),
                    k_cache: (&k_cache_opt).into(),
                    v_cache: (&v_cache_opt).into(),
                },
            )
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
        r.barrier();
        let q_view = View {
            strides: [1, 512, 8192, 8192],
            ..view((&q_full).into(), 256, 16)
        };
        norm256.record(
            r,
            q_view,
            Some(view((&q_norm).into(), 256, 1)),
            None,
            view((&q_norm_base).into(), 256, 16),
            EPS,
        )?;
        r.barrier();
        qsa_base
            .rope(
                r,
                (&q_norm_base).into(),
                (&pos_buf).into(),
                (&q_rope_base).into(),
                256,
                16,
                1,
            )
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
        r.barrier();
        qsa_base
            .hadamard(r, (&q_rope_base).into(), (&q_rot_base).into(), 256, 16)
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
        r.barrier();
        norm256.record(
            r,
            view((&k_proj).into(), 256, 2),
            Some(view((&k_norm).into(), 256, 1)),
            None,
            view((&k_norm_base).into(), 256, 2),
            EPS,
        )?;
        r.barrier();
        qsa_base
            .rope(
                r,
                (&k_norm_base).into(),
                (&pos_buf).into(),
                (&k_rope_base).into(),
                256,
                2,
                1,
            )
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
        r.barrier();
        qsa_base
            .hadamard(r, (&k_rope_base).into(), (&k_rot_base).into(), 256, 2)
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
        r.barrier();
        qsa_base
            .hadamard(r, (&v_proj).into(), (&v_rot_base).into(), 64, 8)
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
        r.barrier();
        let kv_write = CacheWrite {
            width: 512,
            rows: 1,
            capacity: CAP,
            stride_blocks: 16,
            offset_blocks: 0,
        };
        qsa_base
            .set_rows(
                r,
                (&k_rot_base).into(),
                CacheIndices::I64((&row_id_buf).into()),
                (&k_cache_base).into(),
                kv_write,
            )
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
        qsa_base
            .set_rows(
                r,
                (&v_rot_base).into(),
                CacheIndices::I64((&row_id_buf).into()),
                (&v_cache_base).into(),
                kv_write,
            )
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))
    })
    .unwrap();

    let got_q_opt: Vec<f32> = gpu.download(&q_rot_opt).unwrap();
    let got_q_base: Vec<f32> = gpu.download(&q_rot_base).unwrap();
    let q_base_f64: Vec<f64> = got_q_base.iter().map(|&v| f64::from(v)).collect();
    qx_ref::compare(&got_q_opt, &q_base_f64, 2e-6, 2e-5).assert_ok(
        "qsa_qkv_prep q_rot vs base",
        &got_q_opt,
        &q_base_f64,
    );

    let k_opt_bytes: Vec<u8> = gpu.download(&k_cache_opt).unwrap();
    let k_base_bytes: Vec<u8> = gpu.download(&k_cache_base).unwrap();
    let v_opt_bytes: Vec<u8> = gpu.download(&v_cache_opt).unwrap();
    let v_base_bytes: Vec<u8> = gpu.download(&v_cache_base).unwrap();
    k_cache_cpu.copy_from_slice(&k_opt_bytes);
    v_cache_cpu.copy_from_slice(&v_opt_bytes);
    assert_eq!(
        k_opt_bytes, k_base_bytes,
        "qsa_qkv_prep K cache must be byte-exact"
    );
    assert_eq!(
        v_opt_bytes, v_base_bytes,
        "qsa_qkv_prep V cache must be byte-exact"
    );

    // --- 3B: QsaDecodeAttnFwhtGate (both DenseCausal and sparse CellList) vs qx-ref ---
    let dst_dense = device_buf(&gpu, 4096 * 4);
    let dst_sparse = device_buf(&gpu, 4096 * 4);
    let sparse_cells_cpu: Vec<i32> = (0..=POS as i32).chain(std::iter::repeat_n(-1, 14)).collect();
    let sparse_cells = upload(&mut gpu, &sparse_cells_cpu);

    gpu.run(|r| {
        attn_opt
            .record(
                r,
                CAP,
                QsaDecodeSelection::DenseCausal { n_cells: POS + 1 },
                QsaDecodeAttnBuffers {
                    q_rot: (&q_rot_opt).into(),
                    k_cache: (&k_cache_opt).into(),
                    v_cache: (&v_cache_opt).into(),
                    q_full: (&q_full).into(),
                    dst: (&dst_dense).into(),
                },
            )
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
        attn_opt
            .record(
                r,
                CAP,
                QsaDecodeSelection::CellList {
                    cells: (&sparse_cells).into(),
                    n_slots: u32::try_from(sparse_cells_cpu.len()).unwrap(),
                },
                QsaDecodeAttnBuffers {
                    q_rot: (&q_rot_opt).into(),
                    k_cache: (&k_cache_opt).into(),
                    v_cache: (&v_cache_opt).into(),
                    q_full: (&q_full).into(),
                    dst: (&dst_sparse).into(),
                },
            )
            .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))
    })
    .unwrap();

    // CPU reference: dequantize K/V caches, run f64 attention -> inv FWHT(64) -> sigmoid gate
    let mut keys_f32 = vec![0.0f32; (CAP * 512) as usize];
    let mut vals_f32 = vec![0.0f32; (CAP * 512) as usize];
    dequant::dequantize_row(dequant::QType::Q8_0, &k_cache_cpu, &mut keys_f32).unwrap();
    dequant::dequantize_row(dequant::QType::Q8_0, &v_cache_cpu, &mut vals_f32).unwrap();
    let causal_mask: Vec<qx_ref::f16> = (0..CAP)
        .map(|c| {
            if c <= POS {
                qx_ref::f16::ZERO
            } else {
                qx_ref::f16::NEG_INFINITY
            }
        })
        .collect();
    let attn_ref: Vec<f32> = ref_qsa::attention(
        &got_q_opt,
        &keys_f32,
        &vals_f32,
        ref_qsa::Selection::Mask(&causal_mask),
        None,
        ref_qsa::Attention::F32Inputs,
    )
    .into_iter()
    .map(to_f32)
    .collect();
    let inv_fwht: Vec<f32> = ref_qsa::hadamard(&attn_ref, 64).into_iter().map(to_f32).collect();
    let (_q_split, gate_split) = ref_qsa::split_query_gate(&q_full_cpu);
    let gate_sig: Vec<f32> = ref_qsa::gate_sigmoid(&gate_split)
        .into_iter()
        .map(to_f32)
        .collect();
    let want = ref_qsa::apply_gate(&inv_fwht, &gate_sig);

    let got_dense: Vec<f32> = gpu.download(&dst_dense).unwrap();
    let got_sparse: Vec<f32> = gpu.download(&dst_sparse).unwrap();
    qx_ref::compare(&got_dense, &want, 1e-5, 1e-4).assert_ok(
        "qsa_decode_attn dense vs ref",
        &got_dense,
        &want,
    );
    assert_eq!(
        got_dense, got_sparse,
        "dense causal and equivalent cell-list outputs must match"
    );

    drop(gpu);
    assert_no_validation_errors();
}

// ---------------------------------------------------------------------------
// Test 4: Warm single-submit replay timing (run with --no-validation)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires gfx1100 through cargo xtask test-gpu --no-validation --test opt_gpu opt_warm_replay_timing"]
fn opt_warm_replay_timing() {
    const REPS: usize = 64;
    const KV: u32 = 256;
    let mut rng = StdRng::seed_from_u64(0x0004_7469_6D65);
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let warmup = Warmup::new(&mut gpu);
    warmup.spin(&mut gpu);

    // 1. GDN megakernel vs 5-dispatch baseline
    let mega = GdnMegaStep::new(&gpu).unwrap();
    let concat = Concat::new(&gpu).unwrap();
    let copy = UnaryKernel::new(&gpu, Unary::CopyF32, false).unwrap();
    let conv = SsmConv::new(&gpu, true).unwrap();
    let scan = Gdn::new(&gpu, true).unwrap();
    let norm = RmsNorm::new(&gpu, 128, RmsMode::SigmoidGate).unwrap();

    let qkvz = upload(&mut gpu, &rand_f32(&mut rng, QKVZ as usize, 0.25));
    let conv_w = upload(&mut gpu, &rand_f32(&mut rng, 4 * QKV as usize, 0.25));
    let ba = upload(&mut gpu, &rand_f32(&mut rng, 64, 0.25));
    let dt = upload(&mut gpu, &rand_f32(&mut rng, 32, 0.25));
    let ssm_a = upload(&mut gpu, &[-0.5f32; 32]);
    let gamma = upload(&mut gpu, &[1.0f32; 128]);
    let state = device_buf(&gpu, (ref_gdn::STATE_LEN as u64) * 4);
    let conv_ring = device_buf(&gpu, GdnMegaStep::CONV_RING_BYTES);
    let gdn_scratch = device_buf(&gpu, GdnMegaStep::SCRATCH_BYTES);
    let gdn_out = device_buf(&gpu, 4096 * 4);
    let hist = device_buf(&gpu, 3 * u64::from(QKV) * 4);
    let padded = device_buf(&gpu, 4 * u64::from(QKV) * 4);
    let convolved = device_buf(&gpu, u64::from(QKV) * 4);
    let scanned = device_buf(&gpu, 4096 * 4);
    gpu.run(|r| {
        r.fill(&state, 0)?;
        r.fill(&conv_ring, 0)?;
        r.fill(&gdn_scratch, 0)?;
        r.fill(&hist, 0)
    })
    .unwrap();

    let position = Buffer::new(&gpu, 4, MemoryKind::DeviceMapped).unwrap();
    let mut gdn_base_us = Vec::new();
    let mut gdn_opt_us = Vec::new();
    for rep in 0..REPS + 4 {
        position.write(0, &[u32::try_from(rep).unwrap()]).unwrap();
        let report = gpu
            .run(|r| {
                r.timestamp("b0")?;
                let hv = view((&hist).into(), 3, QKV);
                let cv = View {
                    strides: [QKV, 1, QKV, QKV],
                    ..view((&qkvz).into(), 1, QKV)
                };
                let pv = view((&padded).into(), 4, QKV);
                concat.record(r, hv, cv, pv)?;
                r.barrier();
                copy.record(
                    r,
                    View {
                        shape: [3, QKV, 1, 1],
                        offset: 1,
                        ..pv
                    },
                    hv,
                )?;
                r.barrier();
                conv.record(r, (&padded).into(), (&conv_w).into(), (&convolved).into(), 1)?;
                r.barrier();
                scan.record(
                    r,
                    GdnInputs {
                        q: view(sub(&convolved, 0, 2048), 128, 16),
                        k: view(sub(&convolved, 2048, 2048), 128, 16),
                        v: view(sub(&convolved, 4096, 4096), 128, 32),
                        beta: view(sub(&ba, 0, 32), 1, 32),
                        decay: view(sub(&ba, 32, 32), 1, 32),
                        state: (&state).into(),
                    },
                    Some(GdnPreWeights {
                        dt: (&dt).into(),
                        a: (&ssm_a).into(),
                    }),
                    (&scanned).into(),
                    StateOutput::Cache((&state).into()),
                    1,
                )?;
                r.barrier();
                norm.record(
                    r,
                    view((&scanned).into(), 128, 32),
                    Some(view((&gamma).into(), 128, 1)),
                    Some(view(sub(&qkvz, 8192, 4096), 128, 32)),
                    view((&gdn_out).into(), 128, 32),
                    EPS,
                )?;
                r.barrier();
                r.timestamp("b1")?;
                mega.record(
                    r,
                    (&position).into(),
                    GdnMegaBuffers {
                        qkvz: (&qkvz).into(),
                        conv_w: (&conv_w).into(),
                        conv_ring: (&conv_ring).into(),
                        beta_alpha: (&ba).into(),
                        dt_bias: (&dt).into(),
                        ssm_a: (&ssm_a).into(),
                        gamma: (&gamma).into(),
                        state: (&state).into(),
                        scratch: (&gdn_scratch).into(),
                        out_norm: (&gdn_out).into(),
                    },
                )
                .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                r.timestamp("o1")
            })
            .unwrap();
        if rep >= 4 {
            gdn_base_us.push(report.span_ns("b0", "b1").unwrap() / 1e3);
            gdn_opt_us.push(report.span_ns("b1", "o1").unwrap() / 1e3);
        }
    }
    println!(
        "opt_timing\tgdn_step\tbase={:.2}us\topt={:.2}us\tsaved={:.2}us",
        median(gdn_base_us.clone()),
        median(gdn_opt_us.clone()),
        median(gdn_base_us) - median(gdn_opt_us),
    );

    // 2. MoE router + concurrent shared_glu + fused down vs ported baseline (full M=2048, 256 experts)
    let router_opt = MoeRouterQ8::new(&gpu).unwrap();
    let down_opt = MoeDownSharedFuse::new(&gpu).unwrap();
    let router_base = RouterTop8::new(&gpu).unwrap();
    let quant_base = QuantizeQ8_1::new(&gpu).unwrap();
    let shared_glu = SharedGlu::new(
        &gpu,
        MatrixShape {
            m: FFN,
            k: WIDTH,
            n: 1,
        },
    )
    .unwrap();
    let down_base = Indexed::new(
        &gpu,
        ExpertShape {
            matrix: MatrixShape {
                m: WIDTH,
                k: FFN,
                n: 1,
            },
            experts: EXPERTS,
            slots: SLOTS,
            input_rows: SLOTS,
            id_stride: SLOTS,
        },
        GgmlType::from_id(12).unwrap(),
    )
    .unwrap();
    let sum_base = MultiAdd::new(&gpu, SLOTS as usize).unwrap();
    let sh_down_base = Dense::new(
        &gpu,
        MatrixShape {
            m: WIDTH,
            k: FFN,
            n: 1,
        },
        GgmlType::Q8_0,
    )
    .unwrap();
    let sh_dot_base = SharedDotAdd::new(&gpu).unwrap();

    let router_w = upload(&mut gpu, &rand_f32(&mut rng, (EXPERTS * WIDTH) as usize, 0.1));
    let x_ffn = upload(&mut gpu, &rand_f32(&mut rng, WIDTH as usize, 0.5));
    let sh_gate_w = upload(&mut gpu, &rand_f32(&mut rng, WIDTH as usize, 0.1));
    let sh_g_w = upload(&mut gpu, &rand_q8_0(&mut rng, (FFN * (WIDTH / 32)) as usize));
    let sh_u_w = upload(&mut gpu, &rand_q8_0(&mut rng, (FFN * (WIDTH / 32)) as usize));
    let sh_d_w = upload(&mut gpu, &rand_q8_0(&mut rng, (WIDTH * (FFN / 32)) as usize));
    // 151 MB Q4_K down_exps buffer (one full layer)
    let down_exps = device_buf(&gpu, u64::from(EXPERTS * WIDTH * (FFN / 256)) * 144);
    let routed_glu_buf = upload(&mut gpu, &rand_f32(&mut rng, (SLOTS * FFN) as usize, 0.5));
    let rw_buf = device_buf(&gpu, u64::from(SLOTS) * 4);
    let ids_buf = device_buf(&gpu, u64::from(EXPERTS) * 4);
    let q8_buf = device_buf(&gpu, q8_1_bytes(WIDTH));
    let sh_gate_buf = device_buf(&gpu, 4);
    let sh_hidden = device_buf(&gpu, u64::from(FFN) * 4);
    let r_scratch = device_buf(&gpu, MoeRouterQ8::SCRATCH_BYTES.max(RouterTop8::SCRATCH_BYTES));
    let weighted = device_buf(&gpu, u64::from(WIDTH * SLOTS) * 4);
    let routed_sum = device_buf(&gpu, u64::from(WIDTH) * 4);
    let sh_out = device_buf(&gpu, u64::from(WIDTH) * 4);
    let ffn_out = device_buf(&gpu, u64::from(WIDTH) * 4);
    gpu.run(|r| {
        r.fill(&down_exps, 0)?;
        r.fill(&r_scratch, 0)
    })
    .unwrap();

    let mut moe_base_us = Vec::new();
    let mut moe_opt_us = Vec::new();
    for rep in 0..REPS + 4 {
        let report = gpu
            .run(|r| {
                r.timestamp("b0")?;
                router_base.record(
                    r,
                    WIDTH,
                    (&router_w).into(),
                    (&x_ffn).into(),
                    RouterOutputs {
                        weights: (&rw_buf).into(),
                        ids: (&ids_buf).into(),
                        scratch: (&r_scratch).into(),
                    },
                )?;
                r.barrier();
                quant_base.record(r, (&x_ffn).into(), (&q8_buf).into(), WIDTH)?;
                r.barrier();
                shared_glu.record(
                    r,
                    (&sh_g_w).into(),
                    (&sh_u_w).into(),
                    (&x_ffn).into(),
                    (&sh_hidden).into(),
                )?;
                r.barrier();
                down_base.record(
                    r,
                    (&down_exps).into(),
                    (&routed_glu_buf).into(),
                    ExpertRoutes {
                        ids: (&ids_buf).into(),
                        weights: Some((&rw_buf).into()),
                    },
                    (&weighted).into(),
                )?;
                r.barrier();
                let rows: [_; SLOTS as usize] =
                    std::array::from_fn(|i| sub(&weighted, u32::try_from(i).unwrap() * WIDTH, WIDTH));
                sum_base.record(r, &rows, (&routed_sum).into(), WIDTH)?;
                r.barrier();
                sh_down_base.record(r, (&sh_d_w).into(), (&sh_hidden).into(), (&sh_out).into())?;
                r.barrier();
                sh_dot_base.record(
                    r,
                    [WIDTH, WIDTH],
                    SharedDotInputs {
                        routed: (&routed_sum).into(),
                        shared: (&sh_out).into(),
                        gate: (&sh_gate_w).into(),
                        activation: (&x_ffn).into(),
                    },
                    (&ffn_out).into(),
                )?;
                r.barrier();
                r.timestamp("b1")?;
                // Optimized: barrier-free Stage 1 (router+q8+sh_gate // shared_glu) + fused Stage 3 down
                router_opt
                    .record(
                        r,
                        MoeRouterQ8Buffers {
                            router_w: (&router_w).into(),
                            x: (&x_ffn).into(),
                            shared_gate_w: (&sh_gate_w).into(),
                            route_weights: (&rw_buf).into(),
                            route_ids: (&ids_buf).into(),
                            x_q8_1: (&q8_buf).into(),
                            shared_gate_out: (&sh_gate_buf).into(),
                            scratch: (&r_scratch).into(),
                        },
                    )
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                shared_glu.record(
                    r,
                    (&sh_g_w).into(),
                    (&sh_u_w).into(),
                    (&x_ffn).into(),
                    (&sh_hidden).into(),
                )?;
                r.barrier();
                down_opt
                    .record(
                        r,
                        WIDTH,
                        EXPERTS,
                        MoeDownSharedBuffers {
                            routed_w: (&down_exps).into(),
                            routed_x: (&routed_glu_buf).into(),
                            route_ids: (&ids_buf).into(),
                            route_weights: (&rw_buf).into(),
                            shared_w: (&sh_d_w).into(),
                            shared_x: (&sh_hidden).into(),
                            shared_gate: (&sh_gate_buf).into(),
                            dst: (&ffn_out).into(),
                        },
                    )
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                r.timestamp("o1")
            })
            .unwrap();
        if rep >= 4 {
            moe_base_us.push(report.span_ns("b0", "b1").unwrap() / 1e3);
            moe_opt_us.push(report.span_ns("b1", "o1").unwrap() / 1e3);
        }
    }
    println!(
        "opt_timing\tmoe_excl_rglu\tbase={:.2}us\topt={:.2}us\tsaved={:.2}us",
        median(moe_base_us.clone()),
        median(moe_opt_us.clone()),
        median(moe_base_us) - median(moe_opt_us),
    );

    // 3. QSA prep + decode attn/inv-FWHT/gate vs ported baseline (KV=256)
    let prep_opt = QsaQkvPrep::new(&gpu).unwrap();
    let attn_opt = QsaDecodeAttnFwhtGate::new(&gpu).unwrap();
    let qsa_base = Qsa::new(&gpu).unwrap();
    let flash_base = FlashAttention::new(&gpu, 1, KV, AttentionSelection::DenseMask).unwrap();
    let norm256 = RmsNorm::new(&gpu, 256, RmsMode::Weighted).unwrap();
    let strided_copy = UnaryKernel::new(&gpu, Unary::CopyF32, false).unwrap();

    let q_full = upload(&mut gpu, &rand_f32(&mut rng, 8192, 0.25));
    let k_proj = upload(&mut gpu, &rand_f32(&mut rng, 512, 0.25));
    let v_proj = upload(&mut gpu, &rand_f32(&mut rng, 512, 0.25));
    let q_norm = upload(&mut gpu, &vec![1.0f32; 256]);
    let k_norm = upload(&mut gpu, &vec![1.0f32; 256]);
    let pos_buf = upload(&mut gpu, &ref_qsa::text_position(32));
    let row_id = upload(&mut gpu, &[32u32, 0]);
    let k_cache = device_buf(&gpu, u64::from(KV * 16 * 34));
    let v_cache = device_buf(&gpu, u64::from(KV * 16 * 34));
    let mask = upload(&mut gpu, &vec![0u16; KV as usize]);
    let fa_scratch = device_buf(&gpu, flash_base.scratch_bytes().max(4));
    let q_tmp = device_buf(&gpu, 4096 * 4);
    let q_rope = device_buf(&gpu, 4096 * 4);
    let q_rot = device_buf(&gpu, 4096 * 4);
    let k_tmp = device_buf(&gpu, 512 * 4);
    let k_rope = device_buf(&gpu, 512 * 4);
    let k_rot = device_buf(&gpu, 512 * 4);
    let v_rot = device_buf(&gpu, 512 * 4);
    let gate_buf = device_buf(&gpu, 4096 * 4);
    let sig_buf = device_buf(&gpu, 4096 * 4);
    let attn_out = device_buf(&gpu, 4096 * 4);
    let inv_out = device_buf(&gpu, 4096 * 4);
    let gated_out = device_buf(&gpu, 4096 * 4);
    gpu.run(|r| {
        r.fill(&k_cache, 0)?;
        r.fill(&v_cache, 0)
    })
    .unwrap();

    let mut qsa_base_us = Vec::new();
    let mut qsa_opt_us = Vec::new();
    for rep in 0..REPS + 4 {
        let report = gpu
            .run(|r| {
                r.timestamp("b0")?;
                let q_view = View {
                    strides: [1, 512, 8192, 8192],
                    ..view((&q_full).into(), 256, 16)
                };
                let g_view = View {
                    offset: 256,
                    ..q_view
                };
                norm256.record(
                    r,
                    q_view,
                    Some(view((&q_norm).into(), 256, 1)),
                    None,
                    view((&q_tmp).into(), 256, 16),
                    EPS,
                )?;
                r.barrier();
                qsa_base
                    .rope(
                        r,
                        (&q_tmp).into(),
                        (&pos_buf).into(),
                        (&q_rope).into(),
                        256,
                        16,
                        1,
                    )
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                qsa_base
                    .hadamard(r, (&q_rope).into(), (&q_rot).into(), 256, 16)
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                norm256.record(
                    r,
                    view((&k_proj).into(), 256, 2),
                    Some(view((&k_norm).into(), 256, 1)),
                    None,
                    view((&k_tmp).into(), 256, 2),
                    EPS,
                )?;
                r.barrier();
                qsa_base
                    .rope(r, (&k_tmp).into(), (&pos_buf).into(), (&k_rope).into(), 256, 2, 1)
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                qsa_base
                    .hadamard(r, (&k_rope).into(), (&k_rot).into(), 256, 2)
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                qsa_base
                    .hadamard(r, (&v_proj).into(), (&v_rot).into(), 64, 8)
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                let kv_w = CacheWrite {
                    width: 512,
                    rows: 1,
                    capacity: KV,
                    stride_blocks: 16,
                    offset_blocks: 0,
                };
                qsa_base
                    .set_rows(
                        r,
                        (&k_rot).into(),
                        CacheIndices::I64((&row_id).into()),
                        (&k_cache).into(),
                        kv_w,
                    )
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                qsa_base
                    .set_rows(
                        r,
                        (&v_rot).into(),
                        CacheIndices::I64((&row_id).into()),
                        (&v_cache).into(),
                        kv_w,
                    )
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                strided_copy.record(r, g_view, view((&gate_buf).into(), 256, 16))?;
                r.barrier();
                qsa_base
                    .gate_sigmoid(r, (&gate_buf).into(), (&sig_buf).into(), 1)
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                flash_base
                    .dispatch(
                        r,
                        (&q_rot).into(),
                        (&k_cache).into(),
                        (&v_cache).into(),
                        (&mask).into(),
                        (&fa_scratch).into(),
                        (&attn_out).into(),
                    )
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                qsa_base
                    .hadamard(r, (&attn_out).into(), (&inv_out).into(), 64, 64)
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                qsa_base
                    .gate_mul(r, (&sig_buf).into(), (&inv_out).into(), (&gated_out).into(), 1)
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                r.timestamp("b1")?;
                // Optimized: 2 dispatches (opt_qsa_qkv_prep + opt_qsa_decode_attn_fwht_gate)
                prep_opt
                    .record(
                        r,
                        KV,
                        QsaQkvPrepBuffers {
                            q_full: (&q_full).into(),
                            k_proj: (&k_proj).into(),
                            v_proj: (&v_proj).into(),
                            q_norm: (&q_norm).into(),
                            k_norm: (&k_norm).into(),
                            pos: (&pos_buf).into(),
                            row_id: (&row_id).into(),
                            q_rot: (&q_rot).into(),
                            k_cache: (&k_cache).into(),
                            v_cache: (&v_cache).into(),
                        },
                    )
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                attn_opt
                    .record(
                        r,
                        KV,
                        QsaDecodeSelection::DenseCausal { n_cells: KV },
                        QsaDecodeAttnBuffers {
                            q_rot: (&q_rot).into(),
                            k_cache: (&k_cache).into(),
                            v_cache: (&v_cache).into(),
                            q_full: (&q_full).into(),
                            dst: (&gated_out).into(),
                        },
                    )
                    .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                r.barrier();
                r.timestamp("o1")
            })
            .unwrap();
        if rep >= 4 {
            qsa_base_us.push(report.span_ns("b0", "b1").unwrap() / 1e3);
            qsa_opt_us.push(report.span_ns("b1", "o1").unwrap() / 1e3);
        }
    }
    println!(
        "opt_timing\tqsa_prep_attn\tbase={:.2}us\topt={:.2}us\tsaved={:.2}us",
        median(qsa_base_us.clone()),
        median(qsa_opt_us.clone()),
        median(qsa_base_us) - median(qsa_opt_us),
    );

    drop(gpu);
    assert_no_validation_errors();
}

#[path = "opt/oracle.rs"]
mod oracle;
