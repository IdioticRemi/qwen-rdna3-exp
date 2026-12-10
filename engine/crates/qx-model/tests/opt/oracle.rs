use super::*;
use qx_gguf::MappedModel;
use qx_model::weights::GpuTensor;
use qx_oracle::{Dump, TensorEntry};
use qx_vk::{Recorder, Result};
use std::path::Path;

fn dump(case: &str) -> Dump {
    Dump::open(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../bench_results/engine/oracle")
            .join(case),
    )
    .unwrap()
}

struct Layer<'a> {
    dump: &'a Dump,
    step: u32,
    id: u32,
}

impl Layer<'_> {
    fn named(&self, stem: &str, op: &str) -> &TensorEntry {
        self.entry(&format!("{stem}-{}", self.id), op)
    }

    fn entry(&self, name: &str, op: &str) -> &TensorEntry {
        let seq = self
            .dump
            .find(self.step, name)
            .find(|e| e.op == op)
            .unwrap_or_else(|| panic!("missing step {} {name} {op}", self.step))
            .seq;
        self.dump.entry(self.step, seq).unwrap()
    }

    fn src<'a>(&'a self, node: &'a TensorEntry, slot: usize) -> &'a TensorEntry {
        self.dump
            .srcs(node)
            .nth(slot)
            .and_then(|(_, e)| e)
            .unwrap_or_else(|| panic!("missing source {slot} of {}", node.name))
    }

    fn floats(&self, node: &TensorEntry) -> Vec<f32> {
        self.dump.read_f32(node).unwrap()
    }

    fn input(&self, gpu: &mut Gpu, stem: &str, op: &str) -> Buffer {
        upload(gpu, &self.floats(self.named(stem, op)))
    }
}

fn weight(gpu: &mut Gpu, model: &MappedModel, id: u32, stem: &str) -> GpuTensor {
    GpuTensor::upload(gpu, model, &format!("blk.{id}.{stem}")).unwrap()
}

fn words(gpu: &Gpu, n: u32) -> Buffer {
    device_buf(gpu, u64::from(n) * 4)
}

fn vk<T>(r: anyhow::Result<T>) -> Result<T> {
    r.map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))
}

fn metric(label: &str, got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut sqerr, mut norm, mut found, mut dot) = (0.0, 0.0, 0.0, 0.0);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (f64::from(g), f64::from(w));
        assert!(g.is_finite() && w.is_finite(), "{label}");
        sqerr += (g - w).powi(2);
        norm += w * w;
        found += g * g;
        dot += g * w;
    }
    let nerr = (sqerr / norm).sqrt();
    let cosine = dot / (norm * found).sqrt();
    println!("metric\t{label}\t{nerr:.9e}\t{cosine:.12}");
    assert!(cosine >= 0.99999, "{label}: cosine {cosine}");
    nerr
}

fn exact_metric(label: &str, got: &[f32], want: &[f32]) {
    metric(label, got, want);
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(got),
        bytemuck::cast_slice::<_, u8>(want),
        "{label}",
    );
}

fn read(gpu: &mut Gpu, buf: &Buffer) -> Vec<f32> {
    gpu.download(buf).unwrap()
}

fn bits(gpu: &mut Gpu, bufs: &[&Buffer]) -> Vec<Vec<u8>> {
    bufs.iter().map(|b| gpu.download(b).unwrap()).collect()
}

struct GdnBaseline {
    concat: Concat,
    copy: UnaryKernel,
    conv: SsmConv,
    scan: Gdn,
    norm: RmsNorm,
    hist: Buffer,
    state: Buffer,
    padded: Buffer,
    convolved: Buffer,
    scanned: Buffer,
    dst: Buffer,
}

impl GdnBaseline {
    fn new(gpu: &mut Gpu, hist: &[f32], state: &[f32]) -> Self {
        Self {
            concat: Concat::new(gpu).unwrap(),
            copy: UnaryKernel::new(gpu, Unary::CopyF32, false).unwrap(),
            conv: SsmConv::new(gpu, true).unwrap(),
            scan: Gdn::new(gpu, true).unwrap(),
            norm: RmsNorm::new(gpu, 128, RmsMode::SigmoidGate).unwrap(),
            hist: upload(gpu, hist),
            state: upload(gpu, state),
            padded: words(gpu, 4 * QKV),
            convolved: words(gpu, QKV),
            scanned: words(gpu, 4096),
            dst: words(gpu, 4096),
        }
    }

    fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        b: GdnMegaBuffers<'a>,
        qkvz: &'a Buffer,
        ba: &'a Buffer,
    ) -> Result<()> {
        let hist = view((&self.hist).into(), 3, QKV);
        let current = View {
            strides: [QKV, 1, QKV, QKV],
            ..view(b.qkvz, 1, QKV)
        };
        let padded = view((&self.padded).into(), 4, QKV);
        self.concat.record(r, hist, current, padded)?;
        r.barrier();
        self.copy.record(
            r,
            View {
                shape: [3, QKV, 1, 1],
                offset: 1,
                ..padded
            },
            hist,
        )?;
        r.barrier();
        self.conv
            .record(r, (&self.padded).into(), b.conv_w, (&self.convolved).into(), 1)?;
        r.barrier();
        let state = (&self.state).into();
        self.scan.record(
            r,
            GdnInputs {
                q: view(sub(&self.convolved, 0, 2048), 128, 16),
                k: view(sub(&self.convolved, 2048, 2048), 128, 16),
                v: view(sub(&self.convolved, 4096, 4096), 128, 32),
                beta: view(sub(ba, 0, 32), 1, 32),
                decay: view(sub(ba, 32, 32), 1, 32),
                state,
            },
            Some(GdnPreWeights {
                dt: b.dt_bias,
                a: b.ssm_a,
            }),
            (&self.scanned).into(),
            StateOutput::Cache(state),
            1,
        )?;
        r.barrier();
        self.norm.record(
            r,
            view((&self.scanned).into(), 128, 32),
            Some(view(b.gamma, 128, 1)),
            Some(view(sub(qkvz, QKV, 4096), 128, 32)),
            view((&self.dst).into(), 128, 32),
            EPS,
        )
    }
}

#[test]
#[ignore = "requires gfx1100 and short oracle through cargo xtask test-gpu"]
fn opt_oracle_gdn() {
    let dump = dump("short");
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let mega = GdnMegaStep::new(&gpu).unwrap();
    for id in [0, 10, 38] {
        let first = Layer {
            dump: &dump,
            step: 1,
            id,
        };
        let init_state = first.floats(first.named("state_predelta", "RESHAPE"));
        let init_hist = first.floats(first.named("conv_state_at", "RESHAPE"));
        let conv = weight(&mut gpu, &model, id, "ssm_conv1d.weight");
        let dt = weight(&mut gpu, &model, id, "ssm_dt.bias");
        let a = weight(&mut gpu, &model, id, "ssm_a");
        let gamma = weight(&mut gpu, &model, id, "ssm_norm.weight");
        let mut state = upload(&mut gpu, &init_state);
        let mut ring_data = vec![0.0; 4 * QKV as usize];
        for (c, h) in init_hist.as_chunks::<3>().0.iter().enumerate() {
            for j in 0..3 {
                ring_data[(j + 1) * QKV as usize + c] = h[j];
            }
        }
        let mut ring = upload(&mut gpu, &ring_data);
        let scratch = upload(
            &mut gpu,
            &vec![0u8; usize::try_from(GdnMegaStep::SCRATCH_BYTES).unwrap()],
        );
        let out = words(&gpu, 4096);
        let base = GdnBaseline::new(&mut gpu, &init_hist, &init_state);
        for step in 1..=8 {
            let l = Layer { step, ..first };
            let qkvz = l.input(&mut gpu, "linear_attn_qkvz", "MUL_MAT");
            let ba = l.input(&mut gpu, "beta_alpha", "MUL_MAT");
            let state_want = l.floats(l.named("new_state", "VIEW"));
            let want = l.floats(l.named("final_output", "RESHAPE"));
            let mut first_bits = Vec::new();
            for run in 0..if step == 1 { 20 } else { 1 } {
                if run > 0 {
                    gpu.upload(&mut state, &init_state).unwrap();
                    gpu.upload(&mut ring, &ring_data).unwrap();
                }
                let b = GdnMegaBuffers {
                    qkvz: (&qkvz).into(),
                    beta_alpha: (&ba).into(),
                    conv_w: conv.all(),
                    conv_ring: (&ring).into(),
                    dt_bias: dt.all(),
                    ssm_a: a.all(),
                    gamma: gamma.all(),
                    state: (&state).into(),
                    scratch: (&scratch).into(),
                    out_norm: (&out).into(),
                };
                let position = Buffer::from_slice(&gpu, MemoryKind::DeviceMapped, &[step - 1]).unwrap();
                gpu.run(|r| vk(mega.record(r, (&position).into(), b))).unwrap();
                if run == 0 {
                    gpu.run(|r| base.record(r, b, &qkvz, &ba)).unwrap();
                    for (label, buf, expected) in [
                        ("opt_state", &state, &state_want),
                        ("base_state", &base.state, &state_want),
                        ("opt_out", &out, &want),
                        ("base_out", &base.dst, &want),
                    ] {
                        assert!(
                            metric(
                                &format!("gdn/{id}/{step}/{label}"),
                                &read(&mut gpu, buf),
                                expected
                            ) <= 1e-5
                        );
                    }
                }
                if step == 1 {
                    let actual = bits(&mut gpu, &[&state, &out, &ring, &scratch]);
                    if run == 0 {
                        first_bits = actual;
                    } else {
                        assert_eq!(actual, first_bits, "GDN layer {id} run {run}");
                    }
                }
            }
        }
        println!("determinism\tgdn/{id}\t20/20");
    }
    drop(gpu);
    assert_no_validation_errors();
}

#[test]
#[ignore = "requires gfx1100 and short oracle through cargo xtask test-gpu"]
fn opt_oracle_moe() {
    let dump = dump("short");
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let router = MoeRouterQ8::new(&gpu).unwrap();
    let down = MoeDownSharedFuse::new(&gpu).unwrap();
    let base_router = RouterTop8::new(&gpu).unwrap();
    let quant = QuantizeQ8_1::new(&gpu).unwrap();
    let base_down = Indexed::new(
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
    let sum = MultiAdd::new(&gpu, SLOTS as usize).unwrap();
    let shared = Dense::new(
        &gpu,
        MatrixShape {
            m: WIDTH,
            k: FFN,
            n: 1,
        },
        GgmlType::Q8_0,
    )
    .unwrap();
    let dot = SharedDotAdd::new(&gpu).unwrap();
    let ids = words(&gpu, SLOTS);
    let route = words(&gpu, SLOTS);
    let q8 = device_buf(&gpu, q8_1_bytes(WIDTH));
    let gate = words(&gpu, 1);
    let scratch = upload(
        &mut gpu,
        &vec![0u8; usize::try_from(MoeRouterQ8::SCRATCH_BYTES).unwrap()],
    );
    let base_ids = words(&gpu, EXPERTS);
    let base_route = words(&gpu, SLOTS);
    let base_q8 = device_buf(&gpu, q8_1_bytes(WIDTH));
    let base_scratch = upload(
        &mut gpu,
        &vec![0u8; usize::try_from(RouterTop8::SCRATCH_BYTES).unwrap()],
    );
    let weighted = words(&gpu, SLOTS * WIDTH);
    let sum_out = words(&gpu, WIDTH);
    let shared_out = words(&gpu, WIDTH);
    let base_out = words(&gpu, WIDTH);
    let out = words(&gpu, WIDTH);
    for id in [0, 3, 21, 39] {
        let rw = weight(&mut gpu, &model, id, "ffn_gate_inp.weight");
        let gw = weight(&mut gpu, &model, id, "ffn_gate_inp_shexp.weight");
        let dw = weight(&mut gpu, &model, id, "ffn_down_exps.weight");
        let sw = weight(&mut gpu, &model, id, "ffn_down_shexp.weight");
        let mut stress_inputs = Vec::new();
        let mut stress_expected = Vec::new();
        let router_args = MoeRouterQ8Buffers {
            x: (&gate).into(),
            router_w: rw.all(),
            shared_gate_w: gw.all(),
            route_ids: (&ids).into(),
            route_weights: (&route).into(),
            x_q8_1: (&q8).into(),
            shared_gate_out: (&gate).into(),
            scratch: (&scratch).into(),
        };
        for step in 1..=8 {
            let l = Layer {
                dump: &dump,
                step,
                id,
            };
            let x = upload(
                &mut gpu,
                &l.floats(l.src(l.named("ffn_moe_logits", "MUL_MAT"), 1)),
            );
            let routed_x = l.input(&mut gpu, "ffn_moe_swiglu", "SWIGLU");
            let shared_x = l.input(&mut gpu, "ffn_swiglu", "SWIGLU");
            let oracle_ids = dump.read_i32(l.named("ffn_moe_topk", "VIEW")).unwrap();
            let oracle_id_buf = upload(&mut gpu, &oracle_ids);
            let want_route = l.floats(l.named("ffn_moe_weights_norm", "DIV"));
            let want_route_buf = upload(&mut gpu, &want_route);
            let want_gate = l.floats(l.named("shared_expert_gate_sigmoid", "SIGMOID"));
            let want_gate_buf = upload(&mut gpu, &want_gate);
            let want = l.floats(l.named("ffn_out", "ADD"));
            let args = MoeDownSharedBuffers {
                routed_w: dw.all(),
                routed_x: (&routed_x).into(),
                route_ids: (&oracle_id_buf).into(),
                route_weights: (&want_route_buf).into(),
                shared_w: sw.all(),
                shared_x: (&shared_x).into(),
                shared_gate: (&want_gate_buf).into(),
                dst: (&out).into(),
            };
            gpu.run(|r| {
                base_router.record(
                    r,
                    WIDTH,
                    rw.all(),
                    (&x).into(),
                    RouterOutputs {
                        weights: (&base_route).into(),
                        ids: (&base_ids).into(),
                        scratch: (&base_scratch).into(),
                    },
                )?;
                quant.record(r, (&x).into(), (&base_q8).into(), WIDTH)?;
                base_down.record(
                    r,
                    dw.all(),
                    (&routed_x).into(),
                    ExpertRoutes {
                        ids: args.route_ids,
                        weights: Some(args.route_weights),
                    },
                    (&weighted).into(),
                )?;
                shared.record(r, sw.all(), (&shared_x).into(), (&shared_out).into())?;
                r.barrier();
                let rows = std::array::from_fn::<_, { SLOTS as usize }, _>(|i| {
                    sub(&weighted, u32::try_from(i).unwrap() * WIDTH, WIDTH)
                });
                sum.record(r, &rows, (&sum_out).into(), WIDTH)?;
                r.barrier();
                dot.record(
                    r,
                    [WIDTH, WIDTH],
                    SharedDotInputs {
                        routed: (&sum_out).into(),
                        shared: (&shared_out).into(),
                        gate: gw.all(),
                        activation: (&x).into(),
                    },
                    (&base_out).into(),
                )
            })
            .unwrap();
            let mut first_bits = Vec::new();
            for run in 0..if step == 1 { 20 } else { 1 } {
                gpu.run(|r| {
                    vk(router.record(
                        r,
                        MoeRouterQ8Buffers {
                            x: (&x).into(),
                            ..router_args
                        },
                    ))?;
                    vk(down.record(r, WIDTH, EXPERTS, args))
                })
                .unwrap();
                if run == 0 {
                    assert_eq!(
                        gpu.download::<i32>(&ids).unwrap(),
                        oracle_ids,
                        "MoE layer {id} step {step}"
                    );
                    assert_eq!(
                        &gpu.download::<i32>(&base_ids).unwrap()[..SLOTS as usize],
                        oracle_ids
                    );
                    assert_eq!(
                        bits(&mut gpu, &[&q8]),
                        bits(&mut gpu, &[&base_q8]),
                        "Q8_1 bytes layer {id} step {step}"
                    );
                    for (label, buf, expected) in [
                        ("opt_route", &route, &want_route),
                        ("base_route", &base_route, &want_route),
                        ("opt_gate", &gate, &want_gate),
                        ("opt_down", &out, &want),
                        ("base_down", &base_out, &want),
                    ] {
                        assert!(
                            metric(
                                &format!("moe/{id}/{step}/{label}"),
                                &read(&mut gpu, buf),
                                expected
                            ) <= 1e-5
                        );
                    }
                }
                if step == 1 {
                    let actual = bits(&mut gpu, &[&ids, &route, &q8, &gate, &out, &scratch]);
                    if run == 0 {
                        first_bits = actual;
                    } else {
                        assert_eq!(actual, first_bits, "MoE layer {id} run {run}");
                    }
                }
            }
            if step == 1 {
                let mut skip = oracle_ids.clone();
                skip[0] = -1;
                let skip = upload(&mut gpu, &skip);
                let mut invalid = oracle_ids.clone();
                invalid[0] = i32::try_from(EXPERTS).unwrap();
                let invalid = upload(&mut gpu, &invalid);
                gpu.run(|r| {
                    vk(down.record(
                        r,
                        WIDTH,
                        EXPERTS,
                        MoeDownSharedBuffers {
                            route_ids: (&skip).into(),
                            ..args
                        },
                    ))?;
                    vk(down.record(
                        r,
                        WIDTH,
                        EXPERTS,
                        MoeDownSharedBuffers {
                            route_ids: (&invalid).into(),
                            dst: (&base_out).into(),
                            ..args
                        },
                    ))
                })
                .unwrap();
                assert_eq!(bits(&mut gpu, &[&out]), bits(&mut gpu, &[&base_out]));
            }
            if step <= 2 {
                stress_inputs.push(x);
                stress_expected.push(oracle_ids);
            }
        }
        let n = 64;
        let snap_ids = words(&gpu, n * SLOTS);
        for submit in 0..8 {
            gpu.run(|r| {
                for i in 0..n {
                    let x = &stress_inputs[((submit + i) % 2) as usize];
                    vk(router.record(
                        r,
                        MoeRouterQ8Buffers {
                            x: x.into(),
                            ..router_args
                        },
                    ))?;
                    r.barrier();
                    r.copy_range((&ids).into(), sub(&snap_ids, i * SLOTS, SLOTS))?;
                    r.barrier();
                }
                Ok(())
            })
            .unwrap();
            for (i, row) in gpu
                .download::<i32>(&snap_ids)
                .unwrap()
                .as_chunks::<{ SLOTS as usize }>()
                .0
                .iter()
                .enumerate()
            {
                assert_eq!(
                    row.as_slice(),
                    stress_expected[(submit as usize + i) % 2].as_slice(),
                    "router stress {id} submit {submit} dispatch {i}"
                );
            }
            assert_eq!(gpu.download::<u32>(&scratch).unwrap()[256], 0);
        }
        println!("determinism\tmoe/{id}\t20/20\t512 alternating dispatches, 8 submits");
    }
    drop(gpu);
    assert_no_validation_errors();
}

const CACHE_ROW: usize = 16 * 34;

fn cache_node<'a>(l: &'a Layer<'_>, kind: char) -> &'a TensorEntry {
    l.entry(&format!("cache_{kind}_l{} (view)", l.id), "SET_ROWS")
}

fn cache_bytes(l: &Layer<'_>, kind: char) -> Vec<u8> {
    l.dump.read_raw(cache_node(l, kind)).unwrap()
}

struct AttentionBaseline {
    qsa: Qsa,
    flash: FlashAttention,
    scratch: Buffer,
    raw: Buffer,
    inv: Buffer,
    dst: Buffer,
}

impl AttentionBaseline {
    fn new(gpu: &Gpu, capacity: u32, selection: AttentionSelection) -> Self {
        let flash = FlashAttention::new(gpu, 1, capacity, selection).unwrap();
        Self {
            qsa: Qsa::new(gpu).unwrap(),
            scratch: device_buf(gpu, flash.scratch_bytes().max(4)),
            flash,
            raw: words(gpu, 4096),
            inv: words(gpu, 4096),
            dst: words(gpu, 4096),
        }
    }

    fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        b: QsaDecodeAttnBuffers<'a>,
        selector: &'a Buffer,
        sigmoid: &'a Buffer,
    ) -> Result<()> {
        vk(self.flash.dispatch(
            r,
            b.q_rot,
            b.k_cache,
            b.v_cache,
            selector.into(),
            (&self.scratch).into(),
            (&self.raw).into(),
        ))?;
        r.barrier();
        vk(self
            .qsa
            .hadamard(r, (&self.raw).into(), (&self.inv).into(), 64, 64))?;
        r.barrier();
        vk(self
            .qsa
            .gate_mul(r, sigmoid.into(), (&self.inv).into(), (&self.dst).into(), 1))
    }
}

#[test]
#[ignore = "requires gfx1100 and short oracle through cargo xtask test-gpu"]
fn opt_oracle_qsa_short() {
    let dump = dump("short");
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let qsa = Qsa::new(&gpu).unwrap();
    let prep = QsaQkvPrep::new(&gpu).unwrap();
    let attn = QsaDecodeAttnFwhtGate::new(&gpu).unwrap();
    let norm = RmsNorm::new(&gpu, 256, RmsMode::Weighted).unwrap();
    let qrot = words(&gpu, 4096);
    let dst = words(&gpu, 4096);
    let q_base = [words(&gpu, 4096), words(&gpu, 4096), words(&gpu, 4096)];
    let k_base = [words(&gpu, 512), words(&gpu, 512), words(&gpu, 512)];
    let v_base = words(&gpu, 512);
    for id in [3, 19, 39] {
        let q_gamma = weight(&mut gpu, &model, id, "attn_q_norm.weight");
        let k_gamma = weight(&mut gpu, &model, id, "attn_k_norm.weight");
        let mut changed_bytes = [0; 2];
        for step in 1..=8 {
            let l = Layer {
                dump: &dump,
                step,
                id,
            };
            let prev = Layer { step: step - 1, ..l };
            let k_before = cache_bytes(&prev, 'k');
            let v_before = cache_bytes(&prev, 'v');
            let k_want = cache_bytes(&l, 'k');
            let v_want = cache_bytes(&l, 'v');
            let cap = u32::try_from(k_want.len() / CACHE_ROW).unwrap();
            let live = dump.manifest.steps[step as usize].pos0 + 1;
            let position = i32::try_from(live - 1).unwrap();
            let row = upload(&mut gpu, &[u64::from(live - 1)]);
            let pos = upload(&mut gpu, &[position, position, position, 0]);
            let (k, v) = (upload(&mut gpu, &k_before), upload(&mut gpu, &v_before));
            let (k_init, v_init) = (upload(&mut gpu, &k_before), upload(&mut gpu, &v_before));
            let (bk, bv) = (upload(&mut gpu, &k_before), upload(&mut gpu, &v_before));
            let q_full = l.input(&mut gpu, "Qcur_full", "MUL_MAT");
            let k_proj = l.input(&mut gpu, "Kcur", "MUL_MAT");
            let v_proj = l.input(&mut gpu, "Vcur", "MUL_MAT");
            let attn_raw = l.named("kqv_out", "RESHAPE");
            let q_want = l.floats(l.src(l.src(l.src(attn_raw, 0), 0), 0));
            let want = l.floats(l.named("attn_gated", "MUL"));
            let query = l.input(&mut gpu, "Qcur_reshaped", "VIEW");
            let mask = upload(
                &mut gpu,
                &dump.read_raw(l.named("indexer_sel", "TOP_K_MASK")).unwrap(),
            );
            let cap_flash = u32::try_from(mask.size() / 2).unwrap();
            let sig = l.input(&mut gpu, "gate_sigmoid", "SIGMOID");
            let base = AttentionBaseline::new(&gpu, cap_flash, AttentionSelection::DenseMask);
            let args = QsaDecodeAttnBuffers {
                q_rot: (&qrot).into(),
                k_cache: (&k).into(),
                v_cache: (&v).into(),
                q_full: (&q_full).into(),
                dst: (&dst).into(),
            };
            gpu.run(|r| {
                for (n, src, gamma, b) in [(16, &query, &q_gamma, &q_base), (2, &k_proj, &k_gamma, &k_base)] {
                    norm.record(
                        r,
                        view(src.into(), 256, n),
                        Some(view(gamma.all(), 256, 1)),
                        None,
                        view((&b[0]).into(), 256, n),
                        EPS,
                    )?;
                    r.barrier();
                    vk(qsa.rope(r, (&b[0]).into(), (&pos).into(), (&b[1]).into(), 256, n, 1))?;
                    r.barrier();
                    vk(qsa.hadamard(r, (&b[1]).into(), (&b[2]).into(), 256, n))?;
                }
                vk(qsa.hadamard(r, (&v_proj).into(), (&v_base).into(), 64, 8))?;
                r.barrier();
                for (src, cache) in [(&k_base[2], &bk), (&v_base, &bv)] {
                    vk(qsa.set_rows(
                        r,
                        src.into(),
                        CacheIndices::I64((&row).into()),
                        cache.into(),
                        CacheWrite {
                            width: 512,
                            rows: 1,
                            capacity: cap,
                            stride_blocks: 16,
                            offset_blocks: 0,
                        },
                    ))?;
                }
                r.barrier();
                base.record(
                    r,
                    QsaDecodeAttnBuffers {
                        q_rot: (&q_base[2]).into(),
                        k_cache: (&bk).into(),
                        v_cache: (&bv).into(),
                        ..args
                    },
                    &mask,
                    &sig,
                )
            })
            .unwrap();
            assert_eq!(bits(&mut gpu, &[&bk, &bv]), [&k_want, &v_want].map(Vec::clone));
            let prep_args = QsaQkvPrepBuffers {
                q_full: (&q_full).into(),
                k_proj: (&k_proj).into(),
                v_proj: (&v_proj).into(),
                q_norm: q_gamma.all(),
                k_norm: k_gamma.all(),
                pos: (&pos).into(),
                row_id: (&row).into(),
                q_rot: (&qrot).into(),
                k_cache: (&k).into(),
                v_cache: (&v).into(),
            };
            let mut first = Vec::new();
            for run in 0..if step == 1 { 20 } else { 1 } {
                gpu.run(|r| {
                    if run > 0 {
                        r.copy(&k_init, &k, k.size())?;
                        r.copy(&v_init, &v, v.size())?;
                        r.fill(&qrot, f32::NAN.to_bits())?;
                        r.barrier();
                    }
                    vk(prep.record(r, cap, prep_args))
                })
                .unwrap();
                let actual = bits(&mut gpu, &[&qrot, &k, &v]);
                if run == 0 {
                    for (i, (got, want)) in [(&actual[1], &k_want), (&actual[2], &v_want)]
                        .into_iter()
                        .enumerate()
                    {
                        let begin = position as usize * CACHE_ROW;
                        let end = begin + CACHE_ROW;
                        assert_eq!(&got[..begin], &want[..begin]);
                        assert_eq!(&got[end..], &want[end..]);
                        changed_bytes[i] += got[begin..end]
                            .iter()
                            .zip(&want[begin..end])
                            .filter(|(a, b)| a != b)
                            .count();
                    }
                    assert!(
                        metric(&format!("qsa/{id}/{step}/opt_q"), &read(&mut gpu, &qrot), &q_want) <= 1e-5
                    );
                    exact_metric(
                        &format!("qsa/{id}/{step}/base_q"),
                        &read(&mut gpu, &q_base[2]),
                        &q_want,
                    );
                    first = actual;
                } else {
                    assert_eq!(actual, first, "QSA prep layer {id} run {run}");
                }
            }

            if step == 1 {
                for invalid_row in [u64::from(cap), (1u64 << 32) | u64::from(live)] {
                    let bad_row = upload(&mut gpu, &[invalid_row]);
                    gpu.run(|r| {
                        vk(prep.record(
                            r,
                            cap,
                            QsaQkvPrepBuffers {
                                row_id: (&bad_row).into(),
                                ..prep_args
                            },
                        ))
                    })
                    .unwrap();
                    assert_eq!(bits(&mut gpu, &[&qrot, &k, &v]), first);
                }
            }

            // Isolate attention from the prep kernel's rounding by using the faithful inputs.
            let args = QsaDecodeAttnBuffers {
                q_rot: (&q_base[2]).into(),
                k_cache: (&bk).into(),
                v_cache: (&bv).into(),
                q_full: (&q_full).into(),
                dst: (&dst).into(),
            };
            for run in 0..if step == 1 { 20 } else { 1 } {
                gpu.run(|r| vk(attn.record(r, cap, QsaDecodeSelection::DenseCausal { n_cells: live }, args)))
                    .unwrap();
                let actual = bits(&mut gpu, &[&dst]);
                if run == 0 {
                    metric(&format!("qsa/{id}/{step}/opt_attn"), &read(&mut gpu, &dst), &want);
                    exact_metric(
                        &format!("qsa/{id}/{step}/base_attn"),
                        &read(&mut gpu, &base.dst),
                        &want,
                    );
                    first = actual;
                } else {
                    assert_eq!(actual, first, "QSA attention layer {id} run {run}");
                }
            }
        }
        println!("determinism\tqsa/{id}\t20/20\tprep and attention independently");
        println!(
            "cache_bytes_changed\t{id}\tK={}\tV={}",
            changed_bytes[0], changed_bytes[1]
        );
        assert_eq!(changed_bytes, [0, 0]);
    }
    drop(gpu);
    assert_no_validation_errors();
}

fn attention_f64(q: &[f32], k: &[u8], v: &[u8], cells: &[i32], gate: &[f32]) -> Vec<f32> {
    let compact = |cache: &[u8]| {
        let mut rows = vec![0.0; cells.len() * 512];
        for (src, dst) in cells.iter().zip(rows.as_chunks_mut::<512>().0) {
            let at = usize::try_from(*src).unwrap() * CACHE_ROW;
            dequant::dequantize_row(dequant::QType::Q8_0, &cache[at..at + CACHE_ROW], dst).unwrap();
        }
        rows
    };
    let mask = vec![qx_ref::f16::ZERO; cells.len()];
    let raw: Vec<_> = ref_qsa::attention(
        q,
        &compact(k),
        &compact(v),
        ref_qsa::Selection::Mask(&mask),
        None,
        ref_qsa::Attention::F32Inputs,
    )
    .into_iter()
    .map(to_f32)
    .collect();
    ref_qsa::hadamard(&raw, 64)
        .into_iter()
        .zip(gate)
        .map(|(x, &g)| to_f32(x * f64::from(g)))
        .collect()
}

#[test]
#[ignore = "requires gfx1100 and needle oracle through cargo xtask test-gpu"]
fn opt_oracle_qsa_needle() {
    let dump = dump("needle");
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let ops = Qsa::new(&gpu).unwrap();
    let attn = QsaDecodeAttnFwhtGate::new(&gpu).unwrap();
    let qrot = words(&gpu, 4096);
    let dst = words(&gpu, 4096);
    let projected = words(&gpu, WIDTH);
    let projection = Dense::new(
        &gpu,
        MatrixShape {
            m: WIDTH,
            k: 4096,
            n: 1,
        },
        GgmlType::Q8_0,
    )
    .unwrap();
    for id in [3, 39] {
        let w = weight(&mut gpu, &model, id, "attn_output.weight");
        for step in 1..=4 {
            let l = Layer {
                dump: &dump,
                step,
                id,
            };
            let q = l.input(&mut gpu, "Qcur", "ROPE");
            let want_sig = l.floats(l.named("gate_sigmoid", "SIGMOID"));
            let sig = upload(&mut gpu, &want_sig);
            // Needle captures the sigmoid but omits the pre-sigmoid gate. Reconstruct the
            // latter (including saturated endpoints) for the fused shader's strided ABI.
            let mut q_full = vec![0.0; 8192];
            for (head, g) in want_sig.as_chunks::<256>().0.iter().enumerate() {
                for (i, &p) in g.iter().enumerate() {
                    q_full[head * 512 + 256 + i] = (p / (1.0 - p)).ln();
                }
            }
            let q_full = upload(&mut gpu, &q_full);
            let k = cache_bytes(&l, 'k');
            let v = cache_bytes(&l, 'v');
            let cap = u32::try_from(k.len() / CACHE_ROW).unwrap();
            let (kb, vb) = (upload(&mut gpu, &k), upload(&mut gpu, &v));
            let cells_data = dump.read_i32(l.named("indexer_cells", "TOP_K_CELLS")).unwrap();
            let slots = u32::try_from(cells_data.len()).unwrap();
            let live = cells_data.iter().filter(|&&c| c >= 0).count();
            let cells = upload(&mut gpu, &cells_data);
            // Invalid positive IDs are skipped just like the oracle's negative padding.
            let cells_oob = upload(
                &mut gpu,
                &cells_data
                    .iter()
                    .map(|&c| if c < 0 { i32::try_from(cap).unwrap() } else { c })
                    .collect::<Vec<_>>(),
            );
            let mask = upload(&mut gpu, &[0u16; 2048]);
            let want = l.floats(l.named("attn_output", "MUL_MAT"));
            let raw = l.floats(l.named("kqv_out", "RESHAPE"));
            let b = QsaDecodeAttnBuffers {
                q_rot: (&qrot).into(),
                k_cache: (&kb).into(),
                v_cache: (&vb).into(),
                q_full: (&q_full).into(),
                dst: (&dst).into(),
            };
            gpu.run(|r| vk(ops.hadamard(r, (&q).into(), (&qrot).into(), 256, 16)))
                .unwrap();
            let rotated_q = read(&mut gpu, &qrot);
            for (name, selection, faithful, selector, count) in [
                (
                    "sparse",
                    QsaDecodeSelection::CellList {
                        cells: (&cells).into(),
                        n_slots: slots,
                    },
                    AttentionSelection::CellList { slots },
                    &cells,
                    cap,
                ),
                (
                    "dense2048",
                    QsaDecodeSelection::DenseCausal { n_cells: 2048 },
                    AttentionSelection::DenseMask,
                    &mask,
                    2048,
                ),
            ] {
                if name == "dense2048" && step > 1 {
                    continue;
                }
                let base = AttentionBaseline::new(&gpu, count, faithful);
                gpu.run(|r| {
                    base.record(r, b, selector, &sig)?;
                    r.barrier();
                    projection.record(r, w.all(), (&base.dst).into(), (&projected).into())
                })
                .unwrap();
                if name == "sparse" {
                    exact_metric(
                        &format!("{name}/{id}/{step}/base_raw"),
                        &read(&mut gpu, &base.raw),
                        &raw,
                    );
                    exact_metric(
                        &format!("{name}/{id}/{step}/base_projected"),
                        &read(&mut gpu, &projected),
                        &want,
                    );
                }
                let reference = read(&mut gpu, &base.dst);
                let cpu_cells: Vec<_> = if name == "sparse" {
                    cells_data.iter().copied().filter(|&c| c >= 0).collect()
                } else {
                    (0..2048).collect()
                };
                let cpu = attention_f64(&rotated_q, &k, &v, &cpu_cells, &want_sig);
                metric(&format!("{name}/{id}/{step}/base_vs_f64"), &reference, &cpu);
                let mut first = Vec::new();
                for run in 0..if step == 1 { 20 } else { 1 } {
                    gpu.run(|r| {
                        vk(attn.record(r, cap, selection, b))?;
                        r.barrier();
                        projection.record(r, w.all(), (&dst).into(), (&projected).into())
                    })
                    .unwrap();
                    let actual = bits(&mut gpu, &[&dst, &projected]);
                    if run == 0 {
                        let got = read(&mut gpu, &dst);
                        metric(&format!("{name}/{id}/{step}/opt_vs_cm1"), &got, &reference);
                        assert!(metric(&format!("{name}/{id}/{step}/opt_vs_f64"), &got, &cpu) <= 1e-5);
                        if name == "sparse" {
                            metric(
                                &format!("{name}/{id}/{step}/opt_projected"),
                                &read(&mut gpu, &projected),
                                &want,
                            );
                        }
                        first = actual;
                    } else {
                        assert_eq!(actual, first, "QSA {name} layer {id} run {run}");
                    }
                }
                if name == "sparse" {
                    gpu.run(|r| {
                        vk(attn.record(
                            r,
                            cap,
                            QsaDecodeSelection::CellList {
                                cells: (&cells_oob).into(),
                                n_slots: slots,
                            },
                            b,
                        ))?;
                        r.barrier();
                        projection.record(r, w.all(), (&dst).into(), (&projected).into())
                    })
                    .unwrap();
                    assert_eq!(bits(&mut gpu, &[&dst, &projected]), first);
                    println!("attention_cells\t{name}/{id}/{step}\t{live}/{slots}");
                }
                if step == 1 {
                    println!("determinism\t{name}/{id}\t20/20");
                }
            }
        }
    }
    drop(gpu);
    assert_no_validation_errors();
}
