use super::super::median;
use super::*;
use anyhow::Result;
use qx_model::ops::qsa::{AttentionSelection, FlashAttention, Qsa};
use qx_oracle::Dump;
use qx_vk::RunReport;

const ALL: Fusions = Fusions {
    gdn: true,
    router: true,
    down: true,
    qkv: true,
    attention: true,
};
const GDN: Fusions = Fusions {
    router: false,
    down: false,
    qkv: false,
    attention: false,
    ..ALL
};
const ROUTER: Fusions = Fusions {
    gdn: false,
    down: false,
    ..GDN
};
const MOE: Fusions = Fusions { down: true, ..ROUTER };
const QKV: Fusions = Fusions {
    router: false,
    qkv: true,
    ..ROUTER
};
const ATTN: Fusions = Fusions {
    attention: true,
    qkv: false,
    ..QKV
};

fn print_report(rep: usize, layers: &[Sample], label: &str, report: &RunReport, marks: bool) {
    let mut targets = layers
        .iter()
        .map(|l| (l.layer.kind(), l.layer.id))
        .chain([("PLE", 1), ("HEAD", 40)]);
    let mut next = targets.next();
    let mut begin = 0.0;
    let mut prev = 0.0;
    for (name, ns) in &report.timestamps {
        if name == "begin" || name == "sweep_end" {
            begin = *ns;
        } else if let Some((kind, id)) = next {
            if marks {
                println!(
                    "opt_node\t{label}\t{rep}\t{kind}\t{id}\t{:.3}\t{name}",
                    (ns - prev) / 1000.0
                );
            }
            if name.starts_with("FFN HC post")
                || name.starts_with("PLE residual sum")
                || name.starts_with("argmax")
            {
                println!(
                    "opt_layer\t{label}\t{rep}\t{kind}\t{id}\t{:.3}",
                    (ns - begin) / 1000.0
                );
                begin = *ns;
                next = targets.next();
            }
        }
        prev = *ns;
    }
    assert!(next.is_none(), "missing layer endpoint for {label}");
}

#[test]
#[ignore = "requires gfx1100 and part of the local model through cargo xtask test-gpu"]
fn opt_matched_decode_chains() {
    let dump =
        Dump::open(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../bench_results/engine/oracle/short"))
            .unwrap();
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let warmup = Warmup::new(&mut gpu);
    let decode = Decode::new(&mut gpu).unwrap();
    let position = Position::new(&gpu).unwrap();
    let mut rng = StdRng::seed_from_u64(20261210);
    let layers: Vec<_> = [2, 3, 4, 5, 7, 8, 11, 15]
        .into_iter()
        .map(|id| Sample::new(&mut gpu, &model, &decode, id, &mut rng))
        .collect();
    let head = head::Head::new(&mut gpu, &model).unwrap();
    let ple = ple::Ple::new(&mut gpu, &model).unwrap();
    let lookup = random_input(&mut gpu, &mut rng, WIDTH);
    let base = Fusions::default();
    let modes = [
        ("base_nodes", true, false, base),
        ("all_nodes", true, false, ALL),
        ("base_ends", false, false, base),
        ("all_ends", false, false, ALL),
        (
            "keep_cm1_ends",
            false,
            false,
            Fusions {
                attention: false,
                ..ALL
            },
        ),
        ("gdn_ends", false, false, GDN),
        ("router_ends", false, false, ROUTER),
        ("moe_ends", false, false, MOE),
        ("qkv_ends", false, false, QKV),
        ("attn_ends", false, false, ATTN),
        ("base_sweep", false, true, base),
        ("gdn_sweep", false, true, GDN),
    ];
    warmup.spin(&mut gpu);
    for rep in 0..REPS + 4 {
        position
            .write(u32::try_from(rep.saturating_sub(4)).unwrap(), 0)
            .unwrap();
        // Alternate the order so steady clock/load changes affect every mode.
        for offset in 0..modes.len() {
            let (label, marks, sweep, fusions) = modes[(offset + rep) % modes.len()];
            let replay = Replay { marks, fusions };
            let report = gpu
                .run(|r| {
                    r.timestamp("begin")?;
                    r.barrier();
                    for l in &layers {
                        if sweep && l.layer.kind() == "GDN" {
                            // Read 96 MiB and write a separate 48 MiB before the layer.
                            warmup.record(r, 1)?;
                            r.timestamp("sweep_end")?;
                            r.barrier();
                        }
                        l.record(r, &decode, &position, rep.saturating_sub(4), false, replay)?;
                    }
                    ple.record(r, decode.output().into(), (&lookup).into(), marks, true)
                        .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                    head.record(r, decode.output().into(), marks, true)
                        .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                    Ok(())
                })
                .unwrap();
            if rep >= 4 {
                print_report(rep - 4, &layers, label, &report, marks);
            }
        }
    }
    drop(gpu);
    assert_no_validation_errors();
}

struct NeedleAttention {
    q: Buffer,
    q_full: Buffer,
    k: Buffer,
    v: Buffer,
    cells: Buffer,
    cap: u32,
}

impl NeedleAttention {
    fn new(gpu: &mut Gpu, dump: &Dump, step: u32, id: u32, ops: &Qsa) -> Self {
        let find = |name: &str, op: &str| {
            let seq = dump.find(step, name).find(|node| node.op == op).unwrap().seq;
            dump.entry(step, seq).unwrap()
        };
        let roped = upload(gpu, &dump.read_f32(find(&format!("Qcur-{id}"), "ROPE")).unwrap());
        let q = dest(gpu, 4096);
        gpu.run(|r| {
            ops.hadamard(r, (&roped).into(), (&q).into(), 256, 16)
                .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))
        })
        .unwrap();
        let sig = dump
            .read_f32(find(&format!("gate_sigmoid-{id}"), "SIGMOID"))
            .unwrap();
        let mut full = [0.0f32; 8192];
        for (i, p) in sig.into_iter().enumerate() {
            full[(i / 256) * 512 + 256 + i % 256] = (p / (1.0 - p)).ln();
        }
        let q_full = upload(gpu, &full);
        let k = upload(
            gpu,
            &dump
                .read_raw(find(&format!("cache_k_l{id} (view)"), "SET_ROWS"))
                .unwrap(),
        );
        let v = upload(
            gpu,
            &dump
                .read_raw(find(&format!("cache_v_l{id} (view)"), "SET_ROWS"))
                .unwrap(),
        );
        let cap = u32::try_from(k.size() / (16 * 34)).unwrap();
        let cells = upload(
            gpu,
            &dump
                .read_i32(find(&format!("indexer_cells-{id}"), "TOP_K_CELLS"))
                .unwrap(),
        );
        Self {
            q,
            q_full,
            k,
            v,
            cells,
            cap,
        }
    }
}

#[test]
#[ignore = "requires gfx1100 and needle oracle through cargo xtask test-gpu"]
fn opt_matched_sparse_attention() {
    let dump =
        Dump::open(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../bench_results/engine/oracle/needle"))
            .unwrap();
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let warmup = Warmup::new(&mut gpu);
    let ops = Qsa::new(&gpu).unwrap();
    let fused = QsaDecodeAttnFwhtGate::new(&gpu).unwrap();
    // Two captured layers, two independently uploaded steps apiece.
    let fixtures: Vec<_> = [(1, 3), (1, 39), (2, 3), (2, 39)]
        .into_iter()
        .map(|(step, id)| NeedleAttention::new(&mut gpu, &dump, step, id, &ops))
        .collect();
    let slots = 2051;
    let flash =
        FlashAttention::new(&gpu, 1, fixtures[0].cap, AttentionSelection::CellList { slots }).unwrap();
    let scratch = device_buffer(&gpu, flash.scratch_bytes().max(4));
    let copy = UnaryKernel::new(&gpu, Unary::CopyF32, false).unwrap();
    let [gate, sig, attended, inverse, out] = std::array::from_fn(|_| dest(&gpu, 4096));
    let result = |res: Result<()>| res.map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")));
    warmup.spin(&mut gpu);
    for marks in [true, false] {
        let mut samples = [Vec::new(), Vec::new()];
        for rep in 0..REPS + 4 {
            for i in [rep % 2, 1 - rep % 2] {
                let report = gpu
                    .run(|r| {
                        r.timestamp("begin")?;
                        r.barrier();
                        for f in &fixtures {
                            result((|| -> Result<()> {
                                if i == 1 {
                                    node!(
                                        r,
                                        marks,
                                        "opt sparse FA + inverse FWHT + gate",
                                        "~OPT_ATTN",
                                        fused.record(
                                            r,
                                            f.cap,
                                            QsaDecodeSelection::CellList {
                                                cells: (&f.cells).into(),
                                                n_slots: slots
                                            },
                                            QsaDecodeAttnBuffers {
                                                q_rot: (&f.q).into(),
                                                k_cache: (&f.k).into(),
                                                v_cache: (&f.v).into(),
                                                q_full: (&f.q_full).into(),
                                                dst: (&out).into()
                                            }
                                        )
                                    );
                                } else {
                                    let gate_view = View {
                                        offset: 256,
                                        strides: [1, 512, 8192, 8192],
                                        ..view((&f.q_full).into(), 256, 16)
                                    };
                                    node!(
                                        r,
                                        marks,
                                        "gate copy",
                                        "CONT",
                                        copy.record(r, gate_view, view((&gate).into(), 256, 16))
                                    );
                                    node!(
                                        r,
                                        marks,
                                        "gate sigmoid",
                                        "SIGMOID",
                                        ops.gate_sigmoid(r, (&gate).into(), (&sig).into(), 1)
                                    );
                                    node!(
                                        r,
                                        marks,
                                        "sparse CM1 including split-K",
                                        "FLASH_ATTN_EXT",
                                        flash.dispatch(
                                            r,
                                            (&f.q).into(),
                                            (&f.k).into(),
                                            (&f.v).into(),
                                            (&f.cells).into(),
                                            (&scratch).into(),
                                            (&attended).into()
                                        )
                                    );
                                    node!(
                                        r,
                                        marks,
                                        "inverse FWHT",
                                        "FWHT",
                                        ops.hadamard(r, (&attended).into(), (&inverse).into(), 64, 64)
                                    );
                                    node!(
                                        r,
                                        marks,
                                        "gate apply",
                                        "MUL",
                                        ops.gate_mul(r, (&sig).into(), (&inverse).into(), (&out).into(), 1)
                                    );
                                }
                                Ok(())
                            })())?;
                        }
                        r.timestamp("end")
                    })
                    .unwrap();
                if rep >= 4 {
                    let us = report.span_ns("begin", "end").unwrap() / 4000.0;
                    samples[i].push(us);
                    println!("sparse_sample\t{marks}\t{i}\t{}\t{us:.3}", rep - 4);
                    if marks {
                        for pair in report.timestamps.windows(2) {
                            println!(
                                "sparse_node\t{i}\t{}\t{:.3}\t{}",
                                rep - 4,
                                (pair[1].1 - pair[0].1) / 1000.0,
                                pair[1].0
                            );
                        }
                    }
                }
            }
        }
        let [base, opt] = samples.map(median);
        println!("sparse_median\t{marks}\t{base:.3}\t{opt:.3}\t{:.3}", base - opt);
    }
    drop(gpu);
    assert_no_validation_errors();
}
