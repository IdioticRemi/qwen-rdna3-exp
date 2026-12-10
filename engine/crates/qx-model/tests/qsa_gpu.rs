//! QSA GPU parity and timing with the fork's decode graph and saved needle tensors.

use std::path::Path;

use anyhow::Result;
use bytemuck::Pod;
use qx_gguf::MappedModel;
use qx_model::ops::hc_gdn::{RmsMode, RmsNorm, View};
use qx_model::ops::qsa::{
    AttentionSelection, CacheIndices, CacheWrite, FlashAttention, IndexerKeys, Qsa, Selection,
};
use qx_model::weights::GpuTensor;
use qx_oracle::{Dump, TensorEntry};
use qx_ref::{f16, qsa};
use qx_vk::{Buffer, Gpu, GpuOptions, MemoryKind, Recorder, RunReport};
use rand::{RngExt, SeedableRng, rngs::StdRng};

const KV_WIDTH: usize = qsa::HEAD_DIM * qsa::KV_HEADS;
const Q_WIDTH: usize = qsa::HEAD_DIM * qsa::QUERY_HEADS;
const IDX_WIDTH: usize = qsa::IDX_DIM * qsa::IDX_HEADS;
const KV_BYTES: usize = KV_WIDTH / 32 * 34;
const IDX_BYTES: usize = qsa::IDX_DIM / 32 * 34;

fn gpu_run<'a>(gpu: &mut Gpu, job: impl FnOnce(&mut Recorder<'a>) -> Result<()>) -> RunReport {
    gpu.run(|rec| job(rec).map_err(|error| qx_vk::Error::Invalid(format!("{error:#}"))))
        .unwrap()
}

fn upload<T: Pod>(gpu: &mut Gpu, data: &[T]) -> Buffer {
    let mut buffer = Buffer::new(gpu, std::mem::size_of_val(data) as u64, MemoryKind::Device).unwrap();
    gpu.upload_at(&mut buffer, 0, data).unwrap();
    buffer
}

fn blank(gpu: &Gpu, bytes: usize) -> Buffer {
    Buffer::new(gpu, bytes as u64, MemoryKind::Device).unwrap()
}

fn floats(gpu: &mut Gpu, buffer: &Buffer) -> Vec<f32> {
    gpu.download(buffer).unwrap()
}

fn bytes(gpu: &mut Gpu, buffer: &Buffer) -> Vec<u8> {
    gpu.download(buffer).unwrap()
}

fn u32_dim(n: usize) -> u32 {
    u32::try_from(n).unwrap()
}

fn assert_no_validation_errors() {
    assert_eq!(qx_vk::validation_error_count(), 0);
}

fn assert_bytes(label: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{label}");
    if let Some(i) = got.iter().zip(want).position(|(g, w)| g != w) {
        panic!(
            "{label}: first byte mismatch at {i}: got {}, want {}",
            got[i], want[i]
        );
    }
}

fn assert_f32_bits(label: &str, got: &[f32], want: &[f32]) {
    assert_bytes(label, bytemuck::cast_slice(got), bytemuck::cast_slice(want));
}

fn assert_close(label: &str, got: &[f32], want: &[f64], limit: f64) {
    assert_eq!(got.len(), want.len(), "{label}");
    let mut max = 0.0_f64;
    let mut error = 0.0_f64;
    let mut worst = 0;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let g = f64::from(g);
        if w == f64::NEG_INFINITY {
            assert_eq!(g, w, "{label} masked value at {i}");
            continue;
        }
        assert!(
            g.is_finite() && w.is_finite(),
            "{label} nonfinite at {i}: {g} vs {w}"
        );
        max = max.max(w.abs());
        if (g - w).abs() > error {
            error = (g - w).abs();
            worst = i;
        }
    }
    let normalized = if max == 0.0 { error } else { error / max };
    println!("{label}: normalized={normalized:.3e}, abs={error:.3e}, index={worst}");
    assert!(
        normalized <= limit,
        "{label} got {} vs {}",
        got[worst],
        want[worst]
    );
}

fn random(rng: &mut StdRng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn dequant(bytes: &[u8], width: usize) -> Vec<f32> {
    let mut data = vec![0.0; bytes.len() / 34 * 32];
    for (src, dst) in bytes
        .chunks_exact(width / 32 * 34)
        .zip(data.chunks_exact_mut(width))
    {
        qx_ref::dequant::dequantize_row(qx_ref::dequant::QType::Q8_0, src, dst).unwrap();
    }
    data
}

fn packed_positions(positions: &[i32]) -> Vec<i32> {
    let mut output = positions.repeat(3);
    output.resize(4 * positions.len(), 0);
    output
}

#[test]
#[ignore = "RX 7900 XTX; run via cargo xtask test-gpu qsa"]
fn qsa_reference_rotations_and_cache() {
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let ops = Qsa::new(&gpu).unwrap();
    let mut rng = StdRng::seed_from_u64(3);
    let input = random(&mut rng, 4 * 256);
    let src = upload(&mut gpu, &input);
    let pos = upload(&mut gpu, &packed_positions(&[29, 33]));
    let rope = blank(&gpu, 4 * input.len());
    let rot = blank(&gpu, 4 * input.len());
    gpu_run(&mut gpu, |rec| {
        ops.rope(rec, (&src).into(), (&pos).into(), (&rope).into(), 256, 2, 2)?;
        rec.barrier();
        ops.hadamard(rec, (&rope).into(), (&rot).into(), 256, 4)
    });
    let rope_data = floats(&mut gpu, &rope);
    let expect: Vec<_> = input
        .as_chunks::<512>()
        .0
        .iter()
        .zip([29, 33])
        .flat_map(|(row, pos)| qsa::imrope(row, 256, qsa::text_position(pos)))
        .collect();
    assert_close("IMRoPE", &rope_data, &expect, 1e-5);
    assert_close(
        "FWHT 256",
        &floats(&mut gpu, &rot),
        &qsa::hadamard(&rope_data, 256),
        1e-5,
    );
    gpu_run(&mut gpu, |rec| {
        ops.hadamard(rec, (&src).into(), (&rot).into(), 64, 16)
    });
    assert_close(
        "FWHT 64",
        &floats(&mut gpu, &rot),
        &qsa::hadamard(&input, 64),
        1e-5,
    );

    let raw = random(&mut rng, 8 * qsa::IDX_DIM);
    let src = upload(&mut gpu, &raw);
    let ids = upload(&mut gpu, &[0_u64, 1, 2, 3, 4, 5, 6, 7]);
    let pooled_ids = upload(&mut gpu, &[3_i32, 7]);
    let indices = upload(&mut gpu, &[0_i32, 1, 2, 3, 4, 5, 6, 7]);
    let cache = upload(&mut gpu, &[0_u8; 8 * IDX_BYTES * 2]);
    let gathered = blank(&gpu, raw.len() * 4);
    let mean = blank(&gpu, 2 * qsa::IDX_DIM * 4);
    let partial = [
        blank(&gpu, 2 * qsa::IDX_DIM * 4),
        blank(&gpu, 2 * qsa::IDX_DIM * 4),
    ];
    let shape = CacheWrite {
        width: 128,
        rows: 8,
        capacity: 8,
        stride_blocks: 8,
        offset_blocks: 0,
    };
    gpu_run(&mut gpu, |rec| {
        ops.set_rows(
            rec,
            (&src).into(),
            CacheIndices::I64((&ids).into()),
            (&cache).into(),
            shape,
        )?;
        rec.barrier();
        ops.pool(
            rec,
            (&cache).into(),
            (&indices).into(),
            &gathered,
            (&partial[0]).into(),
            (&partial[1]).into(),
            (&mean).into(),
            8,
            8,
            2,
        )?;
        rec.barrier();
        ops.set_rows(
            rec,
            (&mean).into(),
            CacheIndices::I32((&pooled_ids).into()),
            (&cache).into(),
            CacheWrite {
                rows: 2,
                offset_blocks: 4,
                ..shape
            },
        )
    });
    let quant = qsa::quantize_q8_0(&raw, qsa::Q8Rounding::Rdna3);
    let dequant = dequant(&quant, qsa::IDX_DIM);
    let want: Vec<_> = dequant
        .as_chunks::<{ qsa::IDX_DIM * qsa::POOL_SIZE }>()
        .0
        .iter()
        .flat_map(|row| qsa::pool_mean(row))
        .collect();
    assert_f32_bits("raw gather", &floats(&mut gpu, &gathered), &dequant);
    assert_f32_bits("four-member average", &floats(&mut gpu, &mean), &want);
    let cache_bytes = bytes(&mut gpu, &cache);
    let pooled_quant = qsa::quantize_q8_0(&want, qsa::Q8Rounding::Rdna3);
    for (i, row) in cache_bytes.as_chunks::<{ IDX_BYTES * 2 }>().0.iter().enumerate() {
        assert_bytes(
            "raw Q8_0 row",
            &row[..IDX_BYTES],
            &quant[i * IDX_BYTES..][..IDX_BYTES],
        );
        if i % 4 == 3 {
            assert_bytes(
                "pooled Q8_0 row",
                &row[IDX_BYTES..],
                &pooled_quant[i / 4 * IDX_BYTES..][..IDX_BYTES],
            );
        } else {
            assert_eq!(&row[IDX_BYTES..], &[0; IDX_BYTES]);
        }
    }
    assert_no_validation_errors();
}

#[test]
#[ignore = "RX 7900 XTX; run via cargo xtask test-gpu qsa"]
fn qsa_reference_indexer_and_selectors() {
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let ops = Qsa::new(&gpu).unwrap();
    let mut rng = StdRng::seed_from_u64(39);
    for (n, pools) in [(1_usize, 64), (4, 64), (8, 1024), (32, 64), (2, 2048), (1, 8384)] {
        let picked = pools.min(qsa::TOP_POOLS);
        let cells = pools * 4;
        let query = random(&mut rng, n * IDX_WIDTH);
        let raw_keys = random(&mut rng, pools * qsa::IDX_DIM);
        let q8 = qsa::quantize_q8_0(&raw_keys, qsa::Q8Rounding::Rdna3);
        let keys = dequant(&q8, qsa::IDX_DIM);
        let bias: Vec<_> = (0..n * pools)
            .map(|i| {
                if i % pools < pools - 3 {
                    f16::ZERO
                } else {
                    f16::NEG_INFINITY
                }
            })
            .collect();
        let mask_in = upload(&mut gpu, &bias.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        let pool_cells: Vec<[usize; 4]> = (0..pools).map(|p| std::array::from_fn(|i| p * 4 + i)).collect();
        let pool_buffer = upload(&mut gpu, &(0..u32_dim(cells)).collect::<Vec<_>>());
        let tail = upload(&mut gpu, &[-1_i32].repeat(n * 3));
        let keep = upload(&mut gpu, &vec![0_u16; cells]);
        let weights = upload(&mut gpu, &vec![1.0_f32 / 128.0_f32.sqrt(); n * qsa::IDX_HEADS]);
        let query_buffer = upload(&mut gpu, &query);
        let key_buffer = upload(&mut gpu, &q8);
        let idxs = upload(&mut gpu, &(0..u32_dim(pools)).collect::<Vec<_>>());
        let score = blank(&gpu, 4 * n * pools);
        let top = blank(&gpu, 4 * n * picked);
        let scratch_bytes = Qsa::top_k_scratch_bytes(u32_dim(pools), u32_dim(n));
        let scratch: Option<[Buffer; 2]> = (scratch_bytes > 0)
            .then(|| std::array::from_fn(|_| blank(&gpu, usize::try_from(scratch_bytes).unwrap())));
        let mask_out = blank(&gpu, 2 * n * cells);
        let cell_list = blank(&gpu, 4 * n * (picked * 4 + 3));
        let selection = Selection {
            top: (&top).into(),
            scores: (&score).into(),
            pools: (&pool_buffer).into(),
            tail: (&tail).into(),
            cells: u32_dim(cells),
            tokens: u32_dim(n),
            pool_count: u32_dim(pools),
            picks: u32_dim(picked),
        };
        gpu_run(&mut gpu, |rec| {
            ops.indexer(
                rec,
                (&query_buffer).into(),
                IndexerKeys::CacheQ8 {
                    cache: (&key_buffer).into(),
                    indices: (&idxs).into(),
                    capacity: u32_dim(pools),
                    stride_blocks: 4,
                    offset_blocks: 0,
                },
                (&weights).into(),
                (&mask_in).into(),
                (&score).into(),
                u32_dim(n),
                u32_dim(pools),
            )?;
            rec.barrier();
            ops.top_k(
                rec,
                (&score).into(),
                (&top).into(),
                scratch.as_ref().map(|buffers| buffers.each_ref().map(Into::into)),
                u32_dim(pools),
                u32_dim(n),
            )?;
            rec.barrier();
            ops.top_k_mask(rec, selection, (&keep).into(), (&mask_out).into())?;
            ops.top_k_cells(rec, selection, (&cell_list).into())
        });
        let path = if n > 8 {
            qsa::Indexer::CoopMat
        } else {
            qsa::Indexer::Scalar
        };
        let expected: Vec<_> = query
            .as_chunks::<IDX_WIDTH>()
            .0
            .iter()
            .zip(bias.chunks_exact(pools))
            .flat_map(|(q, m)| qsa::indexer_scores(q, &keys, m, path))
            .collect();
        let scores = floats(&mut gpu, &score);
        assert_close(&format!("indexer {n}x{pools}"), &scores, &expected, 1e-5);
        let top: Vec<i32> = gpu.download(&top).unwrap();
        let got_mask: Vec<u16> = gpu.download(&mask_out).unwrap();
        let got_cells: Vec<i32> = gpu.download(&cell_list).unwrap();
        for (row, (scores, picks)) in scores
            .chunks_exact(pools)
            .zip(top.chunks_exact(picked))
            .enumerate()
        {
            let picks: Vec<_> = picks.iter().map(|&p| usize::try_from(p).unwrap()).collect();
            let want_top = qsa::top_pools(scores);
            let cutoff = scores[*want_top.last().unwrap()];
            let mut sorted = picks.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), picked);
            assert!(picks.iter().all(|&p| scores[p] >= cutoff));
            let want_mask = qsa::top_k_mask(scores, &picks, &pool_cells, &[], cells);
            let want_mask: Vec<_> = want_mask.iter().map(|m| m.to_bits()).collect();
            let want_cells = qsa::top_k_cells(scores, &picks, &pool_cells, &[], cells);
            assert_eq!(got_mask.chunks_exact(cells).nth(row).unwrap(), want_mask);
            assert_eq!(
                got_cells.chunks_exact(picked * 4 + 3).nth(row).unwrap(),
                want_cells
            );
        }
    }
    assert_no_validation_errors();
}

#[test]
#[ignore = "RX 7900 XTX; run via cargo xtask test-gpu qsa"]
fn qsa_reference_attention_and_argmax() {
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let ops = Qsa::new(&gpu).unwrap();
    let mut rng = StdRng::seed_from_u64(101);
    let kv = 256;
    let key = qsa::quantize_q8_0(&random(&mut rng, kv * KV_WIDTH), qsa::Q8Rounding::Rdna3);
    let val = qsa::quantize_q8_0(&random(&mut rng, kv * KV_WIDTH), qsa::Q8Rounding::Rdna3);
    let k = upload(&mut gpu, &key);
    let v = upload(&mut gpu, &val);
    let key = dequant(&key, KV_WIDTH);
    let val = dequant(&val, KV_WIDTH);
    for n in [1, 2, 4, 8, 32] {
        let query = random(&mut rng, n * Q_WIDTH);
        let q = upload(&mut gpu, &query);
        let dense_mask: Vec<_> = (0..kv * n)
            .map(|i| {
                if i % kv < 73 + i / kv {
                    f16::ZERO
                } else {
                    f16::NEG_INFINITY
                }
            })
            .collect();
        let sparse_cells: Vec<_> = (0..n)
            .flat_map(|t| (0..80).map(move |i| if i < 73 + t { i32::try_from(i).unwrap() } else { -1 }))
            .collect();
        let dense = upload(
            &mut gpu,
            &dense_mask.iter().map(|m| m.to_bits()).collect::<Vec<_>>(),
        );
        let sparse = upload(&mut gpu, &sparse_cells);
        let output = blank(&gpu, n * Q_WIDTH * 4);
        for (selection, selector) in [
            (AttentionSelection::DenseMask, &dense),
            (AttentionSelection::CellList { slots: 80 }, &sparse),
        ] {
            let flash = FlashAttention::new(&gpu, u32_dim(n), u32_dim(kv), selection).unwrap();
            let work = Buffer::new(&gpu, flash.scratch_bytes().max(4), MemoryKind::Device).unwrap();
            gpu_run(&mut gpu, |rec| {
                flash.dispatch(
                    rec,
                    (&q).into(),
                    (&k).into(),
                    (&v).into(),
                    selector.into(),
                    (&work).into(),
                    (&output).into(),
                )
            });
            let reference: Vec<_> = query
                .as_chunks::<Q_WIDTH>()
                .0
                .iter()
                .enumerate()
                .flat_map(|(i, q)| {
                    let sel = match selection {
                        AttentionSelection::DenseMask => qsa::Selection::Mask(&dense_mask[i * kv..][..kv]),
                        AttentionSelection::CellList { .. } => {
                            qsa::Selection::Cells(&sparse_cells[i * 80..][..80])
                        }
                    };
                    qsa::attention(q, &key, &val, sel, None, qsa::Attention::CoopMat)
                })
                .collect();
            assert_close(
                &format!("CM1 attention n={n} {selection:?}"),
                &floats(&mut gpu, &output),
                &reference,
                1e-3,
            );
        }
    }
    let gate = random(&mut rng, Q_WIDTH);
    let attention = random(&mut rng, Q_WIDTH);
    let gate_input = upload(&mut gpu, &gate);
    let attention_input = upload(&mut gpu, &attention);
    let sigmoid = blank(&gpu, Q_WIDTH * 4);
    let gated = blank(&gpu, Q_WIDTH * 4);
    let fused = blank(&gpu, Q_WIDTH * 4);
    gpu_run(&mut gpu, |rec| {
        ops.gate_sigmoid(rec, (&gate_input).into(), (&sigmoid).into(), 1)?;
        rec.barrier();
        ops.gate_mul(
            rec,
            (&sigmoid).into(),
            (&attention_input).into(),
            (&gated).into(),
            1,
        )?;
        ops.gate(
            rec,
            (&gate_input).into(),
            (&attention_input).into(),
            (&fused).into(),
            1,
        )
    });
    let sigmoid = floats(&mut gpu, &sigmoid);
    assert_close("gate sigmoid", &sigmoid, &qsa::gate_sigmoid(&gate), 1e-5);
    let gated = floats(&mut gpu, &gated);
    assert_close(
        "gate multiply",
        &gated,
        &qsa::apply_gate(&attention, &sigmoid),
        1e-5,
    );
    assert_f32_bits("fused gate", &floats(&mut gpu, &fused), &gated);

    let mut logits = random(&mut rng, 2 * qsa::VOCAB);
    logits[64] = 2.0;
    logits[qsa::VOCAB - 4] = 2.0;
    logits[2 * qsa::VOCAB - 1] = 3.0;
    let want: Vec<_> = logits
        .as_chunks::<{ qsa::VOCAB }>()
        .0
        .iter()
        .map(|row| i32::try_from(qx_ref::ops::argsort_desc(row)[0]).unwrap())
        .collect();
    let data = upload(&mut gpu, &logits);
    let work = Buffer::new(&gpu, Qsa::argmax_scratch_bytes(2), MemoryKind::Device).unwrap();
    let ids = blank(&gpu, 8);
    gpu_run(&mut gpu, |rec| {
        ops.argmax(rec, (&data).into(), (&work).into(), (&ids).into(), 2)
    });
    assert_eq!(gpu.download::<i32>(&ids).unwrap(), want);
    assert_no_validation_errors();
}

fn dump(case: &str) -> Dump {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    Dump::open(root.join("bench_results/engine/oracle").join(case)).unwrap()
}

struct Layer<'a> {
    dump: &'a Dump,
    step: u32,
    layer: u32,
}

impl<'a> Layer<'a> {
    fn named(&self, stem: &str, op: &str) -> &'a TensorEntry {
        self.entry(&format!("{stem}-{}", self.layer), op)
    }

    fn entry(&self, name: &str, op: &str) -> &'a TensorEntry {
        self.dump
            .tensors()
            .iter()
            .find(|t| t.step == self.step && t.name == name && t.op == op)
            .unwrap_or_else(|| panic!("step {}: {name} {op}", self.step))
    }

    fn src(&self, tensor: &TensorEntry, i: usize) -> &'a TensorEntry {
        self.dump
            .resolve(&tensor.src[i])
            .unwrap_or_else(|| panic!("step {}: missing {} source {i}", self.step, tensor.name))
    }

    fn f32(&self, tensor: &TensorEntry) -> Vec<f32> {
        self.dump.read_f32(tensor).unwrap()
    }

    fn i32(&self, tensor: &TensorEntry) -> Vec<i32> {
        self.dump.read_i32(tensor).unwrap()
    }

    fn raw(&self, tensor: &TensorEntry) -> Vec<u8> {
        self.dump.read_raw(tensor).unwrap()
    }

    fn cache(&self, stem: &str, op: &str) -> &'a TensorEntry {
        self.entry(&format!("{stem}_l{} (view)", self.layer), op)
    }
}

fn recording<'a, F>(f: F) -> F
where
    F: Fn(&mut Recorder<'a>) -> Result<()>,
{
    f
}

fn keyed_recording<'a, F>(f: F) -> F
where
    F: Fn(&mut Recorder<'a>, IndexerKeys<'a>) -> Result<()>,
{
    f
}

fn one_op_median<'a>(gpu: &mut Gpu, job: impl Fn(&mut Recorder<'a>) -> Result<()>) -> f64 {
    // Keep consecutive dispatches in one submission, as in the fork's perf logger.
    // The barrier orders repeated writes to the shared output and scratch buffers.
    let labels: Vec<_> = (0..=72).map(|i| i.to_string()).collect();
    let run = gpu_run(gpu, |rec| {
        rec.timestamp(&labels[0])?;
        for label in &labels[1..] {
            job(rec)?;
            rec.timestamp(label)?;
            rec.barrier();
        }
        Ok(())
    });
    let mut samples: Vec<_> = labels[8..]
        .windows(2)
        .map(|pair| run.span_ns(&pair[0], &pair[1]).unwrap() * 1e-3)
        .collect();
    samples.sort_by(f64::total_cmp);
    (samples[31] + samples[32]) / 2.0
}

struct Norms {
    wide: RmsNorm,
    indexer: RmsNorm,
    q: GpuTensor,
    k: GpuTensor,
    idx_q: GpuTensor,
    idx_k: GpuTensor,
}

impl Norms {
    fn new(gpu: &mut Gpu, model: &MappedModel, layer: u32) -> Self {
        let mut gain = |stem| GpuTensor::upload(gpu, model, &format!("blk.{layer}.{stem}.weight")).unwrap();
        let q = gain("attn_q_norm");
        let k = gain("attn_k_norm");
        let idx_q = gain("indexer.q_norm");
        let idx_k = gain("indexer.k_norm");
        Self {
            wide: RmsNorm::new(gpu, 256, RmsMode::Weighted).unwrap(),
            indexer: RmsNorm::new(gpu, 128, RmsMode::Weighted).unwrap(),
            q,
            k,
            idx_q,
            idx_k,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "verify each boundary of the norm/RoPE chain"
)]
fn norm_rope(
    gpu: &mut Gpu,
    ops: &Qsa,
    norm: &RmsNorm,
    gain: &GpuTensor,
    input: &Buffer,
    pos: &Buffer,
    heads: u32,
    rows: u32,
    expected_norm: &[f32],
    expected_rope: &[f32],
) -> Buffer {
    let weighted = blank(gpu, std::mem::size_of_val(expected_norm));
    let rotated = blank(gpu, std::mem::size_of_val(expected_rope));
    let width = u32::try_from(gain.ne[0]).unwrap();
    let shape = [width, heads, rows, 1];
    gpu_run(gpu, |rec| {
        norm.record(
            rec,
            View::contiguous(input.into(), shape)?,
            Some(View::contiguous(gain.all(), [width, 1, 1, 1])?),
            None,
            View::contiguous((&weighted).into(), shape)?,
            1e-6,
        )?;
        rec.barrier();
        ops.rope(
            rec,
            (&weighted).into(),
            pos.into(),
            (&rotated).into(),
            width,
            heads,
            rows,
        )
    });
    assert_f32_bits(
        &format!("{} RMS", gain.name),
        &floats(gpu, &weighted),
        expected_norm,
    );
    assert_f32_bits(
        &format!("{} IMRoPE", gain.name),
        &floats(gpu, &rotated),
        expected_rope,
    );
    rotated
}

fn rotate(gpu: &mut Gpu, ops: &Qsa, input: &Buffer, width: u32, rows: u32) -> Buffer {
    let out = blank(gpu, usize::try_from(4 * width * rows).unwrap());
    gpu_run(gpu, |rec| {
        ops.hadamard(rec, input.into(), (&out).into(), width, rows)
    });
    out
}

fn pool_inputs(pos0: usize, n: usize, pools: usize) -> (Vec<u16>, Vec<i32>, Vec<u32>, Vec<u32>) {
    let mut mask = vec![f16::NEG_INFINITY.to_bits(); pools * n];
    let mut tail = vec![-1; 3 * n];
    let signed = |p| i32::try_from(p).unwrap();
    for t in 0..n {
        let rank = pos0 + t + 1;
        mask[t * pools..t * pools + rank / 4].fill(0);
        for i in 0..rank % 4 {
            tail[t * 3 + i] = signed(rank - i - 1);
        }
    }
    let blocks = (0..u32_dim(pools * 4)).collect();
    // Inactive entries gather slot zero. They are masked by the indexer.
    let representatives = (0..pools)
        .map(|p| if p < (pos0 + n) / 4 { u32_dim(p * 4 + 3) } else { 0 })
        .collect();
    (mask, tail, blocks, representatives)
}

fn assert_top_sets(got: &[i32], want: &[i32], picks: usize) {
    assert_eq!(got.len(), want.len());
    assert_eq!(got.len() % picks, 0);
    for (got, want) in got.chunks_exact(picks).zip(want.chunks_exact(picks)) {
        let mut got = got.to_vec();
        let mut want = want.to_vec();
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want, "unordered TOP_K row");
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "keep independent cache allocations explicit"
)]
fn short_step(
    gpu: &mut Gpu,
    ops: &Qsa,
    dump: &Dump,
    l: &Layer<'_>,
    norms: &Norms,
    k_cache: &Buffer,
    v_cache: &Buffer,
    idx_cache: &Buffer,
) {
    let step = &dump.manifest.steps[usize::try_from(l.step).unwrap()];
    let (pos0, n) = (
        usize::try_from(step.pos0).unwrap(),
        usize::try_from(step.n_tokens).unwrap(),
    );
    let nu = u32_dim(n);
    let pos_vec: Vec<_> = (pos0..pos0 + n).map(|i| i32::try_from(i).unwrap()).collect();
    let pos = upload(gpu, &packed_positions(&pos_vec));
    let ids = upload(
        gpu,
        &(u64::try_from(pos0).unwrap()..u64::try_from(pos0 + n).unwrap()).collect::<Vec<_>>(),
    );

    let k_expected = l.cache("cache_k", "SET_ROWS");
    let v_expected = l.cache("cache_v", "SET_ROWS");
    let idx_expected = l.cache("cache_idx_k", "SET_ROWS");
    let roped_k = l.named("Kcur", "ROPE");
    let weighted_k = l.src(roped_k, 0);
    let src_k = upload(gpu, &l.f32(l.named("Kcur", "MUL_MAT")));
    let src_v = upload(gpu, &l.f32(l.named("Vcur", "MUL_MAT")));
    let key = norm_rope(
        gpu,
        ops,
        &norms.wide,
        &norms.k,
        &src_k,
        &pos,
        2,
        nu,
        &l.f32(weighted_k),
        &l.f32(roped_k),
    );
    let key = rotate(gpu, ops, &key, 256, 2 * nu);
    let value = rotate(gpu, ops, &src_v, 64, 8 * nu);
    for (label, buf, expected) in [
        ("K Hadamard", &key, k_expected),
        ("V Hadamard", &value, v_expected),
    ] {
        assert_f32_bits(label, &floats(gpu, buf), &l.f32(l.src(expected, 0)));
    }
    let raw = l.f32(l.named("indexer_k_raw", "MUL_MAT"));
    let packed: Vec<_> = raw
        .as_chunks::<{ qsa::IDX_DIM }>()
        .0
        .iter()
        .flat_map(|row| row.iter().copied().chain([0.0; qsa::IDX_DIM]))
        .collect();
    let raw = upload(gpu, &packed);
    let cache_width = u32::try_from(k_expected.ne[1]).unwrap();
    let shape = CacheWrite {
        width: 512,
        rows: nu,
        capacity: cache_width,
        stride_blocks: 16,
        offset_blocks: 0,
    };
    gpu_run(gpu, |rec| {
        let ids = CacheIndices::I64((&ids).into());
        ops.set_rows(rec, (&key).into(), ids, k_cache.into(), shape)?;
        ops.set_rows(rec, (&value).into(), ids, v_cache.into(), shape)?;
        ops.set_rows(
            rec,
            (&raw).into(),
            ids,
            idx_cache.into(),
            CacheWrite {
                width: 256,
                stride_blocks: 8,
                ..shape
            },
        )
    });
    assert_bytes("K cache", &bytes(gpu, k_cache), &l.raw(k_expected));
    assert_bytes("V cache", &bytes(gpu, v_cache), &l.raw(v_expected));
    assert_bytes("raw index cache", &bytes(gpu, idx_cache), &l.raw(idx_expected));

    let pooled = l.named("indexer_pool_k_new", "RESHAPE");
    let pooled_rope = l.src(pooled, 0);
    let weighted = l.src(l.src(pooled_rope, 0), 0);
    let mean_node = l.src(l.src(weighted, 0), 0);
    assert_eq!(mean_node.op, "SCALE");
    let pool_count = u32::try_from(pooled.ne[1]).unwrap();
    let pool_scalars = usize::try_from(pool_count).unwrap() * qsa::IDX_DIM;
    let first = Layer { layer: 3, ..*l };
    // This graph input is shared across layers. The scheduler uses an undumped
    // device copy, so find its host-side reshape in the first layer.
    let first_raw = first.named("indexer_k_raw", "MUL_MAT");
    let index_entry = dump.entry(l.step, first_raw.seq - 8).unwrap();
    assert_eq!(
        (index_entry.op.as_str(), index_entry.ty.as_str()),
        ("RESHAPE", "i32")
    );
    assert_eq!(index_entry.ne[0], u64::from(pool_count * 4));
    let pool_ids = first.i32(index_entry);
    let completed = (pos0 + n) / 4 - pos0 / 4;
    let mut representative = Vec::new();
    let mut pool_pos = Vec::new();
    for (i, group) in pool_ids.as_chunks::<4>().0.iter().enumerate() {
        representative.push(u64::try_from(if i < completed { group[3] } else { group[0] }).unwrap());
        pool_pos.push(group[0]);
    }
    let pool_ids = upload(gpu, &pool_ids);
    let pool_rep = upload(gpu, &representative);
    let pool_pos = upload(gpu, &packed_positions(&pool_pos));
    let gathered = blank(gpu, 16 * pool_scalars);
    let partial = [blank(gpu, 4 * pool_scalars), blank(gpu, 4 * pool_scalars)];
    let mean = blank(gpu, 4 * pool_scalars);
    gpu_run(gpu, |rec| {
        ops.pool(
            rec,
            idx_cache.into(),
            (&pool_ids).into(),
            &gathered,
            (&partial[0]).into(),
            (&partial[1]).into(),
            (&mean).into(),
            cache_width,
            8,
            pool_count,
        )
    });
    assert_f32_bits("pooled key mean", &floats(gpu, &mean), &l.f32(mean_node));
    let pooled_keys = norm_rope(
        gpu,
        ops,
        &norms.indexer,
        &norms.idx_k,
        &mean,
        &pool_pos,
        1,
        pool_count,
        &l.f32(weighted),
        &l.f32(pooled),
    );
    let pooled_write = l.entry(&format!("cache_idx_k_l{} (view) (view)", l.layer), "SET_ROWS");
    gpu_run(gpu, |rec| {
        ops.set_rows(
            rec,
            (&pooled_keys).into(),
            CacheIndices::I64((&pool_rep).into()),
            idx_cache.into(),
            CacheWrite {
                width: 128,
                rows: pool_count,
                stride_blocks: 8,
                offset_blocks: 4,
                ..shape
            },
        )
    });
    let pooled_snapshot: Vec<_> = bytes(gpu, idx_cache)
        .as_chunks::<{ IDX_BYTES * 2 }>()
        .0
        .iter()
        .flat_map(|row| row[IDX_BYTES..].iter().copied())
        .collect();
    assert_bytes("pooled index cache", &pooled_snapshot, &l.raw(pooled_write));
    let iq_expected = l.named("indexer_q", "ROPE");
    let iq_weighted = l.src(iq_expected, 0);
    let iq_norm = l.src(iq_weighted, 0);
    let iq_source = l.src(l.src(iq_norm, 0), 0);
    assert_eq!(iq_source.op, "MUL_MAT");
    let iq = upload(gpu, &l.f32(iq_source));
    let iq = norm_rope(
        gpu,
        ops,
        &norms.indexer,
        &norms.idx_q,
        &iq,
        &pos,
        4,
        nu,
        &l.f32(iq_weighted),
        &l.f32(iq_expected),
    );
    let reference = |stem, op| l.named(stem, op);
    let score_node = reference("indexer_score", "LIGHTNING_INDEXER");
    let pools = usize::try_from(score_node.ne[0]).unwrap();
    let picked = pools.min(qsa::TOP_POOLS);
    let (pool_mask, tail_ids, blocks, reps) = pool_inputs(pos0, n, pools);
    let pool_mask = upload(gpu, &pool_mask);
    let tail = upload(gpu, &tail_ids);
    let blocks = upload(gpu, &blocks);
    let reps = upload(gpu, &reps);
    let weights = upload(gpu, &l.f32(l.src(score_node, 2)));
    let keys = upload(gpu, &l.f32(l.src(score_node, 1)));
    let scores = blank(gpu, 4 * pools * n);
    let keys_production = IndexerKeys::CacheQ8 {
        cache: idx_cache.into(),
        indices: (&reps).into(),
        capacity: cache_width,
        stride_blocks: 8,
        offset_blocks: 4,
    };
    for key_src in [IndexerKeys::GatheredF32((&keys).into()), keys_production] {
        gpu_run(gpu, |rec| {
            ops.indexer(
                rec,
                (&iq).into(),
                key_src,
                (&weights).into(),
                (&pool_mask).into(),
                (&scores).into(),
                nu,
                u32_dim(pools),
            )
        });
        assert_f32_bits("indexer score", &floats(gpu, &scores), &l.f32(score_node));
    }
    let top = blank(gpu, 4 * picked * n);
    gpu_run(gpu, |rec| {
        ops.top_k(rec, (&scores).into(), (&top).into(), None, u32_dim(pools), nu)
    });
    assert_top_sets(
        &gpu.download::<i32>(&top).unwrap(),
        &l.i32(reference("indexer_top_k", "TOP_K")),
        picked,
    );
    let mask_node = reference("indexer_sel", "TOP_K_MASK");
    let kv = usize::try_from(mask_node.ne[0]).unwrap();
    let keep = upload(gpu, &l.raw(l.src(mask_node, 0)));
    let mask = blank(gpu, 2 * kv * n);
    let selector = Selection {
        top: (&top).into(),
        scores: (&scores).into(),
        pools: (&blocks).into(),
        tail: (&tail).into(),
        cells: u32_dim(kv),
        tokens: nu,
        pool_count: u32_dim(pools),
        picks: u32_dim(picked),
    };
    gpu_run(gpu, |rec| {
        ops.top_k_mask(rec, selector, (&keep).into(), (&mask).into())
    });
    assert_bytes("dense selector", &bytes(gpu, &mask), &l.raw(mask_node));
    let projected_q = l.f32(reference("Qcur_full", "MUL_MAT"));
    let mut query = Vec::new();
    let mut gate = Vec::new();
    for row in projected_q.as_chunks::<{ Q_WIDTH * 2 }>().0 {
        let (q, g) = qsa::split_query_gate(row);
        query.extend(q);
        gate.extend(g);
    }
    assert_f32_bits("query slice", &query, &l.f32(reference("Qcur_reshaped", "VIEW")));
    assert_f32_bits("gate slice", &gate, &l.f32(reference("gate_reshaped", "CONT")));
    let gate = upload(gpu, &gate);
    let query = upload(gpu, &query);
    let roped_q = reference("Qcur", "ROPE");
    let query = norm_rope(
        gpu,
        ops,
        &norms.wide,
        &norms.q,
        &query,
        &pos,
        16,
        nu,
        &l.f32(l.src(roped_q, 0)),
        &l.f32(roped_q),
    );
    let query = rotate(gpu, ops, &query, 256, 16 * nu);
    let attention = reference("kqv_out", "RESHAPE");
    let flash_node = l.src(attention, 0);
    let permuted_query = l.src(flash_node, 0);
    let query_view = l.src(permuted_query, 0);
    assert_f32_bits("Q Hadamard", &floats(gpu, &query), &l.f32(query_view));
    let flash = FlashAttention::new(gpu, nu, u32_dim(kv), AttentionSelection::DenseMask).unwrap();
    let scratch = Buffer::new(gpu, flash.scratch_bytes().max(4), MemoryKind::Device).unwrap();
    let out = blank(gpu, Q_WIDTH * n * 4);
    gpu_run(gpu, |rec| {
        flash.dispatch(
            rec,
            (&query).into(),
            k_cache.into(),
            v_cache.into(),
            (&mask).into(),
            (&scratch).into(),
            (&out).into(),
        )
    });
    assert_f32_bits("dense attention", &floats(gpu, &out), &l.f32(attention));
    let pregate = rotate(gpu, ops, &out, 64, u32_dim(Q_WIDTH * n / 64));
    assert_f32_bits(
        "attention inverse FWHT",
        &floats(gpu, &pregate),
        &l.f32(reference("attn_pregate", "RESHAPE")),
    );
    let sig = blank(gpu, Q_WIDTH * n * 4);
    let gated = blank(gpu, Q_WIDTH * n * 4);
    let fused = blank(gpu, Q_WIDTH * n * 4);
    gpu_run(gpu, |rec| {
        ops.gate_sigmoid(rec, (&gate).into(), (&sig).into(), nu)?;
        rec.barrier();
        ops.gate_mul(rec, (&sig).into(), (&pregate).into(), (&gated).into(), nu)?;
        ops.gate(rec, (&gate).into(), (&pregate).into(), (&fused).into(), nu)
    });
    assert_f32_bits(
        "attention sigmoid",
        &floats(gpu, &sig),
        &l.f32(reference("gate_sigmoid", "SIGMOID")),
    );
    assert_f32_bits(
        "attention gated",
        &floats(gpu, &gated),
        &l.f32(reference("attn_gated", "MUL")),
    );
    assert_f32_bits(
        "fused attention gated",
        &floats(gpu, &fused),
        &floats(gpu, &gated),
    );

    if l.step == 1 {
        let roi = blank(gpu, Q_WIDTH * 4);
        let rope_in = upload(gpu, &l.f32(l.src(roped_q, 0)));
        let rope = one_op_median(gpu, |rec| {
            ops.rope(rec, (&rope_in).into(), (&pos).into(), (&roi).into(), 256, 16, 1)
        });
        let set = one_op_median(gpu, |rec| {
            ops.set_rows(
                rec,
                (&key).into(),
                CacheIndices::I64((&ids).into()),
                k_cache.into(),
                shape,
            )
        });
        let idx = one_op_median(gpu, |rec| {
            ops.indexer(
                rec,
                (&iq).into(),
                keys_production,
                (&weights).into(),
                (&pool_mask).into(),
                (&scores).into(),
                1,
                u32_dim(pools),
            )
        });
        let topk = one_op_median(gpu, |rec| {
            ops.top_k(rec, (&scores).into(), (&top).into(), None, u32_dim(pools), 1)
        });
        let select = one_op_median(gpu, |rec| {
            ops.top_k_mask(rec, selector, (&keep).into(), (&mask).into())
        });
        let attn = one_op_median(gpu, |rec| {
            flash.dispatch(
                rec,
                (&query).into(),
                k_cache.into(),
                v_cache.into(),
                (&mask).into(),
                (&scratch).into(),
                (&out).into(),
            )
        });
        let fwht256 = one_op_median(gpu, |rec| {
            ops.hadamard(rec, (&roi).into(), (&query).into(), 256, 16)
        });
        let fwht64 = one_op_median(gpu, |rec| {
            ops.hadamard(rec, (&out).into(), (&pregate).into(), 64, 64)
        });
        let gate_sigmoid = one_op_median(gpu, |rec| ops.gate_sigmoid(rec, (&gate).into(), (&sig).into(), 1));
        let gate_mul = one_op_median(gpu, |rec| {
            ops.gate_mul(rec, (&sig).into(), (&pregate).into(), (&gated).into(), 1)
        });
        let gate_fused = one_op_median(gpu, |rec| {
            ops.gate(rec, (&gate).into(), (&pregate).into(), (&fused).into(), 1)
        });
        let pool = one_op_median(gpu, |rec| {
            ops.pool(
                rec,
                idx_cache.into(),
                (&pool_ids).into(),
                &gathered,
                (&partial[0]).into(),
                (&partial[1]).into(),
                (&mean).into(),
                cache_width,
                8,
                pool_count,
            )
        });
        println!(
            "short layer {} medians (µs): ROPE {rope:.3}, FWHT256 {fwht256:.3}, FWHT64 {fwht64:.3}, SET_ROWS {set:.3}, pool {pool:.3}, LIGHTNING_INDEXER {idx:.3}, TOP_K {topk:.3}, TOP_K_MASK {select:.3}, FLASH_ATTN_EXT {attn:.3}, SIGMOID {gate_sigmoid:.3}, MUL {gate_mul:.3}, SIGMOID_MUL {gate_fused:.3}",
            l.layer
        );
    }
    println!(
        "short layer {} step {} n={n}: attention and gate byte-exact",
        l.layer, l.step
    );
}

#[test]
#[ignore = "RX 7900 XTX and oracle/short; run via cargo xtask test-gpu qsa"]
fn qsa_oracle_short() {
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let ops = Qsa::new(&gpu).unwrap();
    let dump = dump("short");
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    for layer in [3, 39] {
        let norms = Norms::new(&mut gpu, &model, layer);
        let l = Layer {
            dump: &dump,
            step: 0,
            layer,
        };
        let capacity = usize::try_from(l.cache("cache_k", "SET_ROWS").ne[1]).unwrap();
        let k = upload(&mut gpu, &vec![0_u8; capacity * KV_BYTES]);
        let v = upload(&mut gpu, &vec![0_u8; capacity * KV_BYTES]);
        let idx = upload(&mut gpu, &vec![0_u8; capacity * IDX_BYTES * 2]);
        for step in &dump.manifest.steps {
            let l = Layer { step: step.step, ..l };
            short_step(&mut gpu, &ops, &dump, &l, &norms, &k, &v, &idx);
        }
    }
    assert_no_validation_errors();
}

fn oracle_needle_step(gpu: &mut Gpu, ops: &Qsa, l: &Layer<'_>) {
    let step = &l.dump.manifest.steps[usize::try_from(l.step).unwrap()];
    let pos = usize::try_from(step.pos0).unwrap();
    let n = usize::try_from(step.n_tokens).unwrap();
    let tokens = u32_dim(n);
    let score_node = l.named("indexer_score", "LIGHTNING_INDEXER");
    let pools = usize::try_from(score_node.ne[0]).unwrap();
    let cells = l.named("indexer_cells", "TOP_K_CELLS");
    let slots = u32::try_from(cells.ne[0]).unwrap();
    let key_node = l.cache("cache_k", "VIEW");
    let value_node = l.cache("cache_v", "VIEW");
    let kv = u32::try_from(key_node.ne[2]).unwrap();
    assert_eq!(key_node.ne, value_node.ne);
    let q = upload(gpu, &l.f32(l.named("Qcur", "ROPE")));
    let q = rotate(gpu, ops, &q, 256, 16 * tokens);
    // Dump::read_raw seeks directly to each VIEW payload. Its logical
    // [256, 2, KV] order is already the cell-major layout used by the shader.
    let key = upload(gpu, &l.raw(key_node));
    let value = upload(gpu, &l.raw(value_node));
    let iq = upload(gpu, &l.f32(l.src(score_node, 0)));
    let keys = l.f32(l.src(score_node, 1));
    let f32_keys = upload(gpu, &keys);
    let packed = qsa::quantize_q8_0(&keys, qsa::Q8Rounding::Rdna3);
    let q8_keys = upload(gpu, &packed);
    let reps = upload(gpu, &(0..u32_dim(pools)).collect::<Vec<_>>());
    let (mask, tail, blocks, _) = pool_inputs(pos, n, pools);
    // The logical pooled key dump holds dequantized Q8_0 rows. Re-encoding
    // must preserve live values before using them to time the direct path.
    let repacked = dequant(&packed, qsa::IDX_DIM);
    let live = (pos + n) / 4 * qsa::IDX_DIM;
    assert_f32_bits("needle re-encoded live keys", &repacked[..live], &keys[..live]);
    let mask = upload(gpu, &mask);
    let tail = upload(gpu, &tail);
    let blocks = upload(gpu, &blocks);
    let weights = upload(gpu, &vec![1.0_f32 / 128.0_f32.sqrt(); n * qsa::IDX_HEADS]);
    let score = blank(gpu, 4 * pools * n);
    let top = blank(gpu, 4 * qsa::TOP_POOLS * n);
    let list = blank(gpu, 4 * usize::try_from(slots).unwrap() * n);
    let selector = Selection {
        top: (&top).into(),
        scores: (&score).into(),
        pools: (&blocks).into(),
        tail: (&tail).into(),
        cells: kv,
        tokens,
        pool_count: u32_dim(pools),
        picks: u32_dim(qsa::TOP_POOLS),
    };
    let direct = IndexerKeys::CacheQ8 {
        cache: (&q8_keys).into(),
        indices: (&reps).into(),
        capacity: u32_dim(pools),
        stride_blocks: 4,
        offset_blocks: 0,
    };
    let index = keyed_recording(|rec, keys| {
        ops.indexer(
            rec,
            (&iq).into(),
            keys,
            (&weights).into(),
            (&mask).into(),
            (&score).into(),
            tokens,
            u32_dim(pools),
        )
    });
    for keys in [IndexerKeys::GatheredF32((&f32_keys).into()), direct] {
        gpu_run(gpu, |rec| index(rec, keys));
        assert_f32_bits("needle indexer scores", &floats(gpu, &score), &l.f32(score_node));
    }
    let topk = recording(|rec| ops.top_k(rec, (&score).into(), (&top).into(), None, u32_dim(pools), tokens));
    let select = recording(|rec| ops.top_k_cells(rec, selector, (&list).into()));
    gpu_run(gpu, |rec| {
        topk(rec)?;
        rec.barrier();
        select(rec)
    });
    let top_node = l.named("indexer_top_k", "TOP_K");
    assert_top_sets(
        &gpu.download::<i32>(&top).unwrap(),
        &l.i32(top_node),
        qsa::TOP_POOLS,
    );
    assert_eq!(
        gpu.download::<i32>(&list).unwrap(),
        l.i32(cells),
        "needle sparse cells"
    );
    let flash = FlashAttention::new(gpu, tokens, kv, AttentionSelection::CellList { slots }).unwrap();
    let scratch = Buffer::new(gpu, flash.scratch_bytes().max(4), MemoryKind::Device).unwrap();
    let out = blank(gpu, 4 * Q_WIDTH * n);
    let flash_run = recording(|rec| {
        flash.dispatch(
            rec,
            (&q).into(),
            (&key).into(),
            (&value).into(),
            (&list).into(),
            (&scratch).into(),
            (&out).into(),
        )
    });
    gpu_run(gpu, flash_run);
    assert_f32_bits(
        "needle sparse attention",
        &floats(gpu, &out),
        &l.f32(l.named("kqv_out", "RESHAPE")),
    );
    if n != 1 {
        println!(
            "needle layer {} step {} n={n}: sparse attention byte-exact",
            l.layer, l.step
        );
        return;
    }

    let indexer = one_op_median(gpu, |rec| index(rec, direct));
    let top = one_op_median(gpu, topk);
    let cells = one_op_median(gpu, select);
    let attention = one_op_median(gpu, flash_run);
    let total = one_op_median(gpu, |rec| {
        index(rec, direct)?;
        rec.barrier();
        topk(rec)?;
        rec.barrier();
        select(rec)?;
        rec.barrier();
        flash_run(rec)
    });
    println!(
        "needle layer {} step {} (µs): indexer {indexer:.3}, top-k {top:.3}, cells {cells:.3}, sparse FA {attention:.3}, chain {total:.3}",
        l.layer, l.step
    );
}

#[test]
#[ignore = "RX 7900 XTX and oracle/needle; run via cargo xtask test-gpu qsa"]
fn qsa_oracle_needle() {
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let ops = Qsa::new(&gpu).unwrap();
    let dump = dump("needle");
    for step in &dump.manifest.steps[1..] {
        for layer in [3, 39] {
            oracle_needle_step(
                &mut gpu,
                &ops,
                &Layer {
                    dump: &dump,
                    step: step.step,
                    layer,
                },
            );
        }
    }
    assert_no_validation_errors();
}

#[test]
#[ignore = "RX 7900 XTX and oracle/short; run via cargo xtask test-gpu qsa"]
fn qsa_oracle_argmax() {
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let ops = Qsa::new(&gpu).unwrap();
    let dump = dump("short");
    for step in &dump.manifest.steps {
        let entry = dump.find(step.step, "result_output").next().unwrap();
        let data = upload(&mut gpu, &dump.read_raw(entry).unwrap());
        let n = u32::try_from(entry.ne[1]).unwrap();
        let work = Buffer::new(&gpu, Qsa::argmax_scratch_bytes(n), MemoryKind::Device).unwrap();
        let ids = blank(&gpu, usize::try_from(n * 4).unwrap());
        let run = recording(|rec| ops.argmax(rec, (&data).into(), (&work).into(), (&ids).into(), n));
        gpu_run(&mut gpu, run);
        let got: Vec<i32> = gpu.download(&ids).unwrap();
        assert_eq!(
            got.iter().map(|&id| i64::from(id)).collect::<Vec<_>>(),
            step.argmax
        );
        if step.step == 1 {
            let time = one_op_median(&mut gpu, run);
            println!("argmax two passes (µs): {time:.3}");
        }
    }
    assert_no_validation_errors();
}
