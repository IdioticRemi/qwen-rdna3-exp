//! Matvec and MoE validation through cargo xtask test-gpu matvec.

use qx_gguf::{GgmlType, MappedModel};
use qx_kernels as kernels;
use qx_model::ops::matvec::{
    Activations, Dense, ExpertRoutes, ExpertShape, Indexed, MatrixShape, MultiAdd, QuantizeQ8_1, RoutedGlu,
    RouterOutputs, RouterTop8, SharedDotAdd, SharedDotInputs, SharedGlu, q8_1_bytes,
};
use qx_model::weights::GpuTensor;
use qx_oracle::{Dump, TensorEntry};
use qx_ref::{dequant::QType, f16, ops};
use qx_vk::{
    Buffer, Gpu, GpuOptions, Kernel, KernelOptions, MemoryKind, Recorder, Result as VkResult, SpecValue,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::path::Path;

fn device(gpu: &Gpu, bytes: u64) -> Buffer {
    Buffer::new(gpu, bytes, MemoryKind::Device).unwrap()
}

fn floats(gpu: &Gpu, count: u32) -> Buffer {
    device(gpu, u64::from(count) * 4)
}

fn upload<T: bytemuck::Pod>(gpu: &mut Gpu, data: &[T]) -> Buffer {
    let mut buffer = device(gpu, std::mem::size_of_val(data) as u64);
    gpu.upload(&mut buffer, data).unwrap();
    buffer
}

fn read(gpu: &mut Gpu, buffer: &Buffer) -> Vec<f32> {
    gpu.download(buffer).unwrap()
}

fn nerr(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    let max_value = want.iter().map(|&v| v.abs()).fold(0.0, f64::max);
    let delta = got
        .iter()
        .zip(want)
        .map(|(&g, &w)| (f64::from(g) - w).abs())
        .fold(0.0, f64::max);
    if max_value == 0.0 {
        delta
    } else {
        delta / max_value
    }
}

fn assert_ref(label: &str, got: &[f32], want: &[f64]) {
    let error = nerr(got, want);
    println!("{label}: qx-ref {error:.3e}");
    assert!(error <= 1e-5, "{label}: max normalized error {error:.3e}");
}

fn compare_fused(label: &str, got: &[f32], unfused: &[f32]) {
    let expected: Vec<_> = unfused.iter().copied().map(f64::from).collect();
    let error = nerr(got, &expected);
    println!("{label}: fused vs unfused nerr {error:.3e}");
    assert!(error <= 1e-5, "{label}: max normalized error {error:.3e}");
}

fn compare_dump(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}");
    let different = got
        .iter()
        .zip(want)
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count();
    let error = nerr(got, &want.iter().copied().map(f64::from).collect::<Vec<_>>());
    println!(
        "{label}: oracle {different}/{} differing, nerr {error:.3e}",
        got.len()
    );
    assert_eq!(different, 0, "{label}: {error:.3e} max normalized error");
}

fn gpu() -> Gpu {
    Gpu::new(GpuOptions::default()).unwrap()
}

fn assert_no_validation_errors() {
    assert_eq!(qx_vk::validation_error_count(), 0);
}

/// Generate valid GGUF blocks with randomized integer codes, scales and K-quant mins.
fn random_weights(rng: &mut StdRng, ty: QType, k: usize, m: usize) -> Vec<u8> {
    let count = k / ty.block_elems() * m;
    let size = ty.block_bytes();
    let mut bytes = vec![0_u8; count * size];
    for block in bytes.chunks_exact_mut(size) {
        rng.fill(block);
        let scale = f16::from_f32(rng.random_range(0.002..0.02)).to_le_bytes();
        match ty {
            QType::F32 => block.copy_from_slice(&rng.random_range(-1.0_f32..1.0).to_le_bytes()),
            QType::Bf16 => {
                let v = rng.random_range(-1.0_f32..1.0).to_bits();
                block.copy_from_slice(&((v >> 16) as u16).to_le_bytes());
            }
            QType::Q6K => block[size - 2..].copy_from_slice(&scale),
            QType::Q4K | QType::Q5K => {
                block[..2].copy_from_slice(&scale);
                let min = f16::from_f32(rng.random_range(0.001..0.01)).to_le_bytes();
                block[2..4].copy_from_slice(&min);
            }
            _ => block[..2].copy_from_slice(&scale),
        }
    }
    bytes
}

fn random_vec(rng: &mut StdRng, count: u32) -> Vec<f32> {
    (0..count).map(|_| rng.random_range(-1.0..1.0)).collect()
}

// Power-of-two scale and random values away from a half-integer code. Independent
// CPU and GPU reciprocals can move a midpoint to opposite sides of the rounding tie.
fn random_q8_input(rng: &mut StdRng, count: u32) -> Vec<f32> {
    (0..count)
        .map(|i| {
            if i % 32 == 0 {
                127.0 / 128.0
            } else {
                (rng.random_range(-126_i32..127) as f32 + 0.125) / 128.0
            }
        })
        .collect()
}

fn q8_codes(x: &[f32]) -> (f32, Vec<f32>) {
    let scale = x.iter().map(|v| v.abs()).fold(0.0, f32::max) / 127.0;
    let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    (scale, x.iter().map(|&v| (v * inv).round()).collect())
}

/// Match the independent f16 sum used by affine K-quant integer dots.
fn reference(ty: QType, weights: &[u8], k: usize, m: usize, x: &[f32], path: Activations) -> Vec<f64> {
    if path == Activations::F32 {
        return ops::matvec(ty, weights, k, m, x).unwrap();
    }
    let mut result = ops::matvec(ty, weights, k, m, &ops::q8_1_roundtrip(x)).unwrap();
    if matches!(ty, QType::Q4K | QType::Q5K) {
        let corrections: Vec<_> = x
            .as_chunks::<32>()
            .0
            .iter()
            .map(|block| {
                let (d, q) = q8_codes(block);
                let sum: f32 = q.iter().sum();
                f64::from(f16::from_f32(d).to_f32()) * f64::from(sum)
                    - f64::from(f16::from_f32(d * sum).to_f32())
            })
            .collect();
        let size = ty.block_bytes();
        let row_bytes = k / ty.block_elems() * size;
        for (y, row) in result.iter_mut().zip(weights.chunks_exact(row_bytes)) {
            for (block, corr) in row.chunks_exact(size).zip(corrections.as_chunks::<8>().0) {
                let dmin = f64::from(f16::from_le_bytes([block[2], block[3]]).to_f32());
                let scales = &block[4..16];
                for (g, &delta) in corr.iter().enumerate() {
                    let min = if g < 4 {
                        scales[g + 4] & 63
                    } else {
                        (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4)
                    };
                    *y += dmin * f64::from(min) * delta;
                }
            }
        }
    }
    result
}

fn quantized_pass<'a>(
    r: &mut Recorder<'a>,
    quant: &'a QuantizeQ8_1,
    path: Activations,
    x: &'a Buffer,
    scratch: &'a Buffer,
    elements: u32,
) -> VkResult<&'a Buffer> {
    if path == Activations::Q8_1 {
        quant.record(r, x.into(), scratch.into(), elements)?;
        r.barrier();
        Ok(scratch)
    } else {
        Ok(x)
    }
}

fn timed_op<'a>(f: impl Fn(&mut Recorder<'a>) -> VkResult<()>) -> impl Fn(&mut Recorder<'a>) -> VkResult<()> {
    f
}

/// Evict one repeated layer's weights before timing. A full decode step exceeds the 96 MiB
/// Infinity Cache, while repeating just one layer can leave its selected weights resident.
struct CacheSweep {
    kernel: Kernel,
    src: Buffer,
    dst: Buffer,
}

impl CacheSweep {
    const CHUNK_FLOATS: u32 = 12 * 1024 * 1024;
    const CHUNK_BYTES: u64 = Self::CHUNK_FLOATS as u64 * 4;
    const CHUNKS: u64 = 4;

    fn new(gpu: &mut Gpu) -> Self {
        let src = device(gpu, Self::CHUNK_BYTES * Self::CHUNKS);
        gpu.run(|r| r.fill(&src, 1.0_f32.to_bits())).unwrap();
        Self {
            kernel: Kernel::new(gpu, &kernels::vec_add::META, &KernelOptions::default()).unwrap(),
            src,
            dst: device(gpu, Self::CHUNK_BYTES),
        }
    }

    fn record<'a>(&'a self, r: &mut Recorder<'a>) -> VkResult<()> {
        let n = Self::CHUNK_FLOATS;
        let push = kernels::vec_add::Push { n, alpha: 1.0 };
        for i in 0..Self::CHUNKS {
            let a = self.src.slice(i * Self::CHUNK_BYTES, Self::CHUNK_BYTES)?;
            r.dispatch_ranges(
                &self.kernel,
                &[a, a, (&self.dst).into()],
                &push,
                [self.kernel.groups_x(n), 1, 1],
            )?;
            r.barrier();
        }
        Ok(())
    }
}

fn hot_and_cold<'a>(
    gpu: &mut Gpu,
    cache: &'a CacheSweep,
    record: impl Fn(&mut Recorder<'a>) -> VkResult<()>,
) -> (f64, f64) {
    (
        median_with_cache(gpu, cache, false, &record),
        median_with_cache(gpu, cache, true, record),
    )
}

/// Warm up with the same streaming pass and collect 51 timestamps per cache condition.
fn median_with_cache<'a>(
    gpu: &mut Gpu,
    cache: &'a CacheSweep,
    sweep_each_sample: bool,
    record: impl Fn(&mut Recorder<'a>) -> VkResult<()>,
) -> f64 {
    let report = gpu
        .run(|r| {
            for i in 0..56 {
                if i == 0 || sweep_each_sample {
                    cache.record(r)?;
                }
                if i >= 5 {
                    r.timestamp(format!("start{i}"))?;
                }
                record(r)?;
                if i >= 5 {
                    r.timestamp(format!("end{i}"))?;
                }
                r.barrier();
            }
            Ok(())
        })
        .unwrap();
    let mut times: Vec<_> = (5..56)
        .map(|i| report.span_ns(&format!("start{i}"), &format!("end{i}")).unwrap() / 1000.0)
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

#[test]
#[ignore = "requires gfx1100 via cargo xtask test-gpu"]
fn matvec_dense_random() {
    let mut gpu = gpu();
    let mut rng = StdRng::seed_from_u64(1614);
    let quant = QuantizeQ8_1::new(&gpu).unwrap();

    let elements = 260;
    let mut values = random_vec(&mut rng, elements);
    values[32..64].fill(0.0);
    let x = upload(&mut gpu, &values);
    let q = device(&gpu, q8_1_bytes(elements));
    gpu.run(|r| quant.record(r, (&x).into(), (&q).into(), elements))
        .unwrap();
    let packed = gpu.download::<u8>(&q).unwrap();
    values.resize(384, 0.0);
    let mut reconstructed = Vec::new();
    for (group, expect) in packed
        .as_chunks::<144>()
        .0
        .iter()
        .zip(values.as_chunks::<128>().0)
    {
        for (sub, x) in expect.as_chunks::<32>().0.iter().enumerate() {
            let (d, codes) = q8_codes(x);
            let scale = f16::from_le_bytes(group[sub * 4..sub * 4 + 2].try_into().unwrap());
            let sum = f16::from_le_bytes(group[sub * 4 + 2..sub * 4 + 4].try_into().unwrap());
            let sum_codes: f32 = codes.iter().sum();
            assert_eq!(scale, f16::from_f32(d));
            assert_eq!(sum, f16::from_f32(d * sum_codes));
            let actual: Vec<_> = group[16 + sub * 32..16 + (sub + 1) * 32]
                .iter()
                .map(|&b| f32::from(b as i8))
                .collect();
            assert_eq!(actual, codes);
            reconstructed.extend(actual.iter().map(|&v| v * scale.to_f32()));
        }
    }
    assert_eq!(reconstructed, ops::q8_1_roundtrip(&values));

    // The fork uses GLSL round(), which permits either neighbor at a tie.
    // gfx1100 lowers it to v_rndne_f32; qx-ref uses Rust round (away from zero).
    // An exact power-of-two scale isolates rounding from reciprocal precision.
    let midpoints = [0.5_f32, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5];
    let mut values = [0.0_f32; 32];
    values[0] = 127.0 / 128.0;
    for (value, midpoint) in values[1..].iter_mut().zip(midpoints) {
        *value = midpoint / 128.0;
    }
    let x = upload(&mut gpu, &values);
    gpu.run(|r| quant.record(r, (&x).into(), (&q).into(), 32))
        .unwrap();
    let packed = gpu.download::<u8>(&q).unwrap();
    let actual: Vec<_> = packed[17..25].iter().map(|&code| code as i8).collect();
    assert_eq!(actual, [0, 2, 2, 4, 0, -2, -2, -4]);
    let delta = actual
        .iter()
        .zip(&ops::q8_1_roundtrip(&values)[1..9])
        .filter(|&(&code, &reference)| f32::from(code) / 128.0 != reference)
        .count();
    assert_eq!(delta, 4);
    println!("quantize_q8_1 midpoint: {delta}/8 codes differ from qx-ref by one code (1/128)");

    for (ty, k, m) in [
        (GgmlType::F32, 2048, 1),
        (GgmlType::BF16, 2048, 7),
        (GgmlType::Q8_0, 2048, 13),
        (GgmlType::Q8_0, 8192, 260),
        (GgmlType::Q6_K, 256, 12),
        (GgmlType::Q6_K, 2048, 12),
        (GgmlType::Q5_K, 2048, 13),
        (GgmlType::from_name("q4_K").unwrap(), 512, 13),
        (GgmlType::IQ4_XS, 2048, 13),
    ] {
        let ty_ref = QType::from_ggml_id(ty.id()).unwrap();
        let weights = random_weights(&mut rng, ty_ref, k as usize, m as usize);
        let w = upload(&mut gpu, &weights);
        for n in 1..=8 {
            let shape = MatrixShape { m, k, n };
            let mut paths = vec![shape.activations(ty)];
            if n == 1 && matches!(ty_ref, QType::Q8_0 | QType::Q4K) {
                paths.push(Activations::Q8_1);
            }
            for path in paths {
                let dense = Dense::with_activations(&gpu, shape, ty, path).unwrap();
                let input = match path {
                    Activations::F32 => random_vec(&mut rng, k * n),
                    Activations::Q8_1 => random_q8_input(&mut rng, k * n),
                };
                let x = upload(&mut gpu, &input);
                let scratch = device(&gpu, q8_1_bytes(k * n));
                let out = floats(&gpu, m * n);
                gpu.run(|r| {
                    let activations = quantized_pass(r, &quant, path, &x, &scratch, k * n)?;
                    dense.record(r, (&w).into(), activations.into(), (&out).into())
                })
                .unwrap();
                let expected: Vec<_> = input
                    .chunks_exact(k as usize)
                    .flat_map(|x| reference(ty_ref, &weights, k as usize, m as usize, x, path))
                    .collect();
                assert_ref(
                    &format!("{} {shape:?} {path:?}", ty.name()),
                    &read(&mut gpu, &out),
                    &expected,
                );
            }
        }
    }
    assert_no_validation_errors();
}

fn open_dump() -> Dump {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    Dump::open(root.join("bench_results/engine/oracle/short")).unwrap()
}

fn source<'a>(dump: &'a Dump, node: &TensorEntry, slot: usize) -> &'a TensorEntry {
    dump.resolve(&node.src[slot])
        .unwrap_or_else(|| panic!("missing source {slot} for {}", node.name))
}

#[test]
#[ignore = "requires gfx1100, the model and short dump via cargo xtask test-gpu"]
fn matvec_dense_oracle() {
    let dump = open_dump();
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let mut gpu = gpu();
    let quant = QuantizeQ8_1::new(&gpu).unwrap();
    let cache = CacheSweep::new(&mut gpu);

    for (weight, baseline) in [
        ("blk.0.attn_qkv_gate.weight", Some(28.30)),
        ("blk.0.ssm_out.weight", Some(12.91)),
        ("blk.3.attn_output.weight", Some(12.91)),
        ("blk.3.attn_q.weight", Some(23.17)),
        ("blk.3.attn_v.weight", Some(3.06)),
        ("blk.0.ssm_beta_alpha.weight", Some(2.23)),
        ("blk.0.ffn_down_shexp.weight", Some(3.83)),
        ("blk.3.indexer.k_proj.weight", Some(4.78)),
        ("blk.3.indexer.q_proj.weight", Some(5.10)),
        ("blk.0.ffn_gate_inp.weight", None),
        ("blk.0.ffn_gate_inp_shexp.weight", None),
        ("blk.0.hc_attn_up.weight", None),
        ("blk.0.hc_attn_down_inject.weight", Some(5.35)),
        ("blk.1.ple_value.weight", Some(15.02)),
        ("blk.1.ple_key.weight", Some(41.05)),
        ("output_hc_down.weight", Some(5.40)),
        ("output_hc_up.weight", Some(4.88)),
        ("output.weight", Some(480.56)),
    ] {
        let w = GpuTensor::upload(&mut gpu, &model, weight).unwrap();
        let host = model.require(weight).unwrap();
        let (k, m) = match *w.ne.as_slice() {
            [k] => (k, 1),
            [k, m] => (k, m),
            _ => panic!("expected a dense weight tensor for {weight}, got {:?}", w.ne),
        };
        let (k, m) = (u32::try_from(k).unwrap(), u32::try_from(m).unwrap());
        let ty_ref = QType::from_ggml_id(w.ty.id()).unwrap();
        for step in [1, 9, 10] {
            let node = dump
                .tensors()
                .iter()
                .find(|t| {
                    t.step == step && t.op == "MUL_MAT" && t.src.first().is_some_and(|s| s.name == weight)
                })
                .unwrap_or_else(|| panic!("missing {weight} at step {step}"));
            let n = u32::try_from(node.ne[1]).unwrap();
            let shape = MatrixShape { m, k, n };
            let projected = Dense::new(&gpu, shape, w.ty).unwrap();
            let activation = if node.src[1].name == "Vulkan0#ple_embd#0" {
                // The scheduler's host-to-device copy has no payload entry.
                // Its named producer is the same contiguous f32 activation.
                let entry = dump.find(step, "ple_embd").next().unwrap();
                assert_eq!(entry.ne, node.src[1].ne);
                entry
            } else {
                source(&dump, node, 1)
            };
            let input = dump.read_f32(activation).unwrap();
            assert_eq!(input.len(), (k * n) as usize, "{weight}");
            let x = upload(&mut gpu, &input);
            let scratch = device(&gpu, q8_1_bytes(k * n));
            let out = floats(&gpu, m * n);
            let record = timed_op(|r| {
                let x = quantized_pass(r, &quant, projected.activations(), &x, &scratch, k * n)?;
                projected.record(r, w.all(), x.into(), (&out).into())
            });
            gpu.run(&record).unwrap();
            let actual = read(&mut gpu, &out);
            let label = format!("{weight} n={n}");
            compare_dump(&label, &actual, &dump.read_f32(node).unwrap());
            // Sample output rows from the real matrix. Always verify the complete oracle payload.
            let sampled = m.min(24) as usize;
            let sample_weights = &host.bytes[..usize::try_from(w.row_bytes()).unwrap() * sampled];
            for (token, activation) in input.chunks_exact(k as usize).enumerate() {
                let expected = reference(
                    ty_ref,
                    sample_weights,
                    k as usize,
                    sampled,
                    activation,
                    projected.activations(),
                );
                let start = token * m as usize;
                assert_ref(&label, &actual[start..start + sampled], &expected);
            }
            if step == 1 {
                let (hot, cold) = if matches!(
                    weight,
                    "blk.0.hc_attn_down_inject.weight" | "output_hc_down.weight"
                ) {
                    let scaled = dump
                        .tensors()
                        .iter()
                        .find(|t| {
                            t.step == step
                                && t.op == "SCALE"
                                && t.src.first().and_then(qx_oracle::SrcRef::key) == Some(node.key())
                        })
                        .unwrap();
                    let timings = hot_and_cold(&mut gpu, &cache, |r| {
                        projected.record_scaled(r, w.all(), (&x).into(), (&out).into(), 0.25)
                    });
                    compare_dump(
                        "MUL_MAT_SCALE",
                        &read(&mut gpu, &out),
                        &dump.read_f32(scaled).unwrap(),
                    );
                    timings
                } else {
                    hot_and_cold(&mut gpu, &cache, record)
                };
                println!("{label}: {hot:.2} us cache-hot, {cold:.2} us cache-swept, fork {baseline:?} us");
                if projected.activations() == Activations::Q8_1 {
                    let (hot, cold) = hot_and_cold(&mut gpu, &cache, |r| {
                        quant.record(r, (&x).into(), (&scratch).into(), k)
                    });
                    println!(
                        "quantize_q8_1 x4 K={k}: {hot:.2} us cache-hot, {cold:.2} us cache-swept (no separate fork entry)"
                    );
                }
            }
        }
    }
    assert_no_validation_errors();
}

const HIDDEN: u32 = 2048;
const FFN: u32 = 512;
const EXPERTS: u32 = 256;
const SLOTS: u32 = 8;
const CLAMP_MIN: f32 = f32::from_bits(0x3880_0000);

fn matrix(m: u32, k: u32, n: u32) -> MatrixShape {
    MatrixShape { m, k, n }
}

fn expert(matrix: MatrixShape, input_rows: u32, id_stride: u32) -> ExpertShape {
    ExpertShape {
        matrix,
        experts: EXPERTS,
        slots: SLOTS,
        input_rows,
        id_stride,
    }
}

fn binary_push(a: [u32; 2], b: [u32; 2], dst: [u32; 2]) -> kernels::matvec_mul::Push {
    let [ax, ay] = a;
    let [bx, by] = b;
    let [dx, dy] = dst;
    kernels::matvec_mul::Push {
        ne: dx * dy,
        ne00: ax,
        ne01: ay,
        ne02: 1,
        ne03: 1,
        nb00: 1,
        nb01: ax,
        nb02: ax * ay,
        nb03: ax * ay,
        ne10: bx,
        ne11: by,
        ne12: 1,
        ne13: 1,
        nb10: 1,
        nb11: bx,
        nb12: bx * by,
        nb13: bx * by,
        ne20: dx,
        ne21: dy,
        ne22: 1,
        ne23: 1,
        nb20: 1,
        nb21: dx,
        nb22: dx * dy,
        nb23: dx * dy,
        ..Default::default()
    }
}

fn swiglu<'a>(
    r: &mut Recorder<'a>,
    kernel: &'a Kernel,
    gate: &'a Buffer,
    up: &'a Buffer,
    dst: &'a Buffer,
    width: u32,
    rows: u32,
) -> VkResult<()> {
    // All FFN dimensions used here are powers of two, so fastdiv uses a shift.
    let count = width * rows;
    let push = kernels::matvec_swiglu::Push {
        N: count,
        ne00: width,
        ne20: width,
        mode: 2,
        nb00: 1,
        nb01: width,
        nb02: count,
        nb03: count,
        nb10: 1,
        nb11: width,
        nb12: count,
        nb13: count,
        nb20: 1,
        nb21: width,
        nb22: count,
        nb23: count,
        ne21: rows,
        ne22: 1,
        ne2_012L: count.ilog2(),
        ne2_01L: count.ilog2(),
        ne2_0L: width.ilog2(),
        ..Default::default()
    };
    r.dispatch(kernel, &[gate, up, dst], &push, [count.div_ceil(512), 1, 1])
}

fn q4_k() -> GgmlType {
    GgmlType::from_name("q4_K").unwrap()
}

struct UnfusedFfn {
    router: Dense,
    softmax: Kernel,
    argsort: Kernel,
    gather: Kernel,
    sum: Kernel,
    clamp: Kernel,
    div: Kernel,
    quantize: QuantizeQ8_1,
    gate_up: Indexed,
    down: Indexed,
    swiglu: Kernel,
    mul: Kernel,
    add: Kernel,
    shared_gate_up: Dense,
    shared_down: Dense,
    shared_gate_dot: Dense,
    sigmoid: Kernel,
}

impl UnfusedFfn {
    fn new(gpu: &Gpu) -> Self {
        macro_rules! kernel {
            ($name:ident $(, $spec:ident = $value:expr)*) => {
                Kernel::new(gpu, &kernels::$name::META, &KernelOptions {
                    spec: vec![$((kernels::$name::spec::$spec, $value)),*],
                    ..Default::default()
                }).unwrap()
            };
        }
        Self {
            router: Dense::new(gpu, matrix(EXPERTS, HIDDEN, 1), GgmlType::F32).unwrap(),
            softmax: kernel!(matvec_softmax, BLOCK_SIZE = SpecValue::U32(64)),
            argsort: kernel!(
                matvec_argsort,
                BLOCK_SIZE = SpecValue::I32(256),
                NCOLS_PADDED_LOG2 = SpecValue::I32(8)
            ),
            gather: kernel!(matvec_gather),
            sum: kernel!(matvec_sum_rows_short, BLOCK_SIZE = SpecValue::U32(256)),
            clamp: kernel!(matvec_clamp),
            div: kernel!(matvec_div),
            quantize: QuantizeQ8_1::new(gpu).unwrap(),
            gate_up: Indexed::new(gpu, expert(matrix(FFN, HIDDEN, 1), 1, EXPERTS), GgmlType::IQ4_XS).unwrap(),
            down: Indexed::new(gpu, expert(matrix(HIDDEN, FFN, 1), SLOTS, EXPERTS), q4_k()).unwrap(),
            swiglu: kernel!(matvec_swiglu),
            mul: kernel!(matvec_mul),
            add: kernel!(matvec_add, NOREPEAT = SpecValue::Bool(true)),
            shared_gate_up: Dense::new(gpu, matrix(FFN, HIDDEN, 1), GgmlType::Q8_0).unwrap(),
            shared_down: Dense::new(gpu, matrix(HIDDEN, FFN, 1), GgmlType::Q8_0).unwrap(),
            shared_gate_dot: Dense::new(gpu, matrix(1, HIDDEN, 1), GgmlType::F32).unwrap(),
            sigmoid: kernel!(matvec_sigmoid),
        }
    }

    fn record<'a>(&'a self, gpu: &mut Gpu, weights: &'a FfnWeights, input: &'a Buffer, b: &'a FfnBuffers) {
        gpu.run(|r| {
            self.router
                .record(r, weights.router.all(), input.into(), (&b.logits).into())?;
            r.barrier();
            let softmax = kernels::matvec_softmax::Push {
                KX: EXPERTS,
                ne00: EXPERTS,
                ne01: 1,
                ne02: 1,
                scale: 1.0,
                n_head_log2: 1,
                nrows_x: 1,
                m0: 1.0,
                m1: 1.0,
                ..Default::default()
            };
            r.dispatch(
                &self.softmax,
                &[&b.logits, &b.logits, &b.logits, &b.probs],
                &softmax,
                [1, 1, 1],
            )?;
            r.barrier();
            let argsort = kernels::matvec_argsort::Push {
                ncols: EXPERTS,
                ncols_padded: EXPERTS,
                ncols_padded_log2: EXPERTS.ilog2(),
                nrows: 1,
                order: 1,
                ..Default::default()
            };
            r.dispatch(&self.argsort, &[&b.probs, &b.ids], &argsort, [1, 1, 1])?;
            r.barrier();
            r.dispatch(
                &self.gather,
                &[&b.probs, &b.ids, &b.route_raw],
                &binary_push([1, EXPERTS], [SLOTS, 1], [1, SLOTS]),
                [1, SLOTS, 1],
            )?;
            r.barrier();
            let sum = kernels::matvec_sum_rows_short::Push {
                n_cols: SLOTS,
                ne01: 1,
                ne02: 1,
                ne03: 1,
                nb01: SLOTS,
                nb02: SLOTS,
                nb03: SLOTS,
                nb11: 1,
                nb12: 1,
                nb13: 1,
                weight: 1.0,
                ..Default::default()
            };
            r.dispatch(&self.sum, &[&b.route_raw, &b.route_sum], &sum, [1, 1, 1])?;
            r.barrier();
            let clamp = kernels::matvec_clamp::Push {
                ne: 1,
                ne00: 1,
                ne01: 1,
                ne02: 1,
                ne03: 1,
                nb00: 1,
                nb01: 1,
                nb02: 1,
                nb03: 1,
                ne10: 1,
                ne11: 1,
                ne12: 1,
                ne13: 1,
                nb10: 1,
                nb11: 1,
                nb12: 1,
                nb13: 1,
                param1: CLAMP_MIN,
                param2: f32::INFINITY,
                ..Default::default()
            };
            r.dispatch(&self.clamp, &[&b.route_sum, &b.route_clamped], &clamp, [1, 1, 1])?;
            r.barrier();
            r.dispatch(
                &self.div,
                &[&b.route_raw, &b.route_clamped, &b.route],
                &binary_push([SLOTS, 1], [1, 1], [SLOTS, 1]),
                [1, 1, 1],
            )?;
            self.quantize.record(r, input.into(), (&b.q8).into(), HIDDEN)?;
            self.shared_gate_up.record(
                r,
                weights.shared_gate.all(),
                input.into(),
                (&b.shared_gate).into(),
            )?;
            self.shared_gate_up
                .record(r, weights.shared_up.all(), input.into(), (&b.shared_up).into())?;
            self.shared_gate_dot.record(
                r,
                weights.shared_dot.all(),
                input.into(),
                (&b.shared_logit).into(),
            )?;
            r.barrier();
            self.gate_up.record(
                r,
                weights.gate.all(),
                (&b.q8).into(),
                ExpertRoutes {
                    ids: (&b.ids).into(),
                    weights: None,
                },
                (&b.gate).into(),
            )?;
            self.gate_up.record(
                r,
                weights.up.all(),
                (&b.q8).into(),
                ExpertRoutes {
                    ids: (&b.ids).into(),
                    weights: None,
                },
                (&b.up).into(),
            )?;
            swiglu(
                r,
                &self.swiglu,
                &b.shared_gate,
                &b.shared_up,
                &b.shared_glu,
                FFN,
                1,
            )?;
            let sigmoid = kernels::matvec_sigmoid::Push {
                ne: 1,
                ne00: 1,
                ne01: 1,
                ne02: 1,
                ne03: 1,
                nb00: 1,
                nb01: 1,
                nb02: 1,
                nb03: 1,
                ne10: 1,
                ne11: 1,
                ne12: 1,
                ne13: 1,
                nb10: 1,
                nb11: 1,
                nb12: 1,
                nb13: 1,
                ..Default::default()
            };
            r.dispatch(
                &self.sigmoid,
                &[&b.shared_logit, &b.shared_sigmoid],
                &sigmoid,
                [1, 1, 1],
            )?;
            r.barrier();
            swiglu(r, &self.swiglu, &b.gate, &b.up, &b.glu, FFN, SLOTS)?;
            self.shared_down.record(
                r,
                weights.shared_down.all(),
                (&b.shared_glu).into(),
                (&b.shared).into(),
            )?;
            r.barrier();
            self.down.record(
                r,
                weights.down.all(),
                (&b.glu).into(),
                ExpertRoutes {
                    ids: (&b.ids).into(),
                    weights: None,
                },
                (&b.down).into(),
            )?;
            let mul_scalar = binary_push([HIDDEN, 1], [1, 1], [HIDDEN, 1]);
            r.dispatch(
                &self.mul,
                &[&b.shared, &b.shared_sigmoid, &b.shared_gated],
                &mul_scalar,
                [1, HIDDEN / 512, 1],
            )?;
            r.barrier();
            r.dispatch(
                &self.mul,
                &[&b.down, &b.route, &b.weighted],
                &binary_push([HIDDEN, SLOTS], [1, SLOTS], [HIDDEN, SLOTS]),
                [1, HIDDEN * SLOTS / 512, 1],
            )?;
            r.barrier();
            let slots = expert_rows(&b.weighted);
            let add = binary_push([HIDDEN, 1], [HIDDEN, 1], [HIDDEN, 1]);
            let mut accumulator = slots[0];
            for (slot, sum) in slots[1..].iter().zip(&b.partials) {
                r.dispatch_ranges(
                    &self.add,
                    &[accumulator, *slot, sum.into(), sum.into()],
                    &add,
                    [1, HIDDEN / 512, 1],
                )?;
                r.barrier();
                accumulator = sum.into();
            }
            r.dispatch_ranges(
                &self.add,
                &[
                    accumulator,
                    (&b.shared_gated).into(),
                    (&b.out).into(),
                    (&b.out).into(),
                ],
                &add,
                [1, HIDDEN / 512, 1],
            )
        })
        .unwrap();
    }
}

fn expert_rows(buffer: &Buffer) -> [qx_vk::BufRef<'_>; SLOTS as usize] {
    std::array::from_fn(|i| {
        buffer
            .slice(i as u64 * u64::from(HIDDEN) * 4, u64::from(HIDDEN) * 4)
            .unwrap()
    })
}

struct FfnWeights {
    router: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    shared_gate: GpuTensor,
    shared_up: GpuTensor,
    shared_down: GpuTensor,
    shared_dot: GpuTensor,
}

impl FfnWeights {
    fn upload(gpu: &mut Gpu, model: &MappedModel, layer: u32) -> Self {
        let mut get = |name| GpuTensor::upload(gpu, model, &format!("blk.{layer}.{name}.weight")).unwrap();
        Self {
            router: get("ffn_gate_inp"),
            gate: get("ffn_gate_exps"),
            up: get("ffn_up_exps"),
            down: get("ffn_down_exps"),
            shared_gate: get("ffn_gate_shexp"),
            shared_up: get("ffn_up_shexp"),
            shared_down: get("ffn_down_shexp"),
            shared_dot: get("ffn_gate_inp_shexp"),
        }
    }
}

struct FfnBuffers {
    q8: Buffer,
    logits: Buffer,
    probs: Buffer,
    ids: Buffer,
    route_raw: Buffer,
    route_sum: Buffer,
    route_clamped: Buffer,
    route: Buffer,
    gate: Buffer,
    up: Buffer,
    glu: Buffer,
    down: Buffer,
    weighted: Buffer,
    partials: [Buffer; SLOTS as usize - 1],
    shared_gate: Buffer,
    shared_up: Buffer,
    shared_glu: Buffer,
    shared: Buffer,
    shared_logit: Buffer,
    shared_sigmoid: Buffer,
    shared_gated: Buffer,
    out: Buffer,
}

impl FfnBuffers {
    fn new(gpu: &Gpu) -> Self {
        let f = |n| floats(gpu, n);
        Self {
            q8: device(gpu, q8_1_bytes(HIDDEN)),
            logits: f(EXPERTS),
            probs: f(EXPERTS),
            ids: f(EXPERTS),
            route_raw: f(SLOTS),
            route_sum: f(1),
            route_clamped: f(1),
            route: f(SLOTS),
            gate: f(FFN * SLOTS),
            up: f(FFN * SLOTS),
            glu: f(FFN * SLOTS),
            down: f(HIDDEN * SLOTS),
            weighted: f(HIDDEN * SLOTS),
            partials: std::array::from_fn(|_| f(HIDDEN)),
            shared_gate: f(FFN),
            shared_up: f(FFN),
            shared_glu: f(FFN),
            shared: f(HIDDEN),
            shared_logit: f(1),
            shared_sigmoid: f(1),
            shared_gated: f(HIDDEN),
            out: f(HIDDEN),
        }
    }
}

struct FusedFfn {
    quantize: QuantizeQ8_1,
    router: RouterTop8,
    routed_glu: RoutedGlu,
    routed_down: Indexed,
    multi_add: MultiAdd,
    shared_glu: SharedGlu,
    shared_down: Dense,
    shared_dot: SharedDotAdd,
    scratch: Buffer,
}

impl FusedFfn {
    fn new(gpu: &mut Gpu) -> Self {
        let scratch = device(gpu, RouterTop8::SCRATCH_BYTES);
        gpu.run(|r| r.fill(&scratch, 0)).unwrap();
        Self {
            quantize: QuantizeQ8_1::new(gpu).unwrap(),
            router: RouterTop8::new(gpu).unwrap(),
            routed_glu: RoutedGlu::new(gpu, expert(matrix(FFN, HIDDEN, 1), 1, SLOTS)).unwrap(),
            routed_down: Indexed::new(gpu, expert(matrix(HIDDEN, FFN, 1), SLOTS, SLOTS), q4_k()).unwrap(),
            multi_add: MultiAdd::new(gpu, SLOTS as usize).unwrap(),
            shared_glu: SharedGlu::new(gpu, matrix(FFN, HIDDEN, 1)).unwrap(),
            shared_down: Dense::new(gpu, matrix(HIDDEN, FFN, 1), GgmlType::Q8_0).unwrap(),
            shared_dot: SharedDotAdd::new(gpu).unwrap(),
            scratch,
        }
    }

    fn router<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        w: &'a FfnWeights,
        input: &'a Buffer,
        b: &'a FfnBuffers,
    ) -> VkResult<()> {
        self.router.record(
            r,
            HIDDEN,
            w.router.all(),
            input.into(),
            RouterOutputs {
                weights: (&b.route).into(),
                ids: (&b.ids).into(),
                scratch: (&self.scratch).into(),
            },
        )
    }

    fn routed_glu<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        w: &'a FfnWeights,
        input: &'a Buffer,
        b: &'a FfnBuffers,
    ) -> VkResult<()> {
        self.quantize.record(r, input.into(), (&b.q8).into(), HIDDEN)?;
        r.barrier();
        self.routed_glu.record(
            r,
            w.gate.all(),
            w.up.all(),
            (&b.q8).into(),
            (&b.ids).into(),
            (&b.glu).into(),
        )
    }

    fn routed_down<'a>(&'a self, r: &mut Recorder<'a>, w: &'a FfnWeights, b: &'a FfnBuffers) -> VkResult<()> {
        self.routed_down.record(
            r,
            w.down.all(),
            (&b.glu).into(),
            ExpertRoutes {
                ids: (&b.ids).into(),
                weights: Some((&b.route).into()),
            },
            (&b.weighted).into(),
        )
    }

    fn multi_add<'a>(&'a self, r: &mut Recorder<'a>, b: &'a FfnBuffers) -> VkResult<()> {
        self.multi_add
            .record(r, &expert_rows(&b.weighted), (&b.partials[6]).into(), HIDDEN)
    }

    fn shared_glu<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        w: &'a FfnWeights,
        input: &'a Buffer,
        b: &'a FfnBuffers,
    ) -> VkResult<()> {
        self.shared_glu.record(
            r,
            w.shared_gate.all(),
            w.shared_up.all(),
            input.into(),
            (&b.shared_glu).into(),
        )
    }

    fn shared_down<'a>(&'a self, r: &mut Recorder<'a>, w: &'a FfnWeights, b: &'a FfnBuffers) -> VkResult<()> {
        self.shared_down
            .record(r, w.shared_down.all(), (&b.shared_glu).into(), (&b.shared).into())
    }

    fn shared_dot<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        w: &'a FfnWeights,
        input: &'a Buffer,
        b: &'a FfnBuffers,
    ) -> VkResult<()> {
        self.shared_dot.record(
            r,
            [HIDDEN, HIDDEN],
            SharedDotInputs {
                routed: (&b.partials[6]).into(),
                shared: (&b.shared).into(),
                gate: w.shared_dot.all(),
                activation: input.into(),
            },
            (&b.out).into(),
        )
    }

    fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        w: &'a FfnWeights,
        input: &'a Buffer,
        b: &'a FfnBuffers,
    ) -> VkResult<()> {
        self.router(r, w, input, b)?;
        r.barrier();
        self.routed_glu(r, w, input, b)?;
        r.barrier();
        self.routed_down(r, w, b)?;
        r.barrier();
        self.multi_add(r, b)?;
        self.shared_glu(r, w, input, b)?;
        r.barrier();
        self.shared_down(r, w, b)?;
        r.barrier();
        self.shared_dot(r, w, input, b)
    }
}

fn layer_node(dump: &Dump, step: u32, layer: u32, stem: &str) -> TensorEntry {
    let name = format!("{stem}-{layer}");
    dump.find(step, &name)
        .last()
        .unwrap_or_else(|| panic!("missing step {step} {name}"))
        .clone()
}

#[test]
#[ignore = "requires gfx1100, the model and short dump via cargo xtask test-gpu"]
fn matvec_moe_layer_oracle() {
    let dump = open_dump();
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let mut gpu = gpu();
    let unfused = UnfusedFfn::new(&gpu);
    let fused = FusedFfn::new(&mut gpu);
    let cache = CacheSweep::new(&mut gpu);
    for layer in [0, 3] {
        let node = |stem| layer_node(&dump, 1, layer, stem);
        let b = FfnBuffers::new(&gpu);
        let f = FfnBuffers::new(&gpu);
        let w = FfnWeights::upload(&mut gpu, &model, layer);
        let input = dump.read_f32(source(&dump, &node("ffn_moe_logits"), 1)).unwrap();
        let x = upload(&mut gpu, &input);
        unfused.record(&mut gpu, &w, &x, &b);
        for (stem, buf) in [
            ("ffn_moe_logits", &b.logits),
            ("ffn_moe_probs", &b.probs),
            ("ffn_moe_weights", &b.route_raw),
            ("ffn_moe_weights_sum", &b.route_sum),
            ("ffn_moe_weights_sum_clamped", &b.route_clamped),
            ("ffn_moe_weights_norm", &b.route),
            ("ffn_moe_gate", &b.gate),
            ("ffn_moe_up", &b.up),
            ("ffn_moe_swiglu", &b.glu),
            ("ffn_moe_down", &b.down),
            ("ffn_moe_weighted", &b.weighted),
            ("ffn_gate", &b.shared_gate),
            ("ffn_up", &b.shared_up),
            ("ffn_swiglu", &b.shared_glu),
            ("ffn_shexp", &b.shared),
            ("shared_expert_gate", &b.shared_logit),
            ("shared_expert_gate_sigmoid", &b.shared_sigmoid),
            ("ffn_shexp_gated", &b.shared_gated),
            ("ffn_out", &b.out),
        ] {
            let at = node(stem);
            compare_dump(&at.name, &read(&mut gpu, buf), &dump.read_f32(&at).unwrap());
        }
        let argsort = gpu.download::<i32>(&b.ids).unwrap();
        assert_eq!(argsort, dump.read_i32(&node("ffn_moe_argsort")).unwrap());
        let oracle_ids = dump.read_i32(&node("ffn_moe_topk")).unwrap();
        assert_eq!(&argsort[..SLOTS as usize], oracle_ids.as_slice());

        let moe_out = node("ffn_moe_out");
        let mut add = &moe_out;
        for partial in b.partials.iter().rev() {
            compare_dump(&add.name, &read(&mut gpu, partial), &dump.read_f32(add).unwrap());
            add = source(&dump, add, 0);
        }

        gpu.run(|r| fused.record(r, &w, &x, &f)).unwrap();
        let fused_ids = gpu.download::<i32>(&f.ids).unwrap();
        assert_eq!(&fused_ids[..SLOTS as usize], oracle_ids.as_slice());
        for (label, got, want) in [
            ("MUL_MAT_TOPK_MOE weights", &f.route, &b.route),
            ("MUL_MAT_ID_VEC_GLU", &f.glu, &b.glu),
            ("MUL_MAT_ID_MUL", &f.weighted, &b.weighted),
            ("MULTI_ADD", &f.partials[6], &b.partials[6]),
            ("MUL_MAT_VEC_F32_GLU", &f.shared_glu, &b.shared_glu),
            ("shared down", &f.shared, &b.shared),
            ("SIGMOID_DOT_MUL_ADD", &f.out, &b.out),
        ] {
            let got = read(&mut gpu, got);
            let want = read(&mut gpu, want);
            compare_fused(&format!("layer {layer} {label}"), &got, &want);
        }

        let timings = [
            (
                "MUL_MAT_TOPK_MOE",
                hot_and_cold(&mut gpu, &cache, |r| fused.router(r, &w, &x, &f)),
                8.32,
            ),
            (
                "MUL_MAT_ID_VEC_GLU incl. quantize",
                hot_and_cold(&mut gpu, &cache, |r| fused.routed_glu(r, &w, &x, &f)),
                17.08,
            ),
            (
                "MUL_MAT_ID_MUL",
                hot_and_cold(&mut gpu, &cache, |r| fused.routed_down(r, &w, &f)),
                9.65,
            ),
            (
                "MULTI_ADD",
                hot_and_cold(&mut gpu, &cache, |r| fused.multi_add(r, &f)),
                2.18,
            ),
            (
                "MUL_MAT_VEC_F32_GLU",
                hot_and_cold(&mut gpu, &cache, |r| fused.shared_glu(r, &w, &x, &f)),
                9.68,
            ),
            (
                "shared down",
                hot_and_cold(&mut gpu, &cache, |r| fused.shared_down(r, &w, &f)),
                3.83,
            ),
            (
                "SIGMOID_DOT_MUL_ADD",
                hot_and_cold(&mut gpu, &cache, |r| fused.shared_dot(r, &w, &x, &f)),
                4.00,
            ),
        ];
        for (name, (hot, cold), fork) in timings {
            println!(
                "layer {layer} {name}: {hot:.2} us cache-hot, {cold:.2} us cache-swept, fork {fork:.2} us"
            );
        }
        let (hot, cold) = hot_and_cold(&mut gpu, &cache, |r| fused.record(r, &w, &x, &f));
        let fork_sum: f64 = timings.iter().map(|t| t.2).sum();
        println!(
            "layer {layer} fused chain: {hot:.2} us cache-hot, {cold:.2} us cache-swept, fork sum {fork_sum:.2} us"
        );
    }
    assert_no_validation_errors();
}

#[test]
#[ignore = "requires gfx1100 via cargo xtask test-gpu"]
fn matvec_moe_random() {
    let mut gpu = gpu();
    let mut rng = StdRng::seed_from_u64(512);
    let quant = QuantizeQ8_1::new(&gpu).unwrap();

    let k = HIDDEN;
    let m = 16;
    let shape = matrix(m, k, 1);
    let x_cpu = random_vec(&mut rng, k);
    let x = upload(&mut gpu, &x_cpu);
    let gate_cpu = random_weights(&mut rng, QType::Q8_0, k as usize, m as usize);
    let up_cpu = random_weights(&mut rng, QType::Q8_0, k as usize, m as usize);
    let gate = upload(&mut gpu, &gate_cpu);
    let up = upload(&mut gpu, &up_cpu);
    let glu = SharedGlu::new(&gpu, shape).unwrap();
    let glu_out = floats(&gpu, m);
    gpu.run(|r| glu.record(r, (&gate).into(), (&up).into(), (&x).into(), (&glu_out).into()))
        .unwrap();
    let project = |w: &[u8]| ops::matvec(QType::Q8_0, w, k as usize, m as usize, &x_cpu).unwrap();
    let want: Vec<_> = project(&gate_cpu)
        .into_iter()
        .zip(project(&up_cpu))
        .map(|(g, u)| ops::silu(g) * u)
        .collect();
    assert_ref("random shared GLU", &read(&mut gpu, &glu_out), &want);

    let router_data = random_vec(&mut rng, k * EXPERTS);
    let router = upload(&mut gpu, &router_data);
    let router_kernel = RouterTop8::new(&gpu).unwrap();
    let scratch = device(&gpu, RouterTop8::SCRATCH_BYTES);
    let ids = floats(&gpu, SLOTS);
    let weights = floats(&gpu, SLOTS);
    gpu.run(|r| {
        r.fill(&scratch, 0)?;
        r.barrier();
        router_kernel.record(
            r,
            k,
            (&router).into(),
            (&x).into(),
            RouterOutputs {
                weights: (&weights).into(),
                ids: (&ids).into(),
                scratch: (&scratch).into(),
            },
        )
    })
    .unwrap();
    let logits = ops::matvec(
        QType::F32,
        bytemuck::cast_slice(&router_data),
        k as usize,
        EXPERTS as usize,
        &x_cpu,
    )
    .unwrap();
    #[allow(clippy::cast_possible_truncation, reason = "The router receives f32 logits")]
    let logits: Vec<_> = logits.into_iter().map(|v| v as f32).collect();
    let (expect_ids, expect_weights) = ops::moe_route(&logits, SLOTS as usize);
    assert_eq!(
        gpu.download::<i32>(&ids).unwrap(),
        expect_ids
            .into_iter()
            .map(|v| i32::try_from(v).unwrap())
            .collect::<Vec<_>>()
    );
    assert_ref(
        "random fused router weights",
        &read(&mut gpu, &weights),
        &expect_weights,
    );

    let moe: Vec<_> = (0..SLOTS).map(|_| random_vec(&mut rng, m)).collect();
    let sources: Vec<_> = moe.iter().map(|data| upload(&mut gpu, data)).collect();
    let moe_out = floats(&gpu, m);
    let multi = MultiAdd::new(&gpu, SLOTS as usize).unwrap();
    gpu.run(|r| {
        multi.record(
            r,
            &sources.iter().map(Into::into).collect::<Vec<_>>(),
            (&moe_out).into(),
            m,
        )
    })
    .unwrap();
    let moe_ref: Vec<_> = (0..m as usize)
        .map(|i| moe.iter().map(|slot| f64::from(slot[i])).sum::<f64>())
        .collect();
    assert_ref("random multi-add", &read(&mut gpu, &moe_out), &moe_ref);

    let gate_w_cpu = random_vec(&mut rng, k);
    let gate_w = upload(&mut gpu, &gate_w_cpu);
    let shared_cpu = read(&mut gpu, &glu_out);
    let routed_cpu = read(&mut gpu, &moe_out);
    let dot = SharedDotAdd::new(&gpu).unwrap();
    let out = floats(&gpu, m);
    gpu.run(|r| {
        dot.record(
            r,
            [m, k],
            SharedDotInputs {
                routed: (&moe_out).into(),
                shared: (&glu_out).into(),
                gate: (&gate_w).into(),
                activation: (&x).into(),
            },
            (&out).into(),
        )
    })
    .unwrap();
    let dot_ref = ops::matvec(
        QType::F32,
        bytemuck::cast_slice(&gate_w_cpu),
        k as usize,
        1,
        &x_cpu,
    )
    .unwrap()[0];
    let expected: Vec<_> = routed_cpu
        .iter()
        .zip(&shared_cpu)
        .map(|(&a, &b)| f64::from(a) + f64::from(b) * ops::sigmoid(dot_ref))
        .collect();
    assert_ref(
        "random shared gate dot multiply add",
        &read(&mut gpu, &out),
        &expected,
    );

    // Keep only three random experts resident, with a different pair of selected IDs at each token.
    let experts = 3;
    let slots = 2;
    let expert_m = 8;
    let gate_cpu = random_weights(
        &mut rng,
        QType::Iq4Xs,
        HIDDEN as usize,
        (expert_m * experts) as usize,
    );
    let up_cpu = random_weights(
        &mut rng,
        QType::Iq4Xs,
        HIDDEN as usize,
        (expert_m * experts) as usize,
    );
    let down_cpu = random_weights(&mut rng, QType::Q4K, FFN as usize, (expert_m * experts) as usize);
    let gate = upload(&mut gpu, &gate_cpu);
    let up = upload(&mut gpu, &up_cpu);
    let down = upload(&mut gpu, &down_cpu);
    let expert_size = |ty: GgmlType, k| {
        usize::try_from(ty.row_bytes(&[u64::from(k), u64::from(expert_m)]).unwrap()).unwrap()
    };
    let gate_size = expert_size(GgmlType::IQ4_XS, HIDDEN);
    let down_size = expert_size(q4_k(), FFN);

    for n in 1..=8 {
        let make_shape = |k, input_rows| ExpertShape {
            matrix: matrix(expert_m, k, n),
            experts,
            slots,
            input_rows,
            id_stride: slots,
        };
        let up_shape = make_shape(HIDDEN, 1);
        let down_shape = make_shape(FFN, slots);
        let indexed = Indexed::new(&gpu, up_shape, GgmlType::IQ4_XS).unwrap();
        let routed = RoutedGlu::new(&gpu, up_shape).unwrap();
        let down_op = Indexed::new(&gpu, down_shape, q4_k()).unwrap();
        let a = random_q8_input(&mut rng, HIDDEN * n);
        let activations = upload(&mut gpu, &a);
        let q = device(&gpu, q8_1_bytes(HIDDEN * n));
        let b = random_q8_input(&mut rng, FFN * slots * n);
        let down_acts = upload(&mut gpu, &b);
        let down_scratch = device(&gpu, q8_1_bytes(FFN * slots * n));
        let picked: Vec<i32> = (0..slots * n).map(|i| (i % experts) as i32).collect();
        let routing: Vec<f32> = (0..slots * n)
            .map(|i| if i % 2 == 0 { 0.125 } else { 0.875 })
            .collect();
        let expert_ids = upload(&mut gpu, &picked);
        let route = upload(&mut gpu, &routing);
        let indexed_out = floats(&gpu, expert_m * slots * n);
        let fused_out = floats(&gpu, expert_m * slots * n);
        let weighted = floats(&gpu, expert_m * slots * n);
        gpu.run(|r| {
            quant.record(r, (&activations).into(), (&q).into(), HIDDEN * n)?;
            let down_x = quantized_pass(
                r,
                &quant,
                down_op.activations(),
                &down_acts,
                &down_scratch,
                FFN * slots * n,
            )?;
            r.barrier();
            indexed.record(
                r,
                (&gate).into(),
                (&q).into(),
                ExpertRoutes {
                    ids: (&expert_ids).into(),
                    weights: None,
                },
                (&indexed_out).into(),
            )?;
            routed.record(
                r,
                (&gate).into(),
                (&up).into(),
                (&q).into(),
                (&expert_ids).into(),
                (&fused_out).into(),
            )?;
            down_op.record(
                r,
                (&down).into(),
                down_x.into(),
                ExpertRoutes {
                    ids: (&expert_ids).into(),
                    weights: Some((&route).into()),
                },
                (&weighted).into(),
            )
        })
        .unwrap();
        let (mut gate_ref, mut glu_ref, mut down_ref) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &id) in picked.iter().enumerate() {
            let id = id as usize;
            let col = i / slots as usize;
            let x = &a[col * HIDDEN as usize..(col + 1) * HIDDEN as usize];
            let idx = id * gate_size..(id + 1) * gate_size;
            let g = reference(
                QType::Iq4Xs,
                &gate_cpu[idx.clone()],
                HIDDEN as usize,
                expert_m as usize,
                x,
                Activations::Q8_1,
            );
            let u = reference(
                QType::Iq4Xs,
                &up_cpu[idx],
                HIDDEN as usize,
                expert_m as usize,
                x,
                Activations::Q8_1,
            );
            glu_ref.extend(g.iter().zip(u).map(|(&g, u)| ops::silu(g) * u));
            gate_ref.extend(g);
            let x = &b[i * FFN as usize..(i + 1) * FFN as usize];
            let d = reference(
                QType::Q4K,
                &down_cpu[id * down_size..(id + 1) * down_size],
                FFN as usize,
                expert_m as usize,
                x,
                down_op.activations(),
            );
            down_ref.extend(d.iter().map(|&v| v * f64::from(routing[i])));
        }
        assert_ref(
            &format!("random IQ4_XS indexed n={n}"),
            &read(&mut gpu, &indexed_out),
            &gate_ref,
        );
        assert_ref(
            &format!("random IQ4_XS GLU n={n}"),
            &read(&mut gpu, &fused_out),
            &glu_ref,
        );
        assert_ref(
            &format!("random Q4_K weighted n={n}"),
            &read(&mut gpu, &weighted),
            &down_ref,
        );
    }
    assert_no_validation_errors();
}

#[test]
#[ignore = "requires gfx1100, the model and short dump via cargo xtask test-gpu"]
fn matvec_moe_verify_oracle() {
    let dump = open_dump();
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let mut gpu = gpu();
    let quant = QuantizeQ8_1::new(&gpu).unwrap();

    for layer in [0, 3] {
        let w = FfnWeights::upload(&mut gpu, &model, layer);
        for (step, n) in [(9, 4), (10, 8)] {
            let node = |stem| layer_node(&dump, step, layer, stem);
            let gate_node = node("ffn_moe_gate");
            let down_node = node("ffn_moe_down");
            let input = dump.read_f32(source(&dump, &gate_node, 1)).unwrap();
            let ids = dump.read_i32(source(&dump, &gate_node, 2)).unwrap();
            let down_input = dump.read_f32(source(&dump, &down_node, 1)).unwrap();
            let norm = dump
                .read_f32(source(&dump, &node("ffn_moe_weighted"), 1))
                .unwrap();
            let x = upload(&mut gpu, &input);
            let id = upload(&mut gpu, &ids);
            let scale = upload(&mut gpu, &norm);
            let down_x = upload(&mut gpu, &down_input);
            let qx = device(&gpu, q8_1_bytes(HIDDEN * n));
            let qd = device(&gpu, q8_1_bytes(FFN * SLOTS * n));
            let gate_up =
                Indexed::new(&gpu, expert(matrix(FFN, HIDDEN, n), 1, SLOTS), GgmlType::IQ4_XS).unwrap();
            let down = Indexed::new(&gpu, expert(matrix(HIDDEN, FFN, n), SLOTS, SLOTS), q4_k()).unwrap();
            let glu = RoutedGlu::new(&gpu, expert(matrix(FFN, HIDDEN, n), 1, SLOTS)).unwrap();
            let g = floats(&gpu, FFN * SLOTS * n);
            let u = floats(&gpu, FFN * SLOTS * n);
            let f = floats(&gpu, FFN * SLOTS * n);
            let d = floats(&gpu, HIDDEN * SLOTS * n);
            let weighted = floats(&gpu, HIDDEN * SLOTS * n);
            gpu.run(|r| {
                quant.record(r, (&x).into(), (&qx).into(), HIDDEN * n)?;
                quant.record(r, (&down_x).into(), (&qd).into(), FFN * SLOTS * n)?;
                r.barrier();
                let routes = ExpertRoutes {
                    ids: (&id).into(),
                    weights: None,
                };
                gate_up.record(r, w.gate.all(), (&qx).into(), routes, (&g).into())?;
                gate_up.record(r, w.up.all(), (&qx).into(), routes, (&u).into())?;
                glu.record(
                    r,
                    w.gate.all(),
                    w.up.all(),
                    (&qx).into(),
                    (&id).into(),
                    (&f).into(),
                )?;
                down.record(r, w.down.all(), (&qd).into(), routes, (&d).into())?;
                down.record(
                    r,
                    w.down.all(),
                    (&qd).into(),
                    ExpertRoutes {
                        weights: Some((&scale).into()),
                        ..routes
                    },
                    (&weighted).into(),
                )
            })
            .unwrap();
            for (stem, actual) in [
                ("ffn_moe_gate", &g),
                ("ffn_moe_up", &u),
                ("ffn_moe_down", &d),
                ("ffn_moe_weighted", &weighted),
            ] {
                compare_dump(
                    &format!("{stem}-{layer} n={n}"),
                    &read(&mut gpu, actual),
                    &dump.read_f32(&node(stem)).unwrap(),
                );
            }
            compare_fused(
                &format!("layer {layer} optional routed GLU n={n}"),
                &read(&mut gpu, &f),
                &down_input,
            );
        }
    }
    assert_no_validation_errors();
}
