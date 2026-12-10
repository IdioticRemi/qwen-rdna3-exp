//! Qwen4 HC, GDN and Engram parity on the RX 7900 XTX.

use qx_gguf::MappedModel;
use qx_model::{ops::hc_gdn::*, weights::GpuTensor};
use qx_oracle::Dump;
use qx_ref::{gdn, hc, ops, ple};
use qx_vk::{BufRef, Buffer, Gpu, GpuOptions, MemoryKind, Recorder, Result};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::path::Path;

const WIDTH: u32 = 2048;
const WIDE: u32 = WIDTH * 4;
const QKV: u32 = 8192;
const KEY: u32 = 2048;
const VALUE: u32 = 4096;
const STATE: u32 = 128 * 128 * 32;
const EPS: f32 = 1e-6;

fn device() -> Gpu {
    Gpu::new(GpuOptions::default()).unwrap()
}

fn assert_no_validation_errors() {
    assert_eq!(qx_vk::validation_error_count(), 0);
}

fn input<T: bytemuck::Pod>(gpu: &mut Gpu, values: &[T]) -> Buffer {
    let mut buffer = Buffer::new(gpu, std::mem::size_of_val(values) as u64, MemoryKind::Device).unwrap();
    gpu.upload(&mut buffer, values).unwrap();
    buffer
}

fn dest(gpu: &Gpu, words: u32) -> Buffer {
    Buffer::new(gpu, u64::from(words) * 4, MemoryKind::Device).unwrap()
}

fn dense(buffer: &Buffer, shape: [u32; 4]) -> View<'_> {
    View::contiguous(buffer.into(), shape).unwrap()
}

fn vector(buffer: &Buffer, n: u32) -> View<'_> {
    dense(buffer, [n, 1, 1, 1])
}

fn sample(rng: &mut StdRng, n: u32) -> Vec<f32> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn error(got: &[f32], expected: impl IntoIterator<Item = f64>) -> (f64, f64) {
    let mut max_error = 0.0_f64;
    let mut max_ref = 0.0_f64;
    let mut expected = expected.into_iter();
    for x in got {
        let y = expected.next().unwrap();
        assert!(x.is_finite() && y.is_finite());
        max_error = max_error.max((f64::from(*x) - y).abs());
        max_ref = max_ref.max(y.abs());
    }
    assert!(expected.next().is_none());
    (max_error, max_ref)
}

fn close(gpu: &mut Gpu, buffer: &Buffer, label: &str, expected: &[f64], limit: f64) {
    let got = gpu.download::<f32>(buffer).unwrap();
    let (diff, magnitude) = error(&got, expected.iter().copied());
    let normalized = if magnitude == 0.0 { diff } else { diff / magnitude };
    println!("{label} qx-ref max normalized {normalized:.3e}");
    assert!(normalized <= limit, "{label}: {normalized:.3e} > {limit:.3e}");
}

fn oracle_check(got: &[f32], want: &[f32], label: &str, limit: f64) {
    assert_eq!(got.len(), want.len(), "{label}");
    let differing = got
        .iter()
        .zip(want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let (diff, magnitude) = error(got, want.iter().copied().map(f64::from));
    let normalized = if magnitude == 0.0 { diff } else { diff / magnitude };
    println!(
        "{label} oracle {differing}/{} differing bits, max normalized {normalized:.3e}",
        want.len()
    );
    assert!(
        normalized <= limit && (limit > 0.0 || differing == 0),
        "{label}: {differing} different values, max normalized {normalized:.3e}"
    );
    assert!(
        qx_oracle::metrics::cosine(got, want) >= 0.99999 || magnitude == 0.0,
        "{label}: layer cosine below 0.99999"
    );
}

fn op<'a>(f: impl Fn(&mut Recorder<'a>) -> Result<()>) -> impl Fn(&mut Recorder<'a>) -> Result<()> {
    f
}

fn timing<'a>(gpu: &mut Gpu, name: &str, fork: f64, op: impl Fn(&mut Recorder<'a>) -> Result<()>) {
    const SAMPLES: usize = 51;
    let samples = |gpu: &mut Gpu, include_barrier: bool| {
        let report = gpu
            .run(|rec| {
                for _ in 0..8 {
                    op(rec)?;
                    rec.barrier();
                }
                for i in 0..SAMPLES {
                    if !include_barrier {
                        rec.barrier();
                    }
                    rec.timestamp(format!("a{i}"))?;
                    if include_barrier {
                        rec.barrier();
                    }
                    op(rec)?;
                    rec.timestamp(format!("b{i}"))?;
                }
                Ok(())
            })
            .unwrap();
        let mut times: Vec<_> = (0..SAMPLES)
            .map(|i| report.span_ns(&format!("a{i}"), &format!("b{i}")).unwrap() / 1000.0)
            .collect();
        times.sort_by(f64::total_cmp);
        times
    };
    // The fork's adjacent operation timestamps include an intervening barrier.
    let times = samples(gpu, true);
    let dispatch_only = samples(gpu, false)[SAMPLES / 2];
    let median = times[SAMPLES / 2];
    let delta = 100.0 * (median / fork - 1.0);
    println!(
        "timing {name}: {median:.3} us vs {fork:.3} us ({delta:+.1}%), p10 to p90 {:.3} to {:.3} us, dispatch only {dispatch_only:.3} us",
        times[SAMPLES / 10],
        times[SAMPLES * 9 / 10]
    );
}

struct Short(Dump);

impl Short {
    fn open() -> (Self, MappedModel) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let dump = Dump::open(root.join("bench_results/engine/oracle/short")).unwrap();
        let model = MappedModel::open(root.join(&dump.manifest.model)).unwrap();
        (Self(dump), model)
    }

    fn f32(&self, step: u32, seq: u32) -> Vec<f32> {
        let record = self.0.tensors().iter().find(|t| t.key() == (step, seq)).unwrap();
        self.0.read_f32(record).unwrap()
    }

    fn upload(&self, gpu: &mut Gpu, step: u32, seq: u32) -> Buffer {
        input(gpu, &self.f32(step, seq))
    }

    fn check(&self, gpu: &mut Gpu, actual: &Buffer, step: u32, seq: u32, label: &str, limit: f64) {
        oracle_check(
            &gpu.download::<f32>(actual).unwrap(),
            &self.f32(step, seq),
            label,
            limit,
        );
    }
}

fn conv_current(buffer: &Buffer, channels: u32, stride: u32, n: u32) -> View<'_> {
    View {
        buffer: buffer.into(),
        shape: [n, channels, 1, 1],
        strides: [stride, 1, stride * n, stride * n],
        offset: 0,
    }
}

fn conv_tail(buffer: &Buffer, channels: u32, history: u32, n: u32) -> View<'_> {
    View {
        buffer: buffer.into(),
        shape: [history, channels, 1, 1],
        strides: [1, history + n, channels * (history + n), channels * (history + n)],
        offset: n,
    }
}

fn head_view(buffer: BufRef<'_>, heads: u32, stride: u32, n: u32) -> View<'_> {
    View {
        buffer,
        shape: [128, heads, n, 1],
        strides: [1, 128, stride, stride * n],
        offset: 0,
    }
}

#[test]
#[ignore = "RX 7900 XTX; run through cargo xtask test-gpu hc_gdn"]
fn hc_gdn_random_elements_and_cache() {
    let mut gpu = device();
    let mut rng = StdRng::seed_from_u64(431);
    let count = 2048;
    let values = sample(&mut rng, count);
    let rhs = sample(&mut rng, count);
    let x = input(&mut gpu, &values);
    let y = input(&mut gpu, &rhs);
    let out = dest(&gpu, count);
    let a = vector(&x, count);
    let b = vector(&y, count);
    let dst = vector(&out, count);
    for (mode, expected) in [
        (
            Unary::Sigmoid,
            values
                .iter()
                .map(|&x| ops::sigmoid(f64::from(x)))
                .collect::<Vec<_>>(),
        ),
        (
            Unary::Silu,
            values.iter().map(|&x| ops::silu(f64::from(x))).collect(),
        ),
        (
            Unary::Softplus,
            values.iter().map(|&x| ops::softplus(f64::from(x))).collect(),
        ),
        (
            Unary::Scale {
                multiplier: 0.25,
                bias: 0.0,
            },
            values.iter().map(|&x| f64::from(x) * 0.25).collect(),
        ),
        (
            Unary::Sign,
            values.iter().map(|&x| f64::from(x.signum())).collect(),
        ),
        (Unary::Abs, values.iter().map(|&x| f64::from(x.abs())).collect()),
        (
            Unary::Sqrt,
            rhs.iter().map(|&x| f64::from(x.abs().sqrt())).collect(),
        ),
        (
            Unary::Clamp { min: -0.5, max: 0.5 },
            values.iter().map(|&x| f64::from(x.clamp(-0.5, 0.5))).collect(),
        ),
        (Unary::CopyF32, values.iter().copied().map(f64::from).collect()),
    ] {
        let kernel = UnaryKernel::new(&gpu, mode, true).unwrap();
        let absolute;
        let src = if matches!(mode, Unary::Sqrt) {
            absolute = input(&mut gpu, &rhs.iter().map(|v| v.abs()).collect::<Vec<_>>());
            vector(&absolute, count)
        } else {
            a
        };
        gpu.run(|rec| kernel.record(rec, src, dst)).unwrap();
        let tolerance = match mode {
            Unary::Scale { .. } | Unary::CopyF32 | Unary::Abs | Unary::Sign | Unary::Clamp { .. } => 0.0,
            _ => 1e-5,
        };
        close(&mut gpu, &out, &format!("{mode:?}"), &expected, tolerance);
    }
    for (mode, expected) in [
        (
            Binary::Add,
            values
                .iter()
                .zip(&rhs)
                .map(|(&a, &b)| f64::from(a + b))
                .collect::<Vec<_>>(),
        ),
        (
            Binary::Mul,
            values.iter().zip(&rhs).map(|(&a, &b)| f64::from(a * b)).collect(),
        ),
    ] {
        let kernel = BinaryKernel::new(&gpu, mode, true).unwrap();
        gpu.run(|rec| kernel.record(rec, a, b, dst)).unwrap();
        close(&mut gpu, &out, &format!("{mode:?}"), &expected, 0.0);
    }
    let indices = input(&mut gpu, &[2u32, 0]);
    let cache = input(&mut gpu, &vec![0.0_f32; count as usize * 2]);
    let rows = SetRows::new(&gpu).unwrap();
    gpu.run(|rec| {
        rows.record(
            rec,
            dense(&x, [1024, 2, 1, 1]),
            (&indices).into(),
            dense(&cache, [1024, 4, 1, 1]),
        )
    })
    .unwrap();
    let got: Vec<f32> = gpu.download(&cache).unwrap();
    assert_eq!(&got[0..1024], &values[1024..]);
    assert_eq!(&got[2048..3072], &values[..1024]);
    assert!(got[1024..2048].iter().chain(&got[3072..]).all(|&x| x == 0.0));

    let h = sample(&mut rng, 3 * QKV);
    let cur = sample(&mut rng, QKV);
    let weights = sample(&mut rng, QKV * 4);
    let (padded_ref, tail_ref) = gdn::conv_window(&h, &cur);
    let h = input(&mut gpu, &h);
    let cur = input(&mut gpu, &cur);
    let weights_gpu = input(&mut gpu, &weights);
    let padded = dest(&gpu, 4 * QKV);
    let tail = dest(&gpu, 3 * QKV);
    let conv_out = dest(&gpu, QKV);
    let concat = Concat::new(&gpu).unwrap();
    let copy = UnaryKernel::new(&gpu, Unary::CopyF32, false).unwrap();
    let conv = SsmConv::new(&gpu, false).unwrap();
    let conv_silu = SsmConv::new(&gpu, true).unwrap();
    gpu.run(|rec| {
        concat.record(
            rec,
            dense(&h, [3, QKV, 1, 1]),
            conv_current(&cur, QKV, QKV, 1),
            dense(&padded, [4, QKV, 1, 1]),
        )?;
        rec.barrier();
        copy.record(rec, conv_tail(&padded, QKV, 3, 1), vector(&tail, 3 * QKV))?;
        conv.record(
            rec,
            (&padded).into(),
            (&weights_gpu).into(),
            (&conv_out).into(),
            1,
        )
    })
    .unwrap();
    oracle_check(
        &gpu.download::<f32>(&padded).unwrap(),
        &padded_ref,
        "random CONCAT",
        0.0,
    );
    oracle_check(&gpu.download::<f32>(&tail).unwrap(), &tail_ref, "random CPY", 0.0);
    let conv_ref = gdn::conv_raw(&padded_ref, &weights, 1);
    close(&mut gpu, &conv_out, "SSM_CONV", &conv_ref, 1e-5);
    gpu.run(|rec| {
        conv_silu.record(
            rec,
            (&padded).into(),
            (&weights_gpu).into(),
            (&conv_out).into(),
            1,
        )
    })
    .unwrap();
    close(
        &mut gpu,
        &conv_out,
        "SSM_CONV_SILU",
        &conv_ref.into_iter().map(ops::silu).collect::<Vec<_>>(),
        1e-5,
    );
    assert_no_validation_errors();
}

#[test]
#[ignore = "RX 7900 XTX, short oracle and model; run through cargo xtask test-gpu hc_gdn"]
fn hc_gdn_hc_layers() {
    let (dump, model) = Short::open();
    let mut gpu = device();
    let norm = RmsNorm::new(&gpu, WIDTH, RmsMode::Plain).unwrap();
    let norm_mul = RmsNorm::new(&gpu, WIDTH, RmsMode::Weighted).unwrap();
    let mul = BinaryKernel::new(&gpu, Binary::Mul, false).unwrap();
    let silu = UnaryKernel::new(&gpu, Unary::Silu, false).unwrap();
    let sigmoid = UnaryKernel::new(&gpu, Unary::Sigmoid, false).unwrap();
    let scale_down = UnaryKernel::new(
        &gpu,
        Unary::Scale {
            multiplier: 0.25,
            bias: 0.0,
        },
        false,
    )
    .unwrap();
    let scale_post = UnaryKernel::new(
        &gpu,
        Unary::Scale {
            multiplier: 2.0,
            bias: 0.0,
        },
        false,
    )
    .unwrap();
    let pre = HcPre::new(&gpu, true).unwrap();
    let post = HcPost::new(&gpu, false).unwrap();

    // Callback ordinals for the named HC nodes; use the dump's input links for all replay boundaries.
    for (step, n) in [(1, 1), (9, 4), (10, 8)] {
        let q6 = Q6HcPre::new(&gpu, n).unwrap();
        let post_norm = HcPostNorm::new(&gpu, n > 1).unwrap();
        for (layer, mixed_seq, post_seq, norm_seq, multiply_seq) in
            [(0, 31, 84, 85, 86), (3, 468, 550, 551, 552)]
        {
            let read = |step, seq| dump.0.entry(step, seq).unwrap();
            let source = |tensor, slot| dump.0.srcs(tensor).nth(slot).unwrap().1.unwrap();
            println!("HC layer {layer}, step {step}, n={n}");
            let mixed_entry = read(step, mixed_seq);
            let xn_entry = source(mixed_entry, 0);
            let gate_entry = source(mixed_entry, 1);
            let up_entry = dump.0.resolve(gate_entry.view_src.as_ref().unwrap()).unwrap();
            let silu_entry = source(up_entry, 1);
            let low_entry = source(silu_entry, 0);
            let scaled_entry = dump.0.resolve(low_entry.view_src.as_ref().unwrap()).unwrap();
            let down_entry = source(scaled_entry, 0);
            let gamma =
                GpuTensor::upload(&mut gpu, &model, &format!("blk.{layer}.hc_attn_norm.weight")).unwrap();
            let q6_w =
                GpuTensor::upload(&mut gpu, &model, &format!("blk.{layer}.hc_attn_up.weight")).unwrap();
            let ffn_gamma =
                GpuTensor::upload(&mut gpu, &model, &format!("blk.{layer}.hc_ffn_norm.weight")).unwrap();
            let end = read(step, post_seq);
            let residual = dump.upload(&mut gpu, step, source(end, 1).seq);
            let branch = dump.upload(&mut gpu, step, source(end, 0).seq);
            let down = dump.upload(&mut gpu, step, down_entry.seq);
            let gates = dump.upload(&mut gpu, step, gate_entry.seq);

            let rms = dest(&gpu, WIDE * n);
            let xn = dest(&gpu, WIDE * n);
            let scaled = dest(&gpu, 260 * n);
            let low = dest(&gpu, 256 * n);
            let mixed = dest(&gpu, WIDTH * n);
            let inject_sigmoid = dest(&gpu, 4 * n);
            let inject_scaled = dest(&gpu, 4 * n);
            let post_buffer = dest(&gpu, WIDE * n);
            let next_norm = dest(&gpu, WIDE * n);
            let shape = [WIDTH, 4, n, 1];
            let scaled_slice = |width, offset| View {
                offset,
                strides: [1, 260, 260 * n, 260 * n],
                ..dense(&scaled, [width, n, 1, 1])
            };
            let mut post_inputs = HcPostInputs {
                branch: (&branch).into(),
                residual: (&residual).into(),
                inject: (&inject_scaled).into(),
                inject_offset: 0,
                inject_stride: 4,
            };
            gpu.run(|rec| {
                norm.record(rec, dense(&residual, shape), None, None, dense(&rms, shape), EPS)?;
                rec.barrier();
                mul.record(
                    rec,
                    dense(&rms, shape),
                    View::contiguous(gamma.all(), [WIDTH, 4, 1, 1])?,
                    dense(&xn, shape),
                )?;
                scale_down.record(rec, vector(&down, 260 * n), vector(&scaled, 260 * n))?;
                rec.barrier();
                silu.record(rec, scaled_slice(256, 0), dense(&low, [256, n, 1, 1]))?;
                sigmoid.record(rec, scaled_slice(4, 256), dense(&inject_sigmoid, [4, n, 1, 1]))?;
                pre.record(rec, (&xn).into(), (&gates).into(), (&mixed).into(), n, 0.25)?;
                rec.barrier();
                scale_post.record(rec, vector(&inject_sigmoid, 4 * n), vector(&inject_scaled, 4 * n))?;
                rec.barrier();
                post.record(
                    rec,
                    post_inputs,
                    HcPostGate::Weights(None),
                    (&post_buffer).into(),
                    n,
                )
            })
            .unwrap();
            dump.check(&mut gpu, &xn, step, xn_entry.seq, "HC RMS_NORM and MUL", 0.0);
            dump.check(&mut gpu, &scaled, step, scaled_entry.seq, "HC SCALE", 0.0);
            dump.check(&mut gpu, &low, step, silu_entry.seq, "HC SILU", 0.0);
            dump.check(&mut gpu, &mixed, step, mixed_seq, "unfused DSV4_HC_PRE", 0.0);
            dump.check(
                &mut gpu,
                &post_buffer,
                step,
                post_seq,
                "unfused DSV4_HC_POST",
                0.0,
            );
            if n == 1 {
                timing(&mut gpu, "DSV4_HC_PRE", 2.06, |rec| {
                    pre.record(rec, (&xn).into(), (&gates).into(), (&mixed).into(), n, 0.25)
                });
            }
            let norm_gamma = View::contiguous(gamma.all(), [WIDTH, 4, 1, 1]).unwrap();
            let fused_norm = op(|rec| {
                norm_mul.record(
                    rec,
                    dense(&residual, shape),
                    Some(norm_gamma),
                    None,
                    dense(&xn, shape),
                    EPS,
                )
            });
            gpu.run(&fused_norm).unwrap();
            if n == 1 {
                timing(&mut gpu, "RMS_NORM_MUL (2048x4)", 5.84, fused_norm);
            }
            dump.check(&mut gpu, &xn, step, xn_entry.seq, "RMS_NORM_MUL", 1e-5);
            let fused_pre = op(|rec| {
                q6.record(
                    rec,
                    q6_w.all(),
                    if n == 1 { (&scaled).into() } else { (&low).into() },
                    (&xn).into(),
                    (&mixed).into(),
                    0.25,
                )
            });
            gpu.run(&fused_pre).unwrap();
            if n == 1 {
                timing(&mut gpu, "Q6_K_HC_PRE", 4.73, fused_pre);
            }
            dump.check(&mut gpu, &mixed, step, mixed_seq, "Q6_K_HC_PRE", 1e-5);
            post_inputs.inject = (&scaled).into();
            post_inputs.inject_offset = 256;
            post_inputs.inject_stride = 260;
            let post_sigmoid = op(|rec| {
                post.record(
                    rec,
                    post_inputs,
                    HcPostGate::Sigmoid {
                        combine: None,
                        scale: [1.0, 2.0],
                    },
                    (&post_buffer).into(),
                    n,
                )
            });
            gpu.run(&post_sigmoid).unwrap();
            if n == 1 {
                timing(&mut gpu, "HC_POST_SIGMOID", 2.55, post_sigmoid);
            }
            dump.check(&mut gpu, &post_buffer, step, post_seq, "HC_POST_SIGMOID", 0.0);
            let fused_post = op(|rec| {
                post_norm.record(
                    rec,
                    post_inputs,
                    ffn_gamma.all(),
                    HcPostNormOutputs {
                        post: (&post_buffer).into(),
                        norm: (&next_norm).into(),
                    },
                    n,
                    [1.0, 2.0],
                )
            });
            gpu.run(&fused_post).unwrap();
            if n == 1 {
                timing(&mut gpu, "HC_POST_SIGMOID_RMS_NORM", 3.86, fused_post);
            }
            dump.check(&mut gpu, &post_buffer, step, post_seq, "fused HC_POST", 1e-5);
            dump.check(
                &mut gpu,
                &next_norm,
                step,
                multiply_seq,
                "fused HC_POST next norm",
                1e-5,
            );
            let norm_expected = dump.f32(step, norm_seq);
            let gamma_expected = model.require(&format!("blk.{layer}.hc_ffn_norm.weight")).unwrap();
            let gamma_expected: Vec<_> = gamma_expected
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            close(
                &mut gpu,
                &next_norm,
                "HC_POST next norm",
                &norm_expected
                    .as_chunks::<{ WIDE as usize }>()
                    .0
                    .iter()
                    .flat_map(|column| hc::multiply(column, &gamma_expected))
                    .collect::<Vec<_>>(),
                1e-5,
            );
        }
    }
    assert_no_validation_errors();
}

#[test]
#[ignore = "RX 7900 XTX, short oracle and model; run through cargo xtask test-gpu hc_gdn"]
fn hc_gdn_recurrent_decode_steps() {
    let (dump, model) = Short::open();
    let mut gpu = device();
    let initial_history = dump.f32(1, 30);
    let initial_state = dump.f32(1, 66);
    let history = input(&mut gpu, &initial_history);
    let state = input(&mut gpu, &initial_state);
    let state_bench = input(&mut gpu, &initial_state);
    let padded_copy = dest(&gpu, 3 * QKV);
    let state_unfused = input(&mut gpu, &initial_state);
    let history_unfused = input(&mut gpu, &initial_history);
    let conv_w = GpuTensor::upload(&mut gpu, &model, "blk.0.ssm_conv1d.weight").unwrap();
    let dt = GpuTensor::upload(&mut gpu, &model, "blk.0.ssm_dt.bias").unwrap();
    let a = GpuTensor::upload(&mut gpu, &model, "blk.0.ssm_a").unwrap();
    let gamma = GpuTensor::upload(&mut gpu, &model, "blk.0.ssm_norm.weight").unwrap();
    let concat = Concat::new(&gpu).unwrap();
    let copy = UnaryKernel::new(&gpu, Unary::CopyF32, false).unwrap();
    let conv = SsmConv::new(&gpu, false).unwrap();
    let conv_silu = SsmConv::new(&gpu, true).unwrap();
    let scan = Gdn::new(&gpu, false).unwrap();
    let scan_pre = Gdn::new(&gpu, true).unwrap();
    let norm = RmsNorm::new(&gpu, 128, RmsMode::Plain).unwrap();
    let norm_gate = RmsNorm::new(&gpu, 128, RmsMode::SigmoidGate).unwrap();
    let silu = UnaryKernel::new(&gpu, Unary::Silu, false).unwrap();
    let sigmoid = UnaryKernel::new(&gpu, Unary::Sigmoid, false).unwrap();
    let softplus = UnaryKernel::new(&gpu, Unary::Softplus, false).unwrap();
    let scale = UnaryKernel::new(
        &gpu,
        Unary::Scale {
            multiplier: 1.0 / 128.0_f32.sqrt(),
            bias: 0.0,
        },
        false,
    )
    .unwrap();
    let add = BinaryKernel::new(&gpu, Binary::Add, false).unwrap();
    let mul = BinaryKernel::new(&gpu, Binary::Mul, true).unwrap();
    let mul_gain = BinaryKernel::new(&gpu, Binary::Mul, false).unwrap();

    let gain = View::contiguous(gamma.all(), [128, 1, 1, 1]).unwrap();
    let scan_weights = GdnPreWeights {
        dt: dt.all(),
        a: a.all(),
    };
    for step in 1..=10 {
        let n = dump.0.entry(step, 75).unwrap().ne[2].try_into().unwrap();
        println!("GDN step {step}, n={n}");
        let shape = [128, 32, n, 1];
        let padded = dest(&gpu, (n + 3) * QKV);
        let convolved = dest(&gpu, QKV * n);
        let raw = dest(&gpu, QKV * n);
        let recurrent = dest(&gpu, VALUE * n);
        let gated_output = dest(&gpu, VALUE * n);
        let scratch_q = dest(&gpu, KEY * n);
        let scratch_k = dest(&gpu, KEY * n);
        let q_normal = dest(&gpu, KEY * n);
        let k_normal = dest(&gpu, KEY * n);
        let beta_sigmoid = dest(&gpu, 32 * n);
        let alpha_biased = dest(&gpu, 32 * n);
        let alpha_softplus = dest(&gpu, 32 * n);
        let decay_buf = dest(&gpu, 32 * n);
        let norm_unfused = dest(&gpu, VALUE * n);
        let norm_weighted = dest(&gpu, VALUE * n);
        let z_sigmoid = dest(&gpu, VALUE * n);
        let channels = |offset, count| {
            convolved
                .slice(u64::from(offset) * 4, u64::from(QKV * (n - 1) + count) * 4)
                .unwrap()
        };
        let raw_q = head_view(channels(0u32, KEY), 16, QKV, n);
        let raw_k = head_view(channels(KEY, KEY), 16, QKV, n);
        let value = head_view(channels(2 * KEY, VALUE), 32, QKV, n);

        let scan_node = dump.0.entry(step, 73).unwrap();
        assert_eq!(scan_node.op, "GATED_DELTA_NET");
        assert_eq!(
            dump.0.srcs(scan_node).nth(5).unwrap().1.unwrap().name,
            "state_predelta-0"
        );
        let qkvz = dump.upload(&mut gpu, step, 33);
        let beta_alpha = dump.upload(&mut gpu, step, 53);
        let z_buffer = dump.upload(&mut gpu, step, 69);
        let z = dense(&z_buffer, shape);
        let beta = beta_alpha.slice(0, u64::from(64 * n - 32) * 4).unwrap();
        let alpha = beta_alpha.slice(32 * 4, u64::from(64 * n - 32) * 4).unwrap();
        let projection_vector = |buffer| View {
            buffer,
            shape: [32, n, 1, 1],
            strides: [1, 64, 64 * n, 64 * n],
            offset: 0,
        };
        let projection_head = |buffer| View {
            buffer,
            shape: [1, 32, n, 1],
            strides: [1, 1, 64, 64 * n],
            offset: 0,
        };
        let head_scalar = |buf| View::contiguous(buf, [1, 32, n, 1]).unwrap();
        let scalar_rows = |buf| dense(buf, [32, n, 1, 1]);
        let j = dense(&padded, [n + 3, QKV, 1, 1]);
        let current = conv_current(&qkvz, QKV, QKV + VALUE, n);
        let raw_scan = GdnInputs {
            q: raw_q,
            k: raw_k,
            v: value,
            beta: projection_head(beta),
            decay: projection_head(alpha),
            state: (&state).into(),
        };
        let exact_scan = GdnInputs {
            q: dense(&q_normal, [128, 16, n, 1]),
            k: dense(&k_normal, [128, 16, n, 1]),
            beta: head_scalar((&beta_sigmoid).into()),
            decay: head_scalar((&decay_buf).into()),
            state: (&state_unfused).into(),
            ..raw_scan
        };
        macro_rules! conv_steps {
            ($rec:expr, $cache:expr) => {{
                concat.record($rec, dense($cache, [3, QKV, 1, 1]), current, j)?;
                $rec.barrier();
                copy.record($rec, conv_tail(&padded, QKV, 3, n), vector($cache, 3 * QKV))?;
            }};
        }
        // Full unfused replay, keeping the prior step's actual GPU state resident.
        gpu.run(|rec| {
            conv_steps!(rec, &history_unfused);
            conv.record(rec, (&padded).into(), conv_w.all(), (&raw).into(), n)?;
            rec.barrier();
            silu.record(rec, vector(&raw, QKV * n), vector(&convolved, QKV * n))?;
            rec.barrier();
            norm.record(
                rec,
                raw_q,
                None,
                None,
                dense(&scratch_q, [128, 16, n, 1]),
                EPS / 128.0,
            )?;
            norm.record(
                rec,
                raw_k,
                None,
                None,
                dense(&scratch_k, [128, 16, n, 1]),
                EPS / 128.0,
            )?;
            add.record(
                rec,
                projection_vector(alpha),
                View::contiguous(dt.all(), [32, 1, 1, 1])?,
                scalar_rows(&alpha_biased),
            )?;
            sigmoid.record(rec, projection_vector(beta), scalar_rows(&beta_sigmoid))?;
            sigmoid.record(rec, z, dense(&z_sigmoid, shape))?;
            rec.barrier();
            scale.record(rec, vector(&scratch_q, KEY * n), vector(&q_normal, KEY * n))?;
            scale.record(rec, vector(&scratch_k, KEY * n), vector(&k_normal, KEY * n))?;
            softplus.record(rec, scalar_rows(&alpha_biased), scalar_rows(&alpha_softplus))?;
            rec.barrier();
            mul_gain.record(
                rec,
                scalar_rows(&alpha_softplus),
                View::contiguous(a.all(), [32, 1, 1, 1])?,
                scalar_rows(&decay_buf),
            )?;
            rec.barrier();
            scan.record(
                rec,
                exact_scan,
                None,
                (&recurrent).into(),
                StateOutput::Cache((&state_unfused).into()),
                n,
            )?;
            rec.barrier();
            norm.record(
                rec,
                dense(&recurrent, shape),
                None,
                None,
                dense(&norm_unfused, shape),
                EPS,
            )?;
            rec.barrier();
            mul_gain.record(
                rec,
                dense(&norm_unfused, shape),
                gain,
                dense(&norm_weighted, shape),
            )?;
            rec.barrier();
            mul.record(
                rec,
                dense(&norm_weighted, shape),
                dense(&z_sigmoid, shape),
                dense(&gated_output, shape),
            )
        })
        .unwrap();
        {
            for (buf, seq, label) in [
                (&padded, 38, "GDN CONCAT"),
                (&raw, 44, "GDN SSM_CONV"),
                (&convolved, 45, "GDN SILU"),
                (&q_normal, 59, "GDN Q norm/scale"),
                (&k_normal, 60, "GDN K norm/scale"),
                (&alpha_biased, 61, "GDN alpha ADD"),
                (&alpha_softplus, 62, "GDN SOFTPLUS"),
                (&decay_buf, 63, "GDN decay MUL"),
                (&beta_sigmoid, 71, "GDN beta SIGMOID"),
                (&recurrent, 75, "unfused GATED_DELTA_NET readout"),
            ] {
                dump.check(&mut gpu, buf, step, seq, label, 0.0);
            }
        }
        dump.check(
            &mut gpu,
            &history_unfused,
            step,
            42,
            "unfused GDN conv history",
            0.0,
        );
        dump.check(
            &mut gpu,
            &state_unfused,
            step,
            74,
            "unfused GDN recurrent state",
            0.0,
        );
        dump.check(&mut gpu, &gated_output, step, 80, "unfused GDN final_output", 0.0);

        gpu.run(|rec| {
            conv_steps!(rec, &history);
            conv_silu.record(rec, (&padded).into(), conv_w.all(), (&convolved).into(), n)?;
            rec.barrier();
            scan_pre.record(
                rec,
                raw_scan,
                Some(scan_weights),
                (&recurrent).into(),
                StateOutput::Cache((&state).into()),
                n,
            )?;
            rec.barrier();
            norm_gate.record(
                rec,
                dense(&recurrent, shape),
                Some(gain),
                Some(z),
                dense(&gated_output, shape),
                EPS,
            )
        })
        .unwrap();
        dump.check(&mut gpu, &history, step, 42, "fused GDN conv history", 0.0);
        dump.check(&mut gpu, &convolved, step, 45, "fused SSM_CONV_SILU", 1e-5);
        dump.check(&mut gpu, &state, step, 74, "GDN_PRE recurrent state", 1e-5);
        dump.check(&mut gpu, &gated_output, step, 80, "fused GDN final_output", 1e-5);
        if step == 1 {
            timing(&mut gpu, "GDN_PRE GATED_DELTA_NET", 8.02, |rec| {
                scan_pre.record(
                    rec,
                    GdnInputs {
                        state: (&state_bench).into(),
                        ..raw_scan
                    },
                    Some(scan_weights),
                    (&recurrent).into(),
                    StateOutput::Cache((&state_bench).into()),
                    1,
                )
            });
            timing(&mut gpu, "RMS_NORM_MUL_SIGMOID_MUL", 4.67, |rec| {
                norm_gate.record(
                    rec,
                    dense(&recurrent, shape),
                    Some(gain),
                    Some(z),
                    dense(&gated_output, shape),
                    EPS,
                )
            });
            timing(&mut gpu, "SSM_CONV_SILU", 1.65, |rec| {
                conv_silu.record(rec, (&padded).into(), conv_w.all(), (&convolved).into(), n)
            });
            timing(&mut gpu, "CONCAT", 3.10, |rec| {
                concat.record(rec, dense(&history, [3, QKV, 1, 1]), current, j)
            });
            timing(&mut gpu, "CPY", 2.36, |rec| {
                copy.record(rec, conv_tail(&padded, QKV, 3, n), vector(&padded_copy, 3 * QKV))
            });
        }
    }
    assert_no_validation_errors();
}

#[test]
#[ignore = "RX 7900 XTX, short oracle and model; run through cargo xtask test-gpu hc_gdn"]
fn hc_gdn_ple_layer() {
    let (dump, model) = Short::open();
    let mut gpu = device();
    let key_gain = GpuTensor::upload(&mut gpu, &model, "blk.1.ple_norm_key.weight").unwrap();
    let query_gain = GpuTensor::upload(&mut gpu, &model, "blk.1.ple_norm_query.weight").unwrap();
    let conv_gain = GpuTensor::upload(&mut gpu, &model, "blk.1.ple_norm_conv.weight").unwrap();
    let filter = GpuTensor::upload(&mut gpu, &model, "blk.1.ple_conv1d.weight").unwrap();
    let repeat = UnaryKernel::new(&gpu, Unary::Repeat, false).unwrap();
    let residual = PleResidual::new(&gpu).unwrap();
    let weighted = RmsNorm::new(&gpu, WIDTH, RmsMode::Weighted).unwrap();
    let prod = BinaryKernel::new(&gpu, Binary::Mul, true).unwrap();
    let broadcast = BinaryKernel::new(&gpu, Binary::Mul, false).unwrap();
    let sigmoid_mul = BinaryKernel::new(&gpu, Binary::SigmoidMul, false).unwrap();
    let add = BinaryKernel::new(&gpu, Binary::Add, true).unwrap();
    let sum = SumRows::new(&gpu).unwrap();
    let scale = UnaryKernel::new(
        &gpu,
        Unary::Scale {
            multiplier: 1.0 / 2048.0_f32.sqrt(),
            bias: 0.0,
        },
        false,
    )
    .unwrap();
    let sign = UnaryKernel::new(&gpu, Unary::Sign, false).unwrap();
    let abs = UnaryKernel::new(&gpu, Unary::Abs, false).unwrap();
    let clamp = UnaryKernel::new(
        &gpu,
        Unary::Clamp {
            min: 1e-6,
            max: f32::INFINITY,
        },
        false,
    )
    .unwrap();
    let sqrt = UnaryKernel::new(&gpu, Unary::Sqrt, false).unwrap();
    let sigmoid = UnaryKernel::new(&gpu, Unary::Sigmoid, false).unwrap();
    let silu = UnaryKernel::new(&gpu, Unary::Silu, false).unwrap();
    let copy = UnaryKernel::new(&gpu, Unary::CopyF32, false).unwrap();
    let concat = Concat::new(&gpu).unwrap();
    let gather_taps = PleIm2Col::new(&gpu).unwrap();
    let decode_dot = PleDecodeDot::new(&gpu).unwrap();
    let batch_dot = PleBatchDot::new(&gpu).unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let table_path = dump
        .0
        .manifest
        .args
        .windows(2)
        .find(|arg| arg[0] == "--ple")
        .unwrap();
    let table_model = MappedModel::open(root.join(&table_path[1])).unwrap();
    let table = table_model.require("per_layer_token_embd.weight").unwrap();
    let meta = model.model();
    let number = |name| meta.arch_u64(&format!("ple.{name}")).unwrap();
    let array = |name| {
        let key = format!("{}.ple.{name}", meta.architecture().unwrap());
        meta.get(&key)
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect::<Vec<_>>()
    };
    let hash = ple::HashConfig {
        multipliers: &array("layer_multipliers"),
        head_offsets: &array("head_offsets"),
        head_vocab_sizes: &array("head_vocab_sizes"),
        heads_per_ngram: usize::try_from(number("heads_per_ngram")).unwrap(),
        eos: u32::try_from(number("eos_token_id")).unwrap(),
        image: meta
            .arch_u64("ple.image_token_id")
            .map(|id| u32::try_from(id).unwrap()),
    };
    for (step, n) in [(1, 1), (9, 4), (10, 8)] {
        let [start, end] = dump.0.manifest.steps[step as usize]
            .token_range
            .map(|n| usize::try_from(n).unwrap());
        let tokens = &dump.0.manifest.tokens;
        let token = |i| u32::try_from(tokens[i]).unwrap();
        let indices: Vec<_> = (start..end)
            .flat_map(|i| {
                let prev: Vec<_> = (1..hash.multipliers.len())
                    .map(|d| i.checked_sub(d).map(token))
                    .collect();
                hash.rows(Some(token(i)), &prev)
            })
            .collect();
        let ty = qx_ref::dequant::QType::from_ggml_id(table.info.ty.id()).unwrap();
        let gathered = ple::gather(ty, table.bytes, 128, &indices).unwrap();
        let uploaded = input(&mut gpu, &gathered);
        dump.check(
            &mut gpu,
            &uploaded,
            step,
            0,
            "PLE Q8_0 CPU gather and GPU upload",
            0.0,
        );

        let key = dump.upload(&mut gpu, step, 137);
        let gate_mul = dump.0.entry(step, 172).unwrap();
        let value_src = dump.0.srcs(gate_mul).next().unwrap().1.unwrap();
        let projected = dump.0.srcs(value_src).next().unwrap().1.unwrap();
        let projection = dump.upload(&mut gpu, step, projected.seq);
        let value = dest(&gpu, WIDE * n);
        let hidden = dump.upload(&mut gpu, step, 159);
        let history = dump.upload(&mut gpu, step, 151);
        let k = dest(&gpu, WIDE * n);
        let q = dest(&gpu, WIDE * n);
        let product = dest(&gpu, WIDE * n);
        let row_sums = dest(&gpu, 4 * n);
        let score = dest(&gpu, 4 * n);
        let signs = dest(&gpu, 4 * n);
        let magnitude = dest(&gpu, 4 * n);
        let clamped = dest(&gpu, 4 * n);
        let root = dest(&gpu, 4 * n);
        let signed = dest(&gpu, 4 * n);
        let gate = dest(&gpu, 4 * n);
        let gated = dest(&gpu, WIDE * n);
        let conv_norm = dest(&gpu, WIDE * n);
        let padded = dest(&gpu, (n + 9) * WIDE);
        let tail = dest(&gpu, 9 * WIDE);
        let taps = dest(&gpu, 4 * n * WIDE);
        let dot = dest(&gpu, n * WIDE);
        let conv_in = dest(&gpu, n * WIDE);
        let conv = dest(&gpu, n * WIDE);
        let update = dest(&gpu, n * WIDE);
        let output = dest(&gpu, n * WIDE);
        let shape = [WIDTH, 4, n, 1];
        let s = |buf| dense(buf, shape);
        let sc = |buf| dense(buf, [1, 4, n, 1]);
        fn gain(weights: &GpuTensor) -> Result<View<'_>> {
            View::contiguous(weights.all(), [WIDTH, 4, 1, 1])
        }
        gpu.run(|rec| {
            repeat.record(rec, dense(&projection, [WIDTH, 1, n, 1]), s(&value))?;
            weighted.record(rec, s(&key), Some(gain(&key_gain)?), None, s(&k), EPS)?;
            weighted.record(rec, s(&hidden), Some(gain(&query_gain)?), None, s(&q), EPS)?;
            rec.barrier();
            prod.record(rec, s(&k), s(&q), s(&product))?;
            rec.barrier();
            sum.record(rec, (&product).into(), (&row_sums).into(), n)?;
            rec.barrier();
            scale.record(rec, sc(&row_sums), sc(&score))?;
            rec.barrier();
            sign.record(rec, sc(&score), sc(&signs))?;
            abs.record(rec, sc(&score), sc(&magnitude))?;
            rec.barrier();
            clamp.record(rec, sc(&magnitude), sc(&clamped))?;
            rec.barrier();
            sqrt.record(rec, sc(&clamped), sc(&root))?;
            rec.barrier();
            prod.record(rec, sc(&signs), sc(&root), sc(&signed))?;
            rec.barrier();
            sigmoid.record(rec, sc(&signed), sc(&gate))?;
            rec.barrier();
            broadcast.record(rec, s(&value), sc(&gate), s(&gated))?;
            rec.barrier();
            weighted.record(rec, s(&gated), Some(gain(&conv_gain)?), None, s(&conv_norm), EPS)?;
            rec.barrier();
            concat.record(
                rec,
                dense(&history, [9, WIDE, 1, 1]),
                conv_current(&conv_norm, WIDE, WIDE, n),
                dense(&padded, [n + 9, WIDE, 1, 1]),
            )?;
            rec.barrier();
            copy.record(rec, conv_tail(&padded, WIDE, 9, n), vector(&tail, 9 * WIDE))?;
            gather_taps.record(rec, (&padded).into(), (&taps).into(), n)?;
            rec.barrier();
            if n == 1 {
                decode_dot.record(rec, filter.all(), (&taps).into(), (&dot).into())?;
            } else {
                batch_dot.record(rec, filter.all(), (&taps).into(), (&dot).into(), n)?;
                rec.barrier();
                batch_dot.record_contiguous(rec, (&dot).into(), (&conv_in).into(), n)?;
            }
            rec.barrier();
            silu.record(rec, s(if n == 1 { &dot } else { &conv_in }), s(&conv))?;
            rec.barrier();
            add.record(rec, s(&gated), s(&conv), s(&update))?;
            rec.barrier();
            add.record(rec, s(&hidden), s(&update), s(&output))
        })
        .unwrap();
        println!("PLE step {step}, n={n}");
        for (buf, seq, name) in [
            (&value, value_src.seq, "PLE REPEAT"),
            (&k, 148, "PLE key normalisation"),
            (&q, 161, "PLE query normalisation"),
            (&product, 162, "PLE dot element products"),
            (&row_sums, 164, "PLE SUM_ROWS"),
            (&score, 165, "PLE SCALE"),
            (&signs, 166, "PLE SGN"),
            (&magnitude, 167, "PLE ABS"),
            (&clamped, 168, "PLE CLAMP"),
            (&root, 169, "PLE SQRT"),
            (&signed, 170, "PLE signed root"),
            (&gate, 171, "PLE gate"),
            (&gated, 172, "PLE gate multiply"),
            (&conv_norm, 176, "PLE conv normalisation"),
            (&padded, 180, "PLE CONCAT"),
            (&tail, 183, "PLE CPY"),
            (&taps, 184, "PLE IM2COL"),
            (&dot, 186, "PLE f16 convolution dot"),
            (&conv, 194, "PLE conv SiLU"),
            (&output, 196, "PLE residual output"),
        ] {
            dump.check(&mut gpu, buf, step, seq, name, 0.0);
        }
        let padded_ref = dump.f32(step, 180);
        let taps_ref = ple::conv_taps(&padded_ref, n as usize);
        oracle_check(
            &gpu.download::<f32>(&taps).unwrap(),
            &taps_ref,
            "qx-ref PLE IM2COL",
            0.0,
        );
        let weights = model.require("blk.1.ple_conv1d.weight").unwrap();
        let f32: Vec<_> = weights
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| qx_ref::f16::from_le_bytes(*bytes).to_f32())
            .collect();
        close(
            &mut gpu,
            &dot,
            "PLE dot",
            &ple::conv_dot(&taps_ref, &f32, n as usize),
            1e-3,
        );
        let fused = op(|rec| sigmoid_mul.record(rec, s(&value), sc(&signed), s(&gated)));
        gpu.run(&fused).unwrap();
        dump.check(&mut gpu, &gated, step, 172, "PLE fused SIGMOID_MUL", 0.0);
        let fused_residual = op(|rec| residual.record(rec, s(&gated), s(&conv), s(&hidden), s(&output)));
        gpu.run(&fused_residual).unwrap();
        if n == 1 {
            for (name, fork, kernel, src, dst) in [
                ("PLE SCALE", 3.21, &scale, sc(&row_sums), sc(&score)),
                ("PLE SGN", 2.21, &sign, sc(&score), sc(&signs)),
                ("PLE ABS", 13.76, &abs, sc(&score), sc(&magnitude)),
                ("PLE CLAMP", 3.27, &clamp, sc(&magnitude), sc(&clamped)),
                ("PLE SQRT", 2.39, &sqrt, sc(&clamped), sc(&root)),
                ("PLE SILU", 2.26, &silu, s(&dot), s(&conv)),
            ] {
                timing(&mut gpu, name, fork, |rec| kernel.record(rec, src, dst));
            }
            timing(&mut gpu, "PLE elementwise MUL", 3.05, |rec| {
                prod.record(rec, s(&k), s(&q), s(&product))
            });
            timing(&mut gpu, "PLE REPEAT", 3.98, |rec| {
                repeat.record(rec, dense(&projection, [WIDTH, 1, n, 1]), s(&value))
            });
            timing(&mut gpu, "PLE MULTI_ADD", 2.18, fused_residual);
            timing(&mut gpu, "PLE CONCAT", 3.10, |rec| {
                concat.record(
                    rec,
                    dense(&history, [9, WIDE, 1, 1]),
                    conv_current(&conv_norm, WIDE, WIDE, n),
                    dense(&padded, [n + 9, WIDE, 1, 1]),
                )
            });
            timing(&mut gpu, "PLE CPY", 2.36, |rec| {
                copy.record(rec, conv_tail(&padded, WIDE, 9, n), vector(&tail, 9 * WIDE))
            });
            timing(&mut gpu, "SIGMOID_MUL", 4.24, fused);
            timing(&mut gpu, "PLE SUM_ROWS", 7.44, |rec| {
                sum.record(rec, (&product).into(), (&row_sums).into(), 1)
            });
            timing(&mut gpu, "PLE RMS_NORM_MUL (2048x4)", 5.84, |rec| {
                weighted.record(rec, s(&key), Some(gain(&key_gain)?), None, s(&k), EPS)
            });
            timing(&mut gpu, "IM2COL (no BDA)", 5.24, |rec| {
                gather_taps.record(rec, (&padded).into(), (&taps).into(), 1)
            });
            timing(&mut gpu, "PLE f16 dot", 9.25, |rec| {
                decode_dot.record(rec, filter.all(), (&taps).into(), (&dot).into())
            });
        }
        dump.check(&mut gpu, &output, step, 196, "PLE fused MULTI_ADD", 0.0);
    }
    assert_no_validation_errors();
}

#[allow(clippy::cast_possible_truncation)]
fn rounded(values: impl IntoIterator<Item = f64>) -> Vec<f32> {
    values.into_iter().map(|x| x as f32).collect()
}

#[test]
#[ignore = "RX 7900 XTX; run through cargo xtask test-gpu hc_gdn"]
fn hc_gdn_random_hc() {
    let mut gpu = device();
    let mut rng = StdRng::seed_from_u64(101);
    let mut quant = vec![0u8; 210 * WIDE as usize];
    for block in quant.as_chunks_mut::<210>().0 {
        for byte in &mut block[..192] {
            *byte = rng.random();
        }
        for scale in &mut block[192..208] {
            *scale = rng.random_range(1..=4);
        }
        block[208..].copy_from_slice(&qx_ref::f16::from_f32(0.002).to_le_bytes());
    }
    let weights = input(&mut gpu, &quant);
    let gamma = sample(&mut rng, WIDE);
    let gain = input(&mut gpu, &gamma);
    let pre = HcPre::new(&gpu, true).unwrap();
    let post = HcPost::new(&gpu, false).unwrap();
    let weighted = RmsNorm::new(&gpu, WIDTH, RmsMode::Weighted).unwrap();
    for n in 1..=8 {
        let rank = sample(&mut rng, 256 * n);
        let activated = rounded(rank.iter().map(|&x| ops::silu(f64::from(x))));
        let xn = sample(&mut rng, WIDE * n);
        let injection = sample(&mut rng, 4 * n);
        let branch = sample(&mut rng, WIDTH * n);
        let mut gates = Vec::new();
        let mut mixed_ref = Vec::new();
        for (low, x) in activated
            .as_chunks::<256>()
            .0
            .iter()
            .zip(xn.as_chunks::<{ WIDE as usize }>().0)
        {
            let up =
                rounded(ops::matvec(qx_ref::dequant::QType::Q6K, &quant, 256, WIDE as usize, low).unwrap());
            mixed_ref.extend(hc::gated_mix(x, &up));
            gates.extend(up);
        }
        let residual_ref: Vec<_> = xn
            .as_chunks::<{ WIDE as usize }>()
            .0
            .iter()
            .zip(branch.as_chunks::<{ WIDTH as usize }>().0)
            .zip(injection.as_chunks::<4>().0)
            .flat_map(|((x, b), inject)| hc::combine(x, b, inject))
            .collect();
        let residual_f32 = rounded(residual_ref.iter().copied());
        let rms_ref = |values: &[f32]| {
            values
                .as_chunks::<{ WIDE as usize }>()
                .0
                .iter()
                .flat_map(|x| {
                    hc::stream_rms(x)
                        .into_iter()
                        .zip(&gamma)
                        .map(|(r, &w)| r * f64::from(w))
                })
                .collect::<Vec<_>>()
        };
        let norm_ref = rms_ref(&residual_f32);
        let rank_buf = input(&mut gpu, if n == 1 { &rank } else { &activated });
        let xn_buf = input(&mut gpu, &xn);
        let gates = input(&mut gpu, &gates);
        let inject = input(&mut gpu, &injection);
        let branch = input(&mut gpu, &branch);
        let mixed = dest(&gpu, WIDTH * n);
        let residual = dest(&gpu, WIDE * n);
        let normalized = dest(&gpu, WIDE * n);
        let inputs = HcPostInputs {
            branch: (&branch).into(),
            residual: (&xn_buf).into(),
            inject: (&inject).into(),
            inject_offset: 0,
            inject_stride: 4,
        };
        let fused_pre = Q6HcPre::new(&gpu, n).unwrap();
        let fused_post = HcPostNorm::new(&gpu, n > 1).unwrap();
        gpu.run(|rec| {
            pre.record(rec, (&xn_buf).into(), (&gates).into(), (&mixed).into(), n, 0.25)?;
            post.record(
                rec,
                inputs,
                HcPostGate::Sigmoid {
                    combine: None,
                    scale: [1.0, 2.0],
                },
                (&residual).into(),
                n,
            )?;
            weighted.record(
                rec,
                dense(&xn_buf, [WIDTH, 4, n, 1]),
                Some(dense(&gain, [WIDTH, 4, 1, 1])),
                None,
                dense(&normalized, [WIDTH, 4, n, 1]),
                EPS,
            )
        })
        .unwrap();
        close(&mut gpu, &mixed, "random HC pre", &mixed_ref, 1e-5);
        close(&mut gpu, &residual, "random HC post", &residual_ref, 1e-5);
        close(
            &mut gpu,
            &normalized,
            "random HC weighted RMS",
            &rms_ref(&xn),
            1e-5,
        );
        gpu.run(|rec| {
            fused_pre.record(
                rec,
                (&weights).into(),
                (&rank_buf).into(),
                (&xn_buf).into(),
                (&mixed).into(),
                0.25,
            )?;
            fused_post.record(
                rec,
                inputs,
                (&gain).into(),
                HcPostNormOutputs {
                    post: (&residual).into(),
                    norm: (&normalized).into(),
                },
                n,
                [1.0, 2.0],
            )
        })
        .unwrap();
        close(
            &mut gpu,
            &mixed,
            &format!("random fused Q6 HC pre n={n}"),
            &mixed_ref,
            1e-5,
        );
        close(
            &mut gpu,
            &residual,
            &format!("random fused HC post n={n}"),
            &residual_ref,
            1e-5,
        );
        close(
            &mut gpu,
            &normalized,
            &format!("random fused HC post norm n={n}"),
            &norm_ref,
            1e-5,
        );
    }
    assert_no_validation_errors();
}

#[test]
#[ignore = "RX 7900 XTX; run through cargo xtask test-gpu hc_gdn"]
fn hc_gdn_random_scan() {
    let mut gpu = device();
    let mut rng = StdRng::seed_from_u64(102);
    let q = sample(&mut rng, KEY);
    let k = sample(&mut rng, KEY);
    let v = sample(&mut rng, VALUE);
    let beta = sample(&mut rng, 32);
    let alpha = sample(&mut rng, 32);
    let dt = sample(&mut rng, 32);
    let a: Vec<_> = sample(&mut rng, 32).into_iter().map(|x| -x.abs()).collect();
    let gamma = sample(&mut rng, 128);
    let z = sample(&mut rng, VALUE);
    let state: Vec<_> = sample(&mut rng, STATE).into_iter().map(|x| x * 0.25).collect();
    let q_norm = rounded(gdn::qk_scale(&rounded(gdn::qk_rms(&q))));
    let k_norm = rounded(gdn::qk_scale(&rounded(gdn::qk_rms(&k))));
    let beta_sigmoid = rounded(beta.iter().map(|&x| ops::sigmoid(f64::from(x))));
    let decay = rounded(
        alpha
            .iter()
            .zip(&dt)
            .zip(&a)
            .map(|((&x, &dt), &a)| ops::softplus(f64::from(x + dt)) * f64::from(a)),
    );
    let reference = gdn::state_update(
        &state,
        gdn::DeltaInput {
            q: &q_norm,
            k: &k_norm,
            v: &v,
            beta: &beta_sigmoid,
            log_decay: &decay,
        },
    );
    let head_norm = rounded(gdn::output_rms(&rounded(reference.output.iter().copied())));
    let gated_ref: Vec<_> = gdn::output_gamma(&head_norm, &gamma)
        .into_iter()
        .zip(&z)
        .map(|(x, &z)| x * ops::sigmoid(f64::from(z)))
        .collect();
    let q_raw = input(&mut gpu, &q);
    let k_raw = input(&mut gpu, &k);
    let v = input(&mut gpu, &v);
    let beta_raw = input(&mut gpu, &beta);
    let alpha = input(&mut gpu, &alpha);
    let q = input(&mut gpu, &q_norm);
    let k = input(&mut gpu, &k_norm);
    let beta = input(&mut gpu, &beta_sigmoid);
    let decay = input(&mut gpu, &decay);
    let dt = input(&mut gpu, &dt);
    let a = input(&mut gpu, &a);
    let gamma = input(&mut gpu, &gamma);
    let z = input(&mut gpu, &z);
    let state = input(&mut gpu, &state);
    let state_next = dest(&gpu, STATE);
    let readout = dest(&gpu, VALUE);
    let gated = dest(&gpu, VALUE);
    let exact = GdnInputs {
        q: dense(&q, [128, 16, 1, 1]),
        k: dense(&k, [128, 16, 1, 1]),
        v: dense(&v, [128, 32, 1, 1]),
        beta: dense(&beta, [1, 32, 1, 1]),
        decay: dense(&decay, [1, 32, 1, 1]),
        state: (&state).into(),
    };
    let raw = GdnInputs {
        q: dense(&q_raw, [128, 16, 1, 1]),
        k: dense(&k_raw, [128, 16, 1, 1]),
        beta: dense(&beta_raw, [1, 32, 1, 1]),
        decay: dense(&alpha, [1, 32, 1, 1]),
        ..exact
    };
    let pre = GdnPreWeights {
        dt: (&dt).into(),
        a: (&a).into(),
    };
    let output_shape = [128, 32, 1, 1];
    let norm = RmsNorm::new(&gpu, 128, RmsMode::SigmoidGate).unwrap();
    for (name, scan_inputs, weights) in [("unfused", exact, None), ("fused", raw, Some(pre))] {
        let scan = Gdn::new(&gpu, weights.is_some()).unwrap();
        gpu.run(|rec| {
            scan.record(
                rec,
                scan_inputs,
                weights,
                (&readout).into(),
                StateOutput::Cache((&state_next).into()),
                1,
            )?;
            rec.barrier();
            norm.record(
                rec,
                dense(&readout, output_shape),
                Some(vector(&gamma, 128)),
                Some(dense(&z, output_shape)),
                dense(&gated, output_shape),
                EPS,
            )
        })
        .unwrap();
        close(
            &mut gpu,
            &state_next,
            &format!("random {name} GDN state"),
            &reference.state,
            1e-5,
        );
        close(
            &mut gpu,
            &readout,
            &format!("random {name} GDN readout"),
            &reference.output,
            1e-5,
        );
        close(
            &mut gpu,
            &gated,
            &format!("random {name} GDN gated RMS"),
            &gated_ref,
            1e-5,
        );
    }
    assert_no_validation_errors();
}

#[test]
#[ignore = "RX 7900 XTX; run through cargo xtask test-gpu hc_gdn"]
fn hc_gdn_random_ple() {
    let mut gpu = device();
    let mut rng = StdRng::seed_from_u64(103);
    let im2col = PleIm2Col::new(&gpu).unwrap();
    let decode = PleDecodeDot::new(&gpu).unwrap();
    let batch = PleBatchDot::new(&gpu).unwrap();
    let repeat = UnaryKernel::new(&gpu, Unary::Repeat, false).unwrap();
    let residual = PleResidual::new(&gpu).unwrap();
    let sum = SumRows::new(&gpu).unwrap();
    let fused = BinaryKernel::new(&gpu, Binary::SigmoidMul, false).unwrap();
    let weight_half: Vec<_> = sample(&mut rng, WIDE * 4)
        .into_iter()
        .map(qx_ref::f16::from_f32)
        .collect();
    let weight_f32: Vec<_> = weight_half.iter().map(|v| v.to_f32()).collect();
    let weight = input(
        &mut gpu,
        &weight_half
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    for n in [1, 4, 8] {
        let projection = sample(&mut rng, WIDTH * n);
        let expected_repeat: Vec<_> = projection
            .as_chunks::<{ WIDTH as usize }>()
            .0
            .iter()
            .flat_map(|x| (0..4).flat_map(move |_| x.iter().copied()))
            .collect();
        let values = sample(&mut rng, WIDE * n);
        let gate = sample(&mut rng, 4 * n);
        let padded_values = sample(&mut rng, WIDE * (n + 9));
        let taps_expected = ple::conv_taps(&padded_values, n as usize);
        let dot_expected = ple::conv_dot(&taps_expected, &weight_f32, n as usize);
        let sum_expected: Vec<_> = values
            .as_chunks::<{ WIDTH as usize }>()
            .0
            .iter()
            .map(|row| row.iter().copied().map(f64::from).sum())
            .collect();
        let gate_expected: Vec<_> = values
            .as_chunks::<{ WIDTH as usize }>()
            .0
            .iter()
            .zip(&gate)
            .flat_map(|(row, &g)| {
                row.iter()
                    .map(move |&x| f64::from(x) * ops::sigmoid(f64::from(g)))
            })
            .collect();
        let expected_residual = rounded(ple::residual(&expected_repeat, &values, &values));
        let values = input(&mut gpu, &values);
        let projection = input(&mut gpu, &projection);
        let gates = input(&mut gpu, &gate);
        let padded = input(&mut gpu, &padded_values);
        let taps = dest(&gpu, WIDE * n * 4);
        let dot = dest(&gpu, WIDE * n);
        let transposed = dest(&gpu, WIDE * n);
        let sums = dest(&gpu, 4 * n);
        let repeated = dest(&gpu, WIDE * n);
        let output = dest(&gpu, WIDE * n);
        let gated = dest(&gpu, WIDE * n);
        let shape = [WIDTH, 4, n, 1];
        gpu.run(|rec| {
            repeat.record(rec, dense(&projection, [WIDTH, 1, n, 1]), dense(&repeated, shape))?;
            fused.record(
                rec,
                dense(&values, [WIDTH, 4, n, 1]),
                dense(&gates, [1, 4, n, 1]),
                dense(&gated, [WIDTH, 4, n, 1]),
            )?;
            sum.record(rec, (&values).into(), (&sums).into(), n)?;
            im2col.record(rec, (&padded).into(), (&taps).into(), n)?;
            rec.barrier();
            residual.record(
                rec,
                dense(&values, shape),
                dense(&values, shape),
                dense(&repeated, shape),
                dense(&output, shape),
            )?;
            if n == 1 {
                decode.record(rec, (&weight).into(), (&taps).into(), (&dot).into())?;
            } else {
                batch.record(rec, (&weight).into(), (&taps).into(), (&dot).into(), n)?;
                rec.barrier();
                batch.record_contiguous(rec, (&dot).into(), (&transposed).into(), n)?;
            }
            Ok(())
        })
        .unwrap();
        oracle_check(
            &gpu.download::<f32>(&repeated).unwrap(),
            &expected_repeat,
            "random PLE REPEAT",
            0.0,
        );
        oracle_check(
            &gpu.download::<f32>(&output).unwrap(),
            &expected_residual,
            "random PLE MULTI_ADD",
            0.0,
        );
        close(&mut gpu, &sums, "random PLE SUM_ROWS", &sum_expected, 1e-5);
        close(&mut gpu, &gated, "random PLE sigmoid-mul", &gate_expected, 1e-5);
        oracle_check(
            &gpu.download::<f32>(&taps).unwrap(),
            &taps_expected,
            "random PLE IM2COL",
            0.0,
        );
        close(
            &mut gpu,
            &dot,
            &format!("random PLE dot n={n}"),
            &dot_expected,
            1e-3,
        );
        if n > 1 {
            let raw = gpu.download::<f32>(&dot).unwrap();
            let channels: Vec<_> = (0..n as usize)
                .flat_map(|t| raw.chunks_exact(n as usize).map(move |channel| channel[t]))
                .collect();
            oracle_check(
                &gpu.download::<f32>(&transposed).unwrap(),
                &channels,
                "random PLE CONT",
                0.0,
            );
        }
    }
    assert_no_validation_errors();
}
