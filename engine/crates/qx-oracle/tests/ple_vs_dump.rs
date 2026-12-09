//! CPU-only Engram PLE checks. Callback ordinals resolve the short dump's unnamed nodes.

use qx_gguf::{MappedModel, Model, Value};
use qx_oracle::{Dump, metrics};
use qx_ref::{dequant::QType, f16, hc, ops, ple};
use std::{collections::BTreeMap, path::Path};

#[derive(Default)]
struct Report(BTreeMap<&'static str, (f64, f64, bool)>);

impl Report {
    fn add(&mut self, op: &'static str, got: &[f64], want: &[f32], gate: bool) {
        assert_eq!(got.len(), want.len(), "{op}");
        assert!(got.iter().all(|v| v.is_finite()), "{op}");
        let cos = metrics::cosine(&f32_values(got), want);
        let (error, scale) = got.iter().zip(want).fold((0.0f64, 0.0f64), |(d, m), (&g, &w)| {
            (d.max((g - f64::from(w)).abs()), m.max(f64::from(w).abs()))
        });
        let entry = self.0.entry(op).or_insert((1.0, 0.0, gate));
        entry.0 = entry.0.min(cos);
        entry.1 = entry.1.max(if scale == 0.0 { error } else { error / scale });
    }

    fn print_and_check(self, step: u32, n: usize) -> Vec<String> {
        println!(
            "PLE n={n} step {step}: {:<35} {:>14} {:>12}",
            "op", "worst cosine", "max nerr"
        );
        let mut errors = Vec::new();
        for (op, (cos, err, gate)) in self.0 {
            println!("{op:<54} {cos:>14.9} {err:>12.3e}");
            // The batched RDNA 3 F16-accumulator convolution can round differently
            // from the two-stage reference around half-precision boundaries. E.g.
            // prefill conv element 112065 differs by one f16 ULP (3.208e-5 normalized).
            // The chained comparison also crosses BF16 and F16 input conversions.
            let limit = match (n, op) {
                (32, "conv depthwise dot") => 4e-5,
                (32, "chained PLE") => 7e-5,
                (4, "chained PLE") => 1.3e-5,
                _ => 1e-5,
            };
            if gate && err > limit {
                errors.push(format!("step {step} {op}: {err:.3e}"));
            }
        }
        errors
    }
}

#[allow(clippy::cast_possible_truncation)]
fn f32_values(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

fn unary(values: &[f32], f: impl Fn(f64) -> f64) -> Vec<f64> {
    values.iter().map(|&v| f(f64::from(v))).collect()
}

fn metadata_array(model: &Model, suffix: &str) -> Vec<u64> {
    let key = format!("qwen4exp.ple.{suffix}");
    let Some(Value::Array(values)) = model.get(&key) else {
        panic!("missing {key}")
    };
    values
        .iter()
        .map(|v| v.as_u64().unwrap_or_else(|| panic!("invalid {key}: {v:?}")))
        .collect()
}

fn col(values: &[f32], width: usize, token: usize) -> &[f32] {
    &values[token * width..][..width]
}

#[test]
#[ignore = "needs bench_results/engine/oracle/short and models/ (CPU only)"]
fn ple_matches_oracle() {
    use hc::{FEATURES, STREAMS, WIDE};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let dump = Dump::open(root.join("bench_results/engine/oracle/short")).unwrap();
    let model = MappedModel::open(root.join(&dump.manifest.model)).unwrap();
    let override_model = dump
        .manifest
        .args
        .windows(2)
        .find(|a| a[0] == "--ple")
        .map(|a| MappedModel::open(root.join(&a[1])).unwrap());
    let table = override_model
        .as_ref()
        .unwrap_or(&model)
        .require("per_layer_token_embd.weight")
        .unwrap();
    let ty = QType::from_ggml_id(table.info.ty.id()).unwrap();
    let width = usize::try_from(table.info.ne[0]).unwrap();
    println!("PLE table used by the dump: {ty:?}");
    let meta = model.model();
    let number = |name| meta.arch_u64(&format!("ple.{name}"));
    let config = ple::HashConfig {
        multipliers: &metadata_array(meta, "layer_multipliers"),
        heads_per_ngram: usize::try_from(number("heads_per_ngram").unwrap()).unwrap(),
        head_offsets: &metadata_array(meta, "head_offsets"),
        head_vocab_sizes: &metadata_array(meta, "head_vocab_sizes"),
        eos: u32::try_from(number("eos_token_id").unwrap()).unwrap(),
        image: number("image_token_id").map(|v| u32::try_from(v).unwrap()),
    };
    assert_eq!(
        config.multipliers.len(),
        usize::try_from(number("ngram_size").unwrap()).unwrap()
    );
    assert_eq!(
        ple::CONV_TAPS,
        usize::try_from(number("conv_kernel").unwrap()).unwrap()
    );
    let bytes = |suffix| {
        model
            .require(&format!("blk.1.ple_{suffix}.weight"))
            .unwrap()
            .bytes
    };
    let f32_weight = |suffix| {
        bytes(suffix)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect::<Vec<_>>()
    };
    let conv_weights: Vec<_> = bytes("conv1d")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| f16::from_le_bytes(*v).to_f32())
        .collect();
    let weights = ple::Weights {
        key: bytes("key"),
        value: bytes("value"),
        key_norm: &f32_weight("norm_key"),
        query_norm: &f32_weight("norm_query"),
        conv_norm: &f32_weight("norm_conv"),
        conv: &conv_weights,
    };
    let mut failures = Vec::new();
    for step in [1, 9, 0] {
        let read = |seq| {
            let t = dump
                .tensors()
                .iter()
                .find(|t| t.step == step && t.seq == seq)
                .unwrap();
            dump.read_f32(t).unwrap()
        };
        let [start, end] = dump.manifest.steps[step as usize]
            .token_range
            .map(|v| usize::try_from(v).unwrap());
        let n = end - start;
        let tokens = &dump.manifest.tokens;
        let mut report = Report::default();
        let rows: Vec<_> = (start..end)
            .flat_map(|t| {
                let prev: Vec<_> = (1..config.multipliers.len())
                    .map(|d| t.checked_sub(d).map(|p| u32::try_from(tokens[p]).unwrap()))
                    .collect();
                config.rows(Some(u32::try_from(tokens[t]).unwrap()), &prev)
            })
            .collect();
        let gathered = ple::gather(ty, table.bytes, width, &rows).unwrap();
        assert_eq!(gathered, read(0), "step {step}: hash and row gather");
        let [
            emb,
            key,
            value,
            key_rms,
            key_norm,
            hidden,
            query_rms,
            query_norm,
            dot,
            signed,
            gate,
            gated,
            conv_rms,
            conv_norm,
        ] = [1, 137, 132, 147, 148, 159, 160, 161, 165, 170, 171, 172, 175, 176].map(read);
        let [score_product, score_sum, sign, abs, clamp, root] = [162, 164, 166, 167, 168, 169].map(read);
        assert_eq!(gathered, emb, "step {step}: PLE embedding order");
        report.add("hash + gather", &unary(&gathered, |v| v), &emb, true);
        for t in 0..n {
            let emb = col(&emb, FEATURES, t);
            let key = col(&key, WIDE, t);
            let value = col(&value, FEATURES, t);
            let key_rms = col(&key_rms, WIDE, t);
            let key_norm = col(&key_norm, WIDE, t);
            let query_rms = col(&query_rms, WIDE, t);
            let query_norm = col(&query_norm, WIDE, t);
            let score = col(&dot, STREAMS, t);
            let gate = col(&gate, STREAMS, t);
            let gated = col(&gated, WIDE, t);
            let conv_rms = col(&conv_rms, WIDE, t);
            for (name, f32_name, mat, got, want) in [
                (
                    "key BF16",
                    "key [x f32]",
                    weights.key,
                    weights.key(emb, n).unwrap(),
                    key,
                ),
                (
                    "value BF16",
                    "value [x f32]",
                    weights.value,
                    weights.value(emb, n).unwrap(),
                    value,
                ),
            ] {
                report.add(name, &got, want, true);
                report.add(
                    f32_name,
                    &ops::matvec(QType::Bf16, mat, FEATURES, want.len(), emb).unwrap(),
                    want,
                    false,
                );
            }
            report.add("key RMS", &hc::stream_rms(key), key_rms, true);
            report.add(
                "key gamma",
                &hc::multiply(key_rms, weights.key_norm),
                key_norm,
                true,
            );
            report.add(
                "query RMS",
                &hc::stream_rms(col(&hidden, WIDE, t)),
                query_rms,
                true,
            );
            report.add(
                "query gamma",
                &hc::multiply(query_rms, weights.query_norm),
                query_norm,
                true,
            );
            report.add(
                "scaled stream dot",
                &ple::scores(key_norm, query_norm),
                score,
                true,
            );
            report.add(
                "score multiply",
                &hc::multiply(key_norm, query_norm),
                col(&score_product, WIDE, t),
                true,
            );
            let sums: Vec<f64> = col(&score_product, WIDE, t)
                .as_chunks::<FEATURES>()
                .0
                .iter()
                .map(|s| s.iter().copied().map(f64::from).sum())
                .collect();
            let sum = col(&score_sum, STREAMS, t);
            report.add("score sum", &sums, sum, true);
            report.add("score scale", &unary(sum, |v| v / 2048.0_f64.sqrt()), score, true);
            let sign = col(&sign, STREAMS, t);
            let abs = col(&abs, STREAMS, t);
            let clamp = col(&clamp, STREAMS, t);
            let root = col(&root, STREAMS, t);
            report.add(
                "score sign",
                &unary(score, |v| if v == 0.0 { 0.0 } else { v.signum() }),
                sign,
                true,
            );
            report.add("score abs", &unary(score, f64::abs), abs, true);
            report.add("score clamp", &unary(abs, |v| v.max(1e-6)), clamp, true);
            report.add("score sqrt", &unary(clamp, f64::sqrt), root, true);
            report.add(
                "score sign multiply",
                &hc::multiply(sign, root),
                col(&signed, STREAMS, t),
                true,
            );
            report.add(
                "signed root",
                &unary(score, ple::signed_root),
                col(&signed, STREAMS, t),
                true,
            );
            report.add(
                "gate sigmoid",
                &unary(col(&signed, STREAMS, t), ops::sigmoid),
                gate,
                true,
            );
            report.add("gated value", &ple::gated_value(value, gate), gated, true);
            report.add("conv RMS", &hc::stream_rms(gated), conv_rms, true);
            report.add(
                "conv gamma",
                &hc::multiply(conv_rms, weights.conv_norm),
                col(&conv_norm, WIDE, t),
                true,
            );
        }
        let [history, padded, tail, taps, dot, raw, conv, update, output] =
            [151, 180, 183, 184, 186, 190, 194, 195, 196].map(read);
        let (p, next) = ple::conv_window(&history, &conv_norm);
        report.add("conv concatenate", &unary(&p, |v| v), &padded, true);
        report.add("conv history write", &unary(&next, |v| v), &tail, true);
        report.add(
            "conv IM2COL",
            &unary(&ple::conv_taps(&padded, n), |v| v),
            &taps,
            true,
        );
        report.add(
            "conv depthwise dot",
            &ple::conv_dot(&taps, weights.conv, n),
            &dot,
            true,
        );
        report.add("conv SiLU", &unary(&raw, ops::silu), &conv, true);
        let add = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&a, &b)| f64::from(a) + f64::from(b))
                .collect::<Vec<_>>()
        };
        report.add("conv + gated value", &add(&conv, &gated), &update, true);
        report.add("residual add", &add(&hidden, &update), &output, true);
        let chained = weights.forward(&hidden, &gathered, &history, n).unwrap();
        report.add("chained PLE", &chained.output, &output, true);
        report.add("chained history", &unary(&chained.history, |v| v), &tail, true);
        failures.extend(report.print_and_check(step, n));
    }
    assert!(failures.is_empty(), "PLE error gates: {failures:#?}");
}
