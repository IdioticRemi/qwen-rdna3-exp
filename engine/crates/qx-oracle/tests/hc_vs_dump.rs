//! CPU-only checks of block 0 and 3 HC and the output head against the saved short dump.
//! Unnamed nodes are addressed by callback sequence (see docs/qwen4exp-graph.md).

use qx_gguf::MappedModel;
use qx_oracle::{Dump, metrics};
use qx_ref::{dequant::QType, hc, ops};
use std::{collections::BTreeMap, path::Path};

struct MixNodes {
    // Residual, RMS, flattened RMS*gamma, down, scaled down, SiLU, up, mix.
    mix: [u32; 8],
    rank_view: Option<u32>,
    // Inject view, sigmoid, scatter scale, block output, combined residual.
    post: Option<[u32; 5]>,
    weights: &'static str,
}

const CASES: [MixNodes; 5] = [
    MixNodes {
        mix: [5, 11, 14, 16, 17, 23, 27, 31],
        rank_view: Some(19),
        post: Some([70, 82, 83, 81, 84]),
        weights: "blk.0.hc_attn",
    },
    MixNodes {
        mix: [84, 85, 87, 89, 90, 92, 93, 95],
        rank_view: Some(91),
        post: Some([152, 156, 157, 155, 158]),
        weights: "blk.0.hc_ffn",
    },
    MixNodes {
        mix: [456, 457, 459, 462, 463, 465, 466, 468],
        rank_view: Some(464),
        post: Some([535, 548, 549, 547, 550]),
        weights: "blk.3.hc_attn",
    },
    MixNodes {
        mix: [550, 551, 553, 555, 556, 558, 559, 561],
        rank_view: Some(557),
        post: Some([599, 606, 607, 604, 608]),
        weights: "blk.3.hc_ffn",
    },
    MixNodes {
        mix: [5471, 5472, 5474, 5476, 5477, 5478, 5479, 5481],
        rank_view: None,
        post: None,
        weights: "output_hc",
    },
];

#[allow(clippy::cast_possible_truncation)]
fn f32_values(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

#[derive(Default)]
struct Report(BTreeMap<&'static str, (f64, f64, Option<f64>)>);

impl Report {
    fn add(&mut self, op: &'static str, got: &[f64], want: &[f32], limit: Option<f64>) {
        assert_eq!(got.len(), want.len(), "{op}");
        assert!(got.iter().all(|v| v.is_finite()), "{op}");
        let cos = metrics::cosine(&f32_values(got), want);
        let (error, scale) = got.iter().zip(want).fold((0.0f64, 0.0f64), |(d, m), (&g, &w)| {
            (d.max((g - f64::from(w)).abs()), m.max(f64::from(w).abs()))
        });
        let entry = self.0.entry(op).or_insert((1.0, 0.0, limit));
        entry.0 = entry.0.min(cos);
        entry.1 = entry.1.max(if scale == 0.0 { error } else { error / scale });
    }

    fn print_and_check(self, step: u32) -> Vec<String> {
        println!(
            "HC step {step}: {:<35} {:>14} {:>12}",
            "op", "worst cosine", "max nerr"
        );
        let mut errors = Vec::new();
        for (op, (cos, err, limit)) in self.0 {
            println!("{op:<46} {cos:>14.9} {err:>12.3e}");
            if limit.is_some_and(|limit| err > limit) {
                errors.push(format!("step {step} {op}: {err:.3e}"));
            }
        }
        errors
    }
}

#[test]
#[ignore = "needs bench_results/engine/oracle/short and models/ (CPU only)"]
fn hc_matches_oracle() {
    use hc::{FEATURES, RANK, STREAMS, WIDE};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let dump = Dump::open(root.join("bench_results/engine/oracle/short")).unwrap();
    let model = MappedModel::open(root.join(&dump.manifest.model)).unwrap();
    let mut failures = Vec::new();
    for step in [1, 9, 0] {
        let read = |seq| {
            let e = dump
                .tensors()
                .iter()
                .find(|t| t.step == step && t.seq == seq)
                .unwrap();
            dump.read_f32(e).unwrap()
        };
        let mut report = Report::default();
        for case in &CASES {
            let [x, rms, norm, down, scaled, silu, up, mixed] = case.mix.map(read);
            let post = case.post.map(|p| p.map(read));
            let rank_view = case.rank_view.map(read);
            let head = post.is_none();
            let get = |suffix| {
                model
                    .require(&format!("{}_{suffix}.weight", case.weights))
                    .unwrap()
            };
            let gamma: Vec<_> = get("norm")
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect();
            let weights = hc::Weights {
                gamma: &gamma,
                down: get(if head { "down" } else { "down_inject" }).bytes,
                up: get("up").bytes,
                output_head: head,
            };
            let n = x.len() / WIDE;
            let down_width = if head { RANK } else { RANK + STREAMS };
            let up_type = if head { QType::Q8_0 } else { QType::Q6K };
            let label = |trunk, head_op| if head { head_op } else { trunk };
            for t in 0..n {
                let col = |v, w| column(v, w, t);
                let mut check = |op, got: Vec<f64>, want, limit| report.add(op, &got, want, limit);
                let gate = Some(1e-5);
                // In the prefill MMQ path a handful of activations near half-integer
                // Q8_1 boundaries land in the adjacent bin. Fitting the isolated down
                // residual to each weight column recovered a ±1 code change, e.g.
                // block 0 attention token 1, column 3060 (CPU scaled input -63.500004).
                let prefill_gate = |limit| if n == 32 && !head { Some(limit) } else { gate };
                let (x, norm, down, scaled, silu, up, mixed) = (
                    col(&x, WIDE),
                    col(&norm, WIDE),
                    col(&down, down_width),
                    col(&scaled, down_width),
                    col(&silu, RANK),
                    col(&up, WIDE),
                    col(&mixed, FEATURES),
                );
                check("stream RMS", hc::stream_rms(x), col(&rms, WIDE), gate);
                check("stream gamma", hc::multiply(col(&rms, WIDE), &gamma), norm, gate);
                check(
                    label("down q8_0", "head down q8_0"),
                    weights.down(norm, n).unwrap(),
                    down,
                    prefill_gate(3e-4), // 2.698e-4 measured
                );
                check(
                    label("down [x f32]", "head down [x f32]"),
                    ops::matvec(QType::Q8_0, weights.down, WIDE, down_width, norm).unwrap(),
                    down,
                    None,
                );
                check(
                    label("down [x q8_1]", "head down [x q8_1]"),
                    ops::matvec(
                        QType::Q8_0,
                        weights.down,
                        WIDE,
                        down_width,
                        &ops::q8_1_roundtrip(norm),
                    )
                    .unwrap(),
                    down,
                    None,
                );
                check("down scale", hc::down_scale(down), scaled, gate);
                let rank = rank_view
                    .as_deref()
                    .map_or(&scaled[..RANK], |view| col(view, RANK));
                assert_eq!(rank, &scaled[..RANK], "{} step {step}, token {t}", case.weights);
                check(
                    "rank SiLU",
                    rank.iter().map(|&v| ops::silu(f64::from(v))).collect(),
                    silu,
                    gate,
                );
                check(
                    label("up q6_K", "head up q8_0"),
                    weights.up(silu, n).unwrap(),
                    up,
                    gate,
                );
                check(
                    label("up [x f32]", "head up [x f32]"),
                    ops::matvec(up_type, weights.up, RANK, WIDE, silu).unwrap(),
                    up,
                    None,
                );
                check(
                    label("up [x q8_1]", "head up [x q8_1]"),
                    ops::matvec(up_type, weights.up, RANK, WIDE, &ops::q8_1_roundtrip(silu)).unwrap(),
                    up,
                    None,
                );
                check("gated pre", hc::gated_mix(norm, up), mixed, gate);
                let chain = weights.mix(x, n).unwrap();
                check(
                    label("chained mix", "chained head"),
                    chain.mixed,
                    mixed,
                    prefill_gate(3.5e-3),
                );
                if let Some([inject, sig, scatter, block, combined]) = &post {
                    let (inject, sig, scatter, block, combined) = (
                        col(inject, STREAMS),
                        col(sig, STREAMS),
                        col(scatter, STREAMS),
                        col(block, FEATURES),
                        col(combined, WIDE),
                    );
                    check(
                        "inject view",
                        scaled[RANK..].iter().map(|&v| f64::from(v)).collect(),
                        inject,
                        gate,
                    );
                    check(
                        "inject sigmoid",
                        inject.iter().map(|&v| ops::sigmoid(f64::from(v))).collect(),
                        sig,
                        gate,
                    );
                    check(
                        "inject scale",
                        sig.iter().map(|&v| 2.0 * f64::from(v)).collect(),
                        scatter,
                        gate,
                    );
                    check("post scatter", hc::scatter(x, block, scatter), combined, gate);
                    // HC owns mix and scatter; the independent mixer/FFN result is the other input.
                    check(
                        "chained mix and post",
                        hc::combine(x, block, &chain.inject.unwrap()),
                        combined,
                        prefill_gate(4e-5),
                    );
                }
            }
        }
        failures.extend(report.print_and_check(step));
    }
    assert!(failures.is_empty(), "HC error gates: {failures:#?}");
}

fn column(values: &[f32], width: usize, token: usize) -> &[f32] {
    &values[token * width..][..width]
}
