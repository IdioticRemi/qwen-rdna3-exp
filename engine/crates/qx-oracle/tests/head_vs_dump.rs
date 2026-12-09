//! CPU-only oracle for the trunk HC output mix and 248,320-way logits.

use qx_gguf::MappedModel;
use qx_oracle::metrics::{compare_logits, cosine};
use qx_oracle::{Dump, TensorEntry};
use qx_ref::{hc, ops, qsa};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug)]
struct Stat {
    cosine: f64,
    nerr: f64,
}

#[allow(clippy::cast_possible_truncation)] // compare_logits consumes the ggml f32 result
fn record(report: &mut BTreeMap<&'static str, Stat>, name: &'static str, got: &[f64], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    let c = cosine(&got.iter().map(|&v| v as f32).collect::<Vec<_>>(), want);
    let (mut maxdiff, mut maxwant) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite() && w.is_finite());
        maxdiff = maxdiff.max((g - f64::from(w)).abs());
        maxwant = maxwant.max(f64::from(w).abs());
    }
    let nerr = if maxwant == 0.0 {
        maxdiff
    } else {
        maxdiff / maxwant
    };
    let s = report.entry(name).or_insert(Stat {
        cosine: 1.0,
        nerr: 0.0,
    });
    s.cosine = s.cosine.min(c);
    s.nerr = s.nerr.max(nerr);
}

fn head_node(dump: &Dump, anchor: &TensorEntry, offset: u32, op: &str) -> Vec<f32> {
    let node = dump
        .tensors()
        .iter()
        .find(|e| e.key() == (anchor.step, anchor.seq + offset))
        .unwrap();
    assert_eq!(node.op, op);
    dump.read_f32(node).unwrap()
}

#[test]
#[ignore = "needs bench_results/engine/oracle/short and models/ (CPU only)"]
#[allow(clippy::cast_possible_truncation)] // f64 logits are stored in the graph as f32
fn output_head_matches_vulkan_oracle() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let dump = Dump::open(root.join("bench_results/engine/oracle/short")).unwrap();
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let gamma = model.require("output_hc_norm.weight").unwrap();
    let gamma: Vec<_> = gamma
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    let down = model.require("output_hc_down.weight").unwrap();
    let up = model.require("output_hc_up.weight").unwrap();
    let output = model.require("output.weight").unwrap();
    assert_eq!(gamma.len(), 4 * qsa::EMBED);
    let hc = hc::Weights {
        gamma: &gamma,
        down: down.bytes,
        up: up.bytes,
        output_head: true,
    };
    let mut failures = Vec::new();
    println!(
        "{:<23} {:>5} {:>5} {:>14} {:>12}",
        "head op", "batch", "rows", "worst cosine", "max nerr"
    );
    for step in [0, 1, 9, 10] {
        let mut report = BTreeMap::new();
        let anchor = dump.find(step, "h_nextn").next().unwrap();
        let residual = dump.read_f32(anchor).unwrap();
        let rms = head_node(&dump, anchor, 1, "RMS_NORM");
        let normed = head_node(&dump, anchor, 2, "MUL");
        let projected = head_node(&dump, anchor, 5, "MUL_MAT");
        let scaled = head_node(&dump, anchor, 6, "SCALE");
        let silu = head_node(&dump, anchor, 7, "SILU");
        let gate = head_node(&dump, anchor, 8, "MUL_MAT");
        let mixed = head_node(&dump, anchor, 10, "DSV4_HC_PRE");
        let logits = dump.step_logits(step).unwrap();
        let n = dump.manifest.steps[step as usize].n_outputs as usize;
        let batch = dump.manifest.steps[step as usize].n_tokens;
        let activation = if n == 1 {
            qsa::Activation::F32
        } else {
            qsa::Activation::Q8_1
        };
        let mut all_logits = Vec::with_capacity(logits.len());
        for t in 0..n {
            let wide = t * gamma.len()..(t + 1) * gamma.len();
            let low = t * 256..(t + 1) * 256;
            let mix = t * qsa::EMBED..(t + 1) * qsa::EMBED;
            let vocab = t * qsa::VOCAB..(t + 1) * qsa::VOCAB;
            record(
                &mut report,
                "output HC RMS",
                &qsa::rms_heads(&residual[wide.clone()], qsa::EMBED),
                &rms[wide.clone()],
            );
            record(
                &mut report,
                "output HC gamma",
                &qsa::apply_gamma(&rms[wide.clone()], &gamma),
                &normed[wide.clone()],
            );
            record(
                &mut report,
                "output HC down",
                &qsa::project(
                    qx_ref::dequant::QType::Q8_0,
                    down.bytes,
                    256,
                    &normed[wide.clone()],
                    activation,
                )
                .unwrap(),
                &projected[low.clone()],
            );
            let scale: Vec<_> = projected[low.clone()]
                .iter()
                .map(|&x| f64::from(x) * 0.25)
                .collect();
            record(&mut report, "output HC scale", &scale, &scaled[low.clone()]);
            let activated: Vec<_> = scaled[low.clone()]
                .iter()
                .map(|&x| ops::silu(f64::from(x)))
                .collect();
            record(&mut report, "output HC SiLU", &activated, &silu[low.clone()]);
            record(
                &mut report,
                "output HC up",
                &qsa::project(
                    qx_ref::dequant::QType::Q8_0,
                    up.bytes,
                    gamma.len(),
                    &silu[low],
                    activation,
                )
                .unwrap(),
                &gate[wide.clone()],
            );
            record(
                &mut report,
                "result_norm",
                &qsa::head_mix(&normed[wide.clone()], &gate[wide]),
                &mixed[mix.clone()],
            );
            let got = qsa::head_logits(output.bytes, &mixed[mix]).unwrap();
            record(&mut report, "result_output", &got, &logits[vocab]);
            all_logits.extend(got.into_iter().map(|v| v as f32));
        }
        for (op, s) in report {
            println!("{op:<23} {batch:>5} {n:>5} {:>14.9} {:>12.3e}", s.cosine, s.nerr);
            if s.nerr >= 1e-5 {
                failures.push(format!("{op} n={batch}: {:.3e}", s.nerr));
            }
        }
        let logit_stats = compare_logits(&logits, &all_logits, qsa::VOCAB);
        println!(
            "batch {batch}: top-1 {:.0}%, mean KL {:.3e}, max KL {:.3e}",
            logit_stats.top1_agreement * 100.0,
            logit_stats.mean_kl,
            logit_stats.max_kl
        );
        assert_eq!(logit_stats.top1_agreement, 1.0);
        assert!(logit_stats.max_kl < 1e-8);
        if step == 1 {
            let full = qsa::output_head(&hc, output.bytes, &residual, n).unwrap();
            let full: Vec<_> = full.into_iter().map(|x| x as f32).collect();
            let stats = compare_logits(&logits, &full, qsa::VOCAB);
            println!(
                "composed head, batch 1: top-1 {:.0}%, KL {:.3e}",
                stats.top1_agreement * 100.0,
                stats.max_kl
            );
            assert_eq!(stats.top1_agreement, 1.0);
            assert!(stats.max_kl < 1e-8);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join(", "));
}
