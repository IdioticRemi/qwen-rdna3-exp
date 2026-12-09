//! CPU-only block 0 GDN checks using the saved short dump's callback ordinals.

use qx_gguf::MappedModel;
use qx_oracle::{Dump, metrics};
use qx_ref::{dequant::QType, gdn, hc, ops};
use std::{collections::BTreeMap, path::Path};

struct Step<'a> {
    dump: &'a Dump,
    idx: u32,
}

impl Step<'_> {
    fn read(&self, seq: u32) -> Vec<f32> {
        let t = self
            .dump
            .tensors()
            .iter()
            .find(|t| t.step == self.idx && t.seq == seq)
            .unwrap();
        self.dump.read_f32(t).unwrap()
    }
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

    fn print_and_check(self, case: &str) -> Vec<String> {
        println!(
            "GDN {case}: {:<35} {:>14} {:>12}",
            "op", "worst cosine", "max nerr"
        );
        let mut errors = Vec::new();
        for (op, (cos, err, limit)) in self.0 {
            println!("{op:<46} {cos:>14.9} {err:>12.3e}");
            if limit.is_some_and(|limit| err > limit) {
                errors.push(format!("{case} {op}: {err:.3e}"));
            }
        }
        errors
    }
}

const GATE: Option<f64> = Some(1e-5);

#[allow(clippy::cast_possible_truncation)]
fn f32_values(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

fn widen(values: &[f32]) -> Vec<f64> {
    values.iter().copied().map(f64::from).collect()
}

fn unary(values: &[f32], f: impl Fn(f64) -> f64) -> Vec<f64> {
    values.iter().map(|&v| f(f64::from(v))).collect()
}

fn col(values: &[f32], width: usize, token: usize) -> &[f32] {
    &values[token * width..][..width]
}

fn scan(step: &Step<'_>, mut state: Vec<f32>, n: usize, report: &mut Report) {
    use gdn::{KEY_WIDTH, VALUE_HEADS, VALUE_WIDTH};
    let [q, k, v, b, g, readout] = [59, 60, 56, 71, 63, 75].map(|s| step.read(s));
    for t in 0..n {
        let out = gdn::state_update(
            &state,
            gdn::DeltaInput {
                q: col(&q, KEY_WIDTH, t),
                k: col(&k, KEY_WIDTH, t),
                v: col(&v, VALUE_WIDTH, t),
                beta: col(&b, VALUE_HEADS, t),
                log_decay: col(&g, VALUE_HEADS, t),
            },
        );
        report.add(
            "updated-state readout",
            &out.output,
            col(&readout, VALUE_WIDTH, t),
            GATE,
        );
        if t + 1 == n {
            report.add("updated state", &out.state, &step.read(74), GATE);
        }
        state = f32_values(&out.state);
    }
}

fn projections(step: &Step<'_>, w: &gdn::Weights<'_>, n: usize, report: &mut Report) {
    use gdn::{QKV_WIDTH, VALUE_HEADS, VALUE_WIDTH};
    use hc::FEATURES;
    let [x, qkvz, ba, y, out] = [31, 33, 53, 80, 81].map(|s| step.read(s));
    let [qkv, z, beta, alpha] = [34, 69, 65, 57].map(|s| step.read(s));
    for t in 0..n {
        let x = col(&x, FEATURES, t);
        let y = col(&y, VALUE_WIDTH, t);
        let qkvz = col(&qkvz, QKV_WIDTH + VALUE_WIDTH, t);
        let ba = col(&ba, 2 * VALUE_HEADS, t);
        let out = col(&out, FEATURES, t);
        assert_eq!(&qkvz[..QKV_WIDTH], col(&qkv, QKV_WIDTH, t));
        assert_eq!(&qkvz[QKV_WIDTH..], col(&z, VALUE_WIDTH, t));
        assert_eq!(&ba[..VALUE_HEADS], col(&beta, VALUE_HEADS, t));
        assert_eq!(&ba[VALUE_HEADS..], col(&alpha, VALUE_HEADS, t));
        report.add("qkvz q5_K", &w.qkvz(x).unwrap(), qkvz, GATE);
        report.add("beta/alpha q8_0", &w.beta_alpha(x, n).unwrap(), ba, GATE);
        report.add("output q8_0", &w.out(y, n).unwrap(), out, GATE);
        for (label, ty, bytes, x, want) in [
            ("qkvz", QType::Q5K, w.qkvz, x, qkvz),
            ("beta/alpha", QType::Q8_0, w.beta_alpha, x, ba),
            ("output", QType::Q8_0, w.out, y, out),
        ] {
            // These paths are diagnostic baselines. Only the selected production model is gated.
            let names = match label {
                "qkvz" => ["qkvz [x f32]", "qkvz [x q8_1]"],
                "beta/alpha" => ["beta/alpha [x f32]", "beta/alpha [x q8_1]"],
                _ => ["output [x f32]", "output [x q8_1]"],
            };
            for (name, x) in names.into_iter().zip([x.to_vec(), ops::q8_1_roundtrip(x)]) {
                let got = ops::matvec(ty, bytes, x.len(), want.len(), &x).unwrap();
                report.add(name, &got, want, None);
            }
        }
    }
}

fn local_ops(step: &Step<'_>, w: &gdn::Weights<'_>, n: usize, report: &mut Report) {
    use gdn::{KEY_WIDTH, QKV_WIDTH, VALUE_HEADS, VALUE_WIDTH};
    let [history, qkv, padded, tail, raw, silu] = [30, 34, 38, 42, 44, 45].map(|s| step.read(s));
    let (p, next) = gdn::conv_window(&history, &qkv);
    report.add("conv concatenate", &widen(&p), &padded, GATE);
    report.add("conv history write", &widen(&next), &tail, GATE);
    report.add("SSM_CONV", &gdn::conv_raw(&padded, w.conv, n), &raw, GATE);
    report.add("conv SiLU", &unary(&raw, ops::silu), &silu, GATE);
    let [q, k, v] = [48, 49, 56].map(|s| step.read(s));
    for t in 0..n {
        let channels = col(&silu, QKV_WIDTH, t);
        assert_eq!(&channels[..KEY_WIDTH], col(&q, KEY_WIDTH, t));
        assert_eq!(&channels[KEY_WIDTH..2 * KEY_WIDTH], col(&k, KEY_WIDTH, t));
        assert_eq!(&channels[2 * KEY_WIDTH..], col(&v, VALUE_WIDTH, t));
    }
    for (rms_name, scale_name, [raw, rms, scaled]) in [
        ("Q RMS", "Q scale", [48, 51, 59]),
        ("K RMS", "K scale", [49, 52, 60]),
    ] {
        let [raw, rms, scaled] = [raw, rms, scaled].map(|s| step.read(s));
        report.add(rms_name, &gdn::qk_rms(&raw), &rms, GATE);
        report.add(scale_name, &gdn::qk_scale(&rms), &scaled, GATE);
    }
    let [alpha, bias, softplus, decay, beta, sigmoid] = [57, 61, 62, 63, 65, 71].map(|s| step.read(s));
    for t in 0..n {
        let a = col(&alpha, VALUE_HEADS, t);
        let b = col(&bias, VALUE_HEADS, t);
        let s = col(&softplus, VALUE_HEADS, t);
        report.add("alpha bias", &gdn::alpha_bias(a, w.dt_bias), b, GATE);
        report.add("alpha softplus", &unary(b, ops::softplus), s, GATE);
        report.add(
            "log decay",
            &hc::multiply(s, w.a),
            col(&decay, VALUE_HEADS, t),
            GATE,
        );
    }
    report.add("beta sigmoid", &unary(&beta, ops::sigmoid), &sigmoid, GATE);
    let [readout, rms, gamma, z, z_gate, gated] = [75, 77, 78, 69, 72, 79].map(|s| step.read(s));
    report.add("output RMS", &gdn::output_rms(&readout), &rms, GATE);
    report.add("output gamma", &gdn::output_gamma(&rms, w.norm), &gamma, GATE);
    report.add("z sigmoid", &unary(&z, ops::sigmoid), &z_gate, GATE);
    for t in 0..n {
        report.add(
            "output gate multiply",
            &hc::multiply(col(&gamma, VALUE_WIDTH, t), col(&z_gate, VALUE_WIDTH, t)),
            col(&gated, VALUE_WIDTH, t),
            GATE,
        );
    }
}

#[test]
#[ignore = "needs bench_results/engine/oracle/short and models/ (CPU only)"]
fn gdn_matches_oracle() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let dump = Dump::open(root.join("bench_results/engine/oracle/short")).unwrap();
    let model = MappedModel::open(root.join(&dump.manifest.model)).unwrap();
    let bytes = |suffix| model.require(&format!("blk.0.{suffix}")).unwrap().bytes;
    let f32_weight = |suffix| {
        bytes(suffix)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect::<Vec<_>>()
    };
    let weights = gdn::Weights {
        qkvz: bytes("attn_qkv_gate.weight"),
        beta_alpha: bytes("ssm_beta_alpha.weight"),
        conv: &f32_weight("ssm_conv1d.weight"),
        dt_bias: &f32_weight("ssm_dt.bias"),
        a: &f32_weight("ssm_a"),
        norm: &f32_weight("ssm_norm.weight"),
        out: bytes("ssm_out.weight"),
    };
    let hc_weights = hc::Weights {
        gamma: &f32_weight("hc_attn_norm.weight"),
        down: bytes("hc_attn_down_inject.weight"),
        up: bytes("hc_attn_up.weight"),
        output_head: false,
    };
    let mut failures = Vec::new();
    for idx in [1, 9, 0] {
        let step = Step { dump: &dump, idx };
        let n = usize::try_from(dump.manifest.steps[idx as usize].n_tokens).unwrap();
        let mut report = Report::default();
        projections(&step, &weights, n, &mut report);
        local_ops(&step, &weights, n, &mut report);
        let history = step.read(30);
        let state = step.read(66);
        scan(&step, state.clone(), n, &mut report);
        let chained = weights.forward(&step.read(31), &history, &state, n).unwrap();
        // Prefill chains cross Q8_1 boundaries. Sub-ULP/few-ULP differences in the
        // preceding GPU reductions can move an activation into the adjacent bin.
        // Isolated steps still have the ordinary 1e-5 gate.
        report.add(
            "chained GDN mixer",
            &chained.output,
            &step.read(81),
            if n == 32 { Some(1e-4) } else { GATE },
        );
        let residual = step.read(5);
        let mut mixed = Vec::new();
        let mut inject = Vec::new();
        for x in residual.as_chunks::<{ hc::WIDE }>().0 {
            let mix = hc_weights.mix(x, n).unwrap();
            mixed.extend(f32_values(&mix.mixed));
            inject.push(mix.inject.unwrap());
        }
        let chained = weights.forward(&mixed, &history, &state, n).unwrap();
        let mut combined = Vec::new();
        for (t, inject) in inject.iter().enumerate() {
            combined.extend(hc::combine(
                col(&residual, hc::WIDE, t),
                &f32_values(&chained.output[t * hc::FEATURES..][..hc::FEATURES]),
                inject,
            ));
        }
        report.add(
            "chained HC + GDN + HC",
            &combined,
            &step.read(84),
            if n == 32 { Some(1.2e-4) } else { GATE },
        );
        failures.extend(report.print_and_check(&format!("n={n} step {idx}")));
    }

    let mut report = Report::default();
    for idx in 2..=8 {
        let prev = Step {
            dump: &dump,
            idx: idx - 1,
        };
        let step = Step { dump: &dump, idx };
        let state = prev.read(74);
        assert!(
            state
                .iter()
                .map(|v| v.to_bits())
                .eq(step.read(66).iter().map(|v| v.to_bits())),
            "step {idx}: persisted state"
        );
        scan(&step, state, 1, &mut report);
    }
    failures.extend(report.print_and_check("consecutive decode steps 1→8"));
    assert!(failures.is_empty(), "GDN error gates: {failures:#?}");
}
