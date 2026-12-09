//! CPU reference vs the llama.cpp Vulkan oracle for the full MoE FFN block (router, top-8 routing,
//! routed IQ4_XS/Q4_K experts, shared Q8_0 expert, gating) of all 40 layers, on real weights.
//!
//! Each sub-op is fed the oracle's own dumped inputs, so a failure points at exactly one op. The
//! printed table is the measured numeric floor between an f64 reference and the GPU (which
//! quantizes activations to q8_1 for quantized matvecs); it calibrates `PLAN.md` §5 tolerances.
//!
//! CPU-only, but needs `bench_results/engine/oracle/short` and `models/`:
//! `cargo test -p qx-oracle --test moe_vs_dump -- --ignored --nocapture`

use qx_gguf::MappedModel;
use qx_oracle::{Dump, TensorEntry};
use qx_ref::dequant::QType;
use qx_ref::ops;
use std::collections::BTreeMap;
use std::path::Path;

const N_EMBD: usize = 2048;
const N_FF: usize = 512;
const N_USED: usize = 8;

#[derive(Default)]
struct Stat {
    n: usize,
    worst_cos: f64,
    worst_nerr: f64,
    worst_at: String,
}

#[derive(Default)]
struct Report {
    rows: BTreeMap<String, Stat>,
    /// Batch size of the step being recorded (kernel paths differ for n = 1 and n > 1).
    n_tok: usize,
}

impl Report {
    /// Record `got` (reference) vs `want` (oracle): cosine and max-abs error normalised by max |want|.
    fn add(&mut self, op: &str, at: &str, got: &[f64], want: &[f32]) {
        let op = format!("n={} {op}", self.n_tok);
        assert_eq!(got.len(), want.len(), "{op} @ {at}: length");
        let (mut dot, mut ng, mut nw, mut maxd, mut maxw) = (0.0, 0.0, 0.0, 0.0f64, 0.0f64);
        for (&g, &w) in got.iter().zip(want) {
            let w = f64::from(w);
            dot += g * w;
            ng += g * g;
            nw += w * w;
            maxd = maxd.max((g - w).abs());
            maxw = maxw.max(w.abs());
        }
        let cos = if ng == 0.0 && nw == 0.0 {
            1.0
        } else {
            dot / (ng.sqrt() * nw.sqrt())
        };
        let nerr = if maxw == 0.0 { maxd } else { maxd / maxw };
        let s = self.rows.entry(op.clone()).or_insert(Stat {
            worst_cos: 1.0,
            ..Default::default()
        });
        s.n += 1;
        s.worst_cos = s.worst_cos.min(cos);
        if nerr >= s.worst_nerr {
            s.worst_nerr = nerr;
            s.worst_at = at.to_string();
        }
    }
}

/// A quantized weight matrix `ne = [k, m]` (m rows of k elements).
struct QMat<'w> {
    ty: QType,
    w: &'w [u8],
    k: usize,
    m: usize,
}

impl Report {
    /// Quantized matvec checked twice: with exact f32 activations, and with the q8_1 activation
    /// round trip that the Vulkan MMVQ path applies (`op [x q8_1]`). Whichever variant is closer
    /// to the oracle tells which kernel path the GPU took.
    fn qmatvec(&mut self, op: &str, at: &str, mat: &QMat<'_>, x: &[f32], want: &[f32]) {
        let exact = ops::matvec(mat.ty, mat.w, mat.k, mat.m, x).unwrap();
        self.add(op, at, &exact, want);
        let q8 = ops::matvec(mat.ty, mat.w, mat.k, mat.m, &ops::q8_1_roundtrip(x)).unwrap();
        self.add(&format!("{op} [x q8_1]"), at, &q8, want);
        let x16: Vec<f32> = x.iter().map(|&v| qx_ref::f16::from_f32(v).to_f32()).collect();
        let h = ops::matvec(mat.ty, mat.w, mat.k, mat.m, &x16).unwrap();
        self.add(&format!("{op} [x f16]"), at, &h, want);
    }
}

struct Step<'a> {
    dump: &'a Dump,
    step: u32,
}

impl<'a> Step<'a> {
    fn all(&self, name: &str) -> impl Iterator<Item = &'a TensorEntry> {
        let (step, name) = (self.step, name.to_string());
        self.dump
            .tensors()
            .iter()
            .filter(move |t| t.step == step && t.name == name)
    }

    fn entry(&self, name: &str) -> &'a TensorEntry {
        self.all(name)
            .last()
            .unwrap_or_else(|| panic!("{name} not in step {}", self.step))
    }

    fn f32(&self, name: &str) -> Vec<f32> {
        self.dump.read_f32(self.entry(name)).unwrap()
    }

    /// The last dumped `name` evaluated before `before` (e.g. the FFN-side `hc_mixed-il`).
    fn f32_before(&self, name: &str, before: &str) -> Vec<f32> {
        let limit = self.entry(before).seq;
        let e = self.all(name).filter(|t| t.seq < limit).last().unwrap();
        self.dump.read_f32(e).unwrap()
    }
}

fn qtype<'m>(m: &'m MappedModel, name: &str) -> (QType, qx_gguf::MappedTensor<'m>) {
    let t = m.require(name).unwrap();
    (
        QType::from_ggml_id(t.info.ty.id()).expect("type supported by qx-ref"),
        t,
    )
}

#[test]
#[ignore = "needs bench_results/engine/oracle/short and models/ (CPU only)"]
fn moe_block_matches_vulkan_oracle() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let dump = Dump::open(root.join("bench_results/engine/oracle/short")).unwrap();
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let mut rep = Report::default();
    let mut topk_total = 0usize;
    let mut topk_mismatch = Vec::new();

    for step_idx in [1u32, 9] {
        let n_tok = dump.manifest.steps[step_idx as usize].n_tokens as usize;
        rep.n_tok = n_tok;
        let s = Step {
            dump: &dump,
            step: step_idx,
        };
        for il in 0..40 {
            let l = |base: &str| format!("{base}-{il}");
            let w = |base: &str| format!("blk.{il}.{base}");
            let at = |t: usize| format!("step {step_idx} layer {il} tok {t}");

            let x = s.f32_before(&l("hc_mixed"), &l("ffn_moe_logits"));
            let logits = s.f32(&l("ffn_moe_logits"));
            let probs = s.f32(&l("ffn_moe_probs"));
            let topk = s.dump.read_i32(s.entry(&l("ffn_moe_topk"))).unwrap();
            let wnorm = s.f32(&l("ffn_moe_weights_norm"));
            let gate = s.f32(&l("ffn_moe_gate"));
            let up = s.f32(&l("ffn_moe_up"));
            let swiglu = s.f32(&l("ffn_moe_swiglu"));
            let down = s.f32(&l("ffn_moe_down"));
            let moe_out = s.f32(&l("ffn_moe_out"));
            let sh_gate = s.f32(&l("ffn_gate"));
            let sh_up = s.f32(&l("ffn_up"));
            let sh_swiglu = s.f32(&l("ffn_swiglu"));
            let sh_out = s.f32(&l("ffn_shexp"));
            let sh_g = s.f32(&l("shared_expert_gate"));
            let ffn_out = s.f32(&l("ffn_out"));

            let (rt, router) = qtype(&model, &w("ffn_gate_inp.weight"));
            let (gt, gate_exps) = qtype(&model, &w("ffn_gate_exps.weight"));
            let (ut, up_exps) = qtype(&model, &w("ffn_up_exps.weight"));
            let (dt, down_exps) = qtype(&model, &w("ffn_down_exps.weight"));
            let (sgt, sh_gate_w) = qtype(&model, &w("ffn_gate_shexp.weight"));
            let (sut, sh_up_w) = qtype(&model, &w("ffn_up_shexp.weight"));
            let (sdt, sh_down_w) = qtype(&model, &w("ffn_down_shexp.weight"));
            let (sgi, sh_inp) = qtype(&model, &w("ffn_gate_inp_shexp.weight"));

            for t in 0..n_tok {
                let xt = &x[t * N_EMBD..(t + 1) * N_EMBD];
                let at = at(t);
                // router
                let lg = ops::matvec(rt, router.bytes, N_EMBD, 256, xt).unwrap();
                rep.add("router logits (f32 W)", &at, &lg, &logits[t * 256..(t + 1) * 256]);
                let p = ops::softmax(&logits[t * 256..(t + 1) * 256]);
                rep.add("softmax probs", &at, &p, &probs[t * 256..(t + 1) * 256]);
                // routing from the oracle's probs
                let pt = &probs[t * 256..(t + 1) * 256];
                let ids: Vec<usize> = ops::argsort_desc(pt).into_iter().take(N_USED).collect();
                let oracle_ids: Vec<usize> = topk[t * N_USED..(t + 1) * N_USED]
                    .iter()
                    .map(|&v| usize::try_from(v).unwrap())
                    .collect();
                topk_total += 1;
                if ids != oracle_ids {
                    topk_mismatch.push(format!("{at}: ref {ids:?} oracle {oracle_ids:?}"));
                }
                let wsum = oracle_ids
                    .iter()
                    .map(|&i| f64::from(pt[i]))
                    .sum::<f64>()
                    .max(6.103515625e-5);
                let wn: Vec<f64> = oracle_ids.iter().map(|&i| f64::from(pt[i]) / wsum).collect();
                rep.add("weights_norm", &at, &wn, &wnorm[t * N_USED..(t + 1) * N_USED]);

                // routed experts (with the oracle's ids)
                let mut out = vec![0.0f64; N_EMBD];
                for (j, &id) in oracle_ids.iter().enumerate() {
                    let col = |v: &[f32], width: usize| {
                        v[(t * N_USED + j) * width..(t * N_USED + j + 1) * width].to_vec()
                    };
                    let gw = QMat {
                        ty: gt,
                        w: gate_exps.matrix(id).unwrap(),
                        k: N_EMBD,
                        m: N_FF,
                    };
                    rep.qmatvec("expert gate (iq4_xs)", &at, &gw, xt, &col(&gate, N_FF));
                    let uw = QMat {
                        ty: ut,
                        w: up_exps.matrix(id).unwrap(),
                        k: N_EMBD,
                        m: N_FF,
                    };
                    rep.qmatvec("expert up (iq4_xs)", &at, &uw, xt, &col(&up, N_FF));
                    let sw = ops::swiglu(&col(&gate, N_FF), &col(&up, N_FF));
                    rep.add("expert swiglu", &at, &sw, &col(&swiglu, N_FF));
                    let dw = QMat {
                        ty: dt,
                        w: down_exps.matrix(id).unwrap(),
                        k: N_FF,
                        m: N_EMBD,
                    };
                    rep.qmatvec(
                        "expert down (q4_K)",
                        &at,
                        &dw,
                        &col(&swiglu, N_FF),
                        &col(&down, N_EMBD),
                    );
                    let dd = col(&down, N_EMBD);
                    let wj = f64::from(wnorm[t * N_USED + j]);
                    for (o, &v) in out.iter_mut().zip(&dd) {
                        *o += f64::from(v) * wj;
                    }
                }
                rep.add(
                    "moe weighted sum",
                    &at,
                    &out,
                    &moe_out[t * N_EMBD..(t + 1) * N_EMBD],
                );

                // shared expert
                let tok = |v: &[f32], width: usize| v[t * width..(t + 1) * width].to_vec();
                let sgw = QMat {
                    ty: sgt,
                    w: sh_gate_w.bytes,
                    k: N_EMBD,
                    m: N_FF,
                };
                rep.qmatvec("shared gate (q8_0)", &at, &sgw, xt, &tok(&sh_gate, N_FF));
                let suw = QMat {
                    ty: sut,
                    w: sh_up_w.bytes,
                    k: N_EMBD,
                    m: N_FF,
                };
                rep.qmatvec("shared up (q8_0)", &at, &suw, xt, &tok(&sh_up, N_FF));
                let ssw = ops::swiglu(&tok(&sh_gate, N_FF), &tok(&sh_up, N_FF));
                rep.add("shared swiglu", &at, &ssw, &tok(&sh_swiglu, N_FF));
                let sdw = QMat {
                    ty: sdt,
                    w: sh_down_w.bytes,
                    k: N_FF,
                    m: N_EMBD,
                };
                rep.qmatvec(
                    "shared down (q8_0)",
                    &at,
                    &sdw,
                    &tok(&sh_swiglu, N_FF),
                    &tok(&sh_out, N_EMBD),
                );
                let gi = ops::matvec(sgi, sh_inp.bytes, N_EMBD, 1, xt).unwrap();
                rep.add("shared gate logit (f32 W)", &at, &gi, &sh_g[t..t + 1]);
                let sig = ops::sigmoid(f64::from(sh_g[t]));
                let fo: Vec<f64> = (0..N_EMBD)
                    .map(|i| f64::from(moe_out[t * N_EMBD + i]) + f64::from(sh_out[t * N_EMBD + i]) * sig)
                    .collect();
                rep.add(
                    "ffn_out = moe + sigmoid*shared",
                    &at,
                    &fo,
                    &ffn_out[t * N_EMBD..(t + 1) * N_EMBD],
                );
            }
        }
    }

    println!(
        "\n{:<32} {:>6} {:>14} {:>12}  worst at",
        "op (ref f64 vs Vulkan oracle)", "n", "worst cosine", "max nerr"
    );
    for (op, s) in &rep.rows {
        println!(
            "{op:<32} {:>6} {:>14.9} {:>12.3e}  {}",
            s.n, s.worst_cos, s.worst_nerr, s.worst_at
        );
    }
    println!(
        "top-8 routing: {} / {topk_total} token-layers identical",
        topk_total - topk_mismatch.len()
    );
    for m in topk_mismatch.iter().take(5) {
        println!("  {m}");
    }

    // Gates. Routing must agree exactly. Every op must match the oracle at f32 precision under at
    // least one model of the GPU kernel path (best variant per op):
    //   n = 1: k >= 2048 non-q8_0 quantized -> MMVQ (q8_1 activations); q8_0 or k < 2048 -> exact f32
    //   n > 1: every quantized type -> MMVQ (q8_1 activations)
    // Known residual: K-quant MMVQ (q4_K, n > 1) applies the block-min term with q8_1's
    // `s = f16(d * sum(q))` instead of the rounded values, leaving ~2e-3 normalised error.
    assert!(topk_mismatch.is_empty(), "top-8 expert ids differ");
    let mut best: BTreeMap<String, (f64, String)> = BTreeMap::new();
    for (op, s) in &rep.rows {
        let base = op.split(" [x ").next().unwrap_or(op).to_string();
        let e = best.entry(base).or_insert((f64::INFINITY, String::new()));
        if s.worst_nerr < e.0 {
            *e = (s.worst_nerr, op.clone());
        }
    }
    for (base, (nerr, variant)) in &best {
        let limit = if base.contains("(q4_K)") && !base.starts_with("n=1 ") {
            5e-3
        } else {
            1e-5
        };
        assert!(
            *nerr < limit,
            "{base}: best path model {variant} still off by {nerr:.3e} (limit {limit:e})"
        );
    }
}
