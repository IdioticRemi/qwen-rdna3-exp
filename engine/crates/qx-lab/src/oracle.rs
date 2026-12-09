//! CPU-only oracle and GGUF inspection commands (no GPU guard needed).

use anyhow::{Context, Result, bail};
use qx_gguf::{Model, Value};
use qx_oracle::{Dump, LOGITS, diff_hashes, metrics};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

const MIB: f64 = 1024.0 * 1024.0;

pub fn gguf_info(path: &str) -> Result<()> {
    let model = Model::open(path)?;
    let arch = model.architecture().unwrap_or("?");
    println!("{} shard(s), architecture {arch}", model.shards.len());
    for (k, v) in &model.shards[0].metadata {
        if k.starts_with(arch) || k.starts_with("general.") || k.starts_with("split.") {
            println!("  {k} = {}", v.summary());
        }
    }
    if let Some(Value::Array(tokens)) = model.get("tokenizer.ggml.tokens") {
        println!("  tokenizer.ggml.tokens = {} entries", tokens.len());
    }
    let mut by_type: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
    for (_, t) in model.tensors() {
        let e = by_type.entry(t.ty.name()).or_default();
        e.0 += 1;
        e.1 += t.nbytes;
    }
    println!("tensors by type:");
    for (ty, (n, bytes)) in by_type {
        println!("  {ty:>8}: {n:>5} tensors {:>10.1} MiB", bytes as f64 / MIB);
    }
    Ok(())
}

pub fn check(dir: &str, model: Option<&str>) -> Result<()> {
    let t0 = Instant::now();
    let dump = Dump::open(dir).with_context(|| format!("opening dump {dir}"))?;
    let m = &dump.manifest;
    let total: u64 = dump.tensors().iter().map(|t| t.nbytes).sum();
    println!(
        "case {} | llama {} | {} tokens | {} steps | {} tensors | {:.1} MiB | kv {}/{} | n_ctx {}",
        m.case,
        m.llama_commit,
        m.tokens.len(),
        m.steps.len(),
        m.tensors.len(),
        total as f64 / MIB,
        m.kv_type.k,
        m.kv_type.v,
        m.n_ctx
    );
    for s in &m.steps {
        let n = dump.tensors().iter().filter(|t| t.step == s.step).count();
        println!(
            "  step {:>2} {:<7} pos0 {:>6} n_tokens {:>6} outputs {:>2} tensors {:>6} argmax {:?}",
            s.step, s.kind, s.pos0, s.n_tokens, s.n_outputs, n, s.argmax
        );
    }
    println!("structure: ok");

    let bad = dump.verify_hashes()?;
    if !bad.is_empty() {
        bail!(
            "{} payload hash mismatch(es), first: {:?}",
            bad.len(),
            &bad[..bad.len().min(5)]
        );
    }
    println!("hashes: all {} payloads ok", m.tensors.len());

    let model_path = model.map(str::to_owned).unwrap_or_else(|| m.model.clone());
    if Path::new(&model_path).exists() {
        let model = Model::open(&model_path)?;
        let problems = dump.model_problems(&model);
        if !problems.is_empty() {
            bail!("model check failed:\n  {}", problems.join("\n  "));
        }
        println!("model: shapes/vocab/layers consistent with {model_path}");
    } else {
        println!("model: SKIPPED ({model_path} not found; pass --model)");
    }
    println!("ok in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

pub fn diff(a: &str, b: &str) -> Result<()> {
    let (da, db) = (Dump::open(a)?, Dump::open(b)?);
    if da.manifest.tokens != db.manifest.tokens {
        bail!("dumps consumed different token sequences; not the same case");
    }
    let d = diff_hashes(&da, &db)?;
    println!(
        "matched {} | set-equal (unordered TOP_K) {} | mismatched {} | unpaired {}",
        d.matched,
        d.set_equal,
        d.mismatched.len(),
        d.unpaired.len()
    );
    for u in d.unpaired.iter().take(10) {
        println!("  unpaired: {u}");
    }
    for (step, seq, name) in d.mismatched.iter().take(15) {
        let ta = da
            .tensors()
            .iter()
            .find(|t| (t.step, t.seq) == (*step, *seq))
            .expect("indexed");
        let tb = db
            .tensors()
            .iter()
            .find(|t| (t.step, t.seq) == (*step, *seq))
            .expect("indexed");
        let numeric = match (da.read_f32(ta), db.read_f32(tb)) {
            (Ok(x), Ok(y)) if x.len() == y.len() => {
                let (max_abs, max_rel) = metrics::max_errors(&x, &y, 1e-6);
                let mut s = format!(
                    "cos {:.9} max_abs {max_abs:.3e} max_rel {max_rel:.3e}",
                    metrics::cosine(&x, &y)
                );
                if name == LOGITS {
                    let st = metrics::compare_logits(&x, &y, usize::try_from(ta.ne[0])?);
                    s += &format!(
                        " | KL mean {:.3e} max {:.3e} top1 {:.3}",
                        st.mean_kl, st.max_kl, st.top1_agreement
                    );
                }
                s
            }
            _ => format!("{} (non-float payload)", ta.ty),
        };
        println!("  step {step:>2} seq {seq:>5} {name:<32} {:<14} {numeric}", ta.op);
    }
    if d.mismatched.is_empty() && d.unpaired.is_empty() {
        if d.set_equal == 0 {
            println!("REPRODUCIBLE: every payload is bit-identical");
        } else {
            println!(
                "REPRODUCIBLE: bit-identical except {} unordered TOP_K payloads with identical per-row sets",
                d.set_equal
            );
        }
        Ok(())
    } else {
        bail!("dumps differ")
    }
}

pub fn layer(dir: &str, step: u32, layer: u32) -> Result<()> {
    let dump = Dump::open(dir)?;
    println!("step {step}, layer {layer}:");
    println!("  {:>5}  {:<36} {:<16} {:<6} ne", "seq", "name", "op", "type");
    for t in dump
        .tensors()
        .iter()
        .filter(|t| t.step == step && t.layer() == Some(layer))
    {
        println!(
            "  {:>5}  {:<36} {:<16} {:<6} {:?}",
            t.seq, t.name, t.op, t.ty, t.ne
        );
    }
    Ok(())
}
