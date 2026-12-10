//! Full-model Phase 3a correctness and timing. Run only through cargo xtask test-gpu.

use anyhow::{Context, Result, ensure};
use qx_gguf::MappedModel;
use qx_model::decode::{CONTEXT, MixerState, TokenMode, TokenPlan, WIDE};
use qx_oracle::{Dump, TensorEntry, metrics};
use qx_vk::{Gpu, GpuOptions, validation_error_count, vram};
use std::path::Path;

const MODES: [TokenMode; 3] = [TokenMode::Faithful, TokenMode::OptCm1, TokenMode::OptScalar];
const PROMPT: u32 = 32;
const WARM: u32 = 24;
const REPLAYS: u32 = 200;
const MIB: f64 = 1048576.0;

fn assert_no_validation_errors() {
    let count = validation_error_count();
    println!("validation_errors\t{count}");
    assert_eq!(count, 0);
}

fn fixture() -> Result<(Dump, MappedModel, MappedModel, Gpu)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let dump = Dump::open(root.join("bench_results/engine/oracle/short"))?;
    let model = MappedModel::open(root.join(&dump.manifest.model))?;
    let engram = dump
        .manifest
        .args
        .windows(2)
        .find(|a| a[0] == "--ple")
        .context("oracle has no Q8_0 PLE override")?;
    let engram = MappedModel::open(root.join(&engram[1]))?;
    ensure!(
        dump.manifest.steps[0].n_tokens == PROMPT,
        "expected the 32-token prompt"
    );
    let gpu = Gpu::new(GpuOptions {
        vram_margin_mib: 1024,
        ..GpuOptions::default()
    })?;
    let status = gpu.vram();
    println!(
        "preflight\trequest_mib={}\text_budget_mib={}\text_usage_mib={}\twddm_ceiling_mib={}\tdesktop_mib={:?}",
        TokenPlan::required_vram(&model).div_ceil(1 << 20),
        status.budget >> 20,
        status.usage >> 20,
        vram::wddm_ceiling() >> 20,
        vram::system_dedicated_usage().map(|n| n >> 20)
    );
    Ok((dump, model, engram, gpu))
}

fn entry<'a>(
    dump: &'a Dump,
    step: u32,
    name: &str,
    select: impl Fn(&TensorEntry) -> bool,
) -> Result<&'a TensorEntry> {
    let mut matches = dump.find(step, name).filter(|e| select(e));
    let tensor = matches
        .next()
        .with_context(|| format!("missing step {step} {name}"))?;
    ensure!(matches.next().is_none(), "ambiguous step {step} {name}");
    dump.entry(step, tensor.seq)
        .context("could not resolve tensor entry")
}

fn checkpoint(plan: &mut TokenPlan<'_>, gpu: &mut Gpu, dump: &Dump) -> Result<[Option<u32>; 2]> {
    // The state entering step 1 includes the fork's actual prefill rounding. Its
    // conv snapshots precede any n=1 writes. Read caches at the end of prefill.
    let conv = |id, taps| -> Result<_> {
        Ok(dump.read_f32(entry(dump, 1, &format!("conv_state_at-{id}"), |e| {
            e.ne[0] == taps
        })?)?)
    };
    plan.restore_ple(gpu, &conv(1, 9)?)?;
    for id in 0..40 {
        if id % 4 == 3 {
            let cache = |stem: &str| -> Result<_> {
                let t = entry(dump, 0, &format!("cache_{stem}_l{id} (view)"), |e| {
                    e.op == "SET_ROWS"
                })?;
                Ok(dump.read_raw(t)?)
            };
            let mut k = cache("k")?;
            let mut v = cache("v")?;
            let mut index = cache("idx_k")?;
            let pool = dump.read_raw(entry(
                dump,
                0,
                &format!("cache_idx_k_l{id} (view) (view)"),
                |e| e.op == "SET_ROWS",
            )?)?;
            let half_row = 4 * 34;
            // The raw cache callback precedes the pool write. The pool view payload
            // packs its half-rows contiguously, so interleave the finished pools.
            for pos in (3..PROMPT as usize).step_by(4) {
                let dst = (pos * 2 + 1) * half_row;
                let src = pos * half_row;
                index[dst..dst + half_row].copy_from_slice(&pool[src..src + half_row]);
            }
            // The model capacities differ. Retain the valid prompt prefix and
            // initialize all padded and dummy rows to zero.
            for (bytes, blocks) in [(&mut k, 16), (&mut v, 16), (&mut index, 8)] {
                bytes.truncate(PROMPT as usize * blocks * 34);
                bytes.resize(CONTEXT as usize * blocks * 34, 0);
            }
            plan.restore_mixer(
                gpu,
                id,
                PROMPT,
                MixerState::Qsa {
                    index: &index,
                    k: &k,
                    v: &v,
                },
            )?;
        } else {
            let history = conv(id, 3)?;
            let state = dump.read_f32(entry(dump, 1, &format!("state_predelta-{id}"), |_| true)?)?;
            plan.restore_mixer(
                gpu,
                id,
                PROMPT,
                MixerState::Gdn {
                    history: &history,
                    state: &state,
                },
            )?;
        }
    }
    Ok([
        Some(dump.manifest.tokens[PROMPT as usize - 1].try_into()?),
        Some(dump.manifest.tokens[PROMPT as usize - 2].try_into()?),
    ])
}

#[test]
#[ignore = "requires full model residency, budget clearance and cargo xtask test-gpu"]
fn token_parity() -> Result<()> {
    let (dump, model, engram, mut gpu) = fixture()?;
    let mut plan = TokenPlan::load(&mut gpu, &model, &engram)?;
    println!("resident_mib\t{:.2}", gpu.vram().usage as f64 / MIB);
    let mut all_pass = true;
    let mut peak = gpu.vram().usage;
    for mode in MODES {
        let prev = checkpoint(&mut plan, &mut gpu, &dump)?;
        let mut replay = plan.record(&gpu, mode, true, PROMPT, prev)?;
        let mut sum_kl = 0.0;
        for step in 1..=8 {
            let sample = &dump.manifest.steps[step as usize];
            let pos = sample.token_range[0] as usize;
            let info = replay.step(&mut gpu, dump.manifest.tokens[pos].try_into()?)?;
            peak = peak.max(gpu.vram().usage);
            let mut hidden = vec![0.0; WIDE as usize];
            let mut worst = (1.0, 0);
            let mut exact_ids = 0;
            let mut exact_sets = 0;
            for layer in 0..40 {
                let mut ids = [0; 8];
                replay.layer(layer, &mut hidden, &mut ids)?;
                let want = dump.read_f32(entry(&dump, step, &format!("l_last-{layer}"), |_| true)?)?;
                let expected_ids =
                    dump.read_i32(entry(&dump, step, &format!("ffn_moe_topk-{layer}"), |_| true)?)?;
                ensure!(
                    hidden.iter().all(|v| v.is_finite()),
                    "nonfinite layer {layer}, step {step}, {mode:?}"
                );
                let cos = metrics::cosine(&hidden, &want);
                let ids_match = ids == expected_ids.as_slice();
                let mut sorted = expected_ids.clone();
                sorted.sort_unstable();
                let ordered_ids = ids;
                ids.sort_unstable();
                let sets_match = ids == sorted.as_slice();
                exact_ids += u32::from(ids_match);
                exact_sets += u32::from(sets_match);
                if cos < worst.0 {
                    worst = (cos, layer);
                }
                println!("layer\t{mode:?}\t{step}\t{layer}\t{cos:.11}\t{ids_match}\t{sets_match}");
                if !sets_match {
                    println!(
                        "route_difference\t{mode:?}\t{step}\t{layer}\t{ordered_ids:?}\t{expected_ids:?}"
                    );
                }
            }
            let got = replay.logits(&mut gpu)?;
            let want = dump.read_f32(entry(&dump, step, "result_output", |_| true)?)?;
            ensure!(
                got.iter().all(|v| v.is_finite()),
                "nonfinite logits, step {step}, {mode:?}"
            );
            let kl = metrics::kl_divergence(&want, &got);
            let expected = metrics::argmax(&want);
            let top1 = expected == info.argmax as usize;
            assert_eq!(metrics::argmax(&got), info.argmax as usize, "GPU argmax");
            sum_kl += kl;
            all_pass &= worst.0 >= 0.99999 && exact_sets == 40 && top1;
            println!(
                "parity\t{mode:?}\t{step}\t{:.11}\t{}\t{exact_ids}/40\t{exact_sets}/40\t{kl:.9e}\t{}\t{expected}\t{top1}",
                worst.0, worst.1, info.argmax
            );
        }
        let mean = sum_kl / 8.0;
        all_pass &= mean <= 1e-5;
        println!("mean_kl\t{mode:?}\t{mean:.9e}");
    }
    println!("parity_peak_mib\t{:.2}", peak as f64 / MIB);
    drop(plan);
    drop(gpu);
    assert_no_validation_errors();
    ensure!(all_pass, "short decode parity missed the Phase 3 thresholds");
    Ok(())
}

#[test]
#[ignore = "requires full model residency, budget clearance and cargo xtask test-gpu"]
fn token_timing() -> Result<()> {
    let (dump, model, engram, mut gpu) = fixture()?;
    let mut plan = TokenPlan::load(&mut gpu, &model, &engram)?;
    let mut peak = gpu.vram().usage;
    // Generate the common continuation and touch its mapped Engram rows before
    // every measured mode. That keeps first-touch SSD page faults out of the A/B.
    let mut sequence = Vec::new();
    let mut first_pass_wall = 0.0;
    {
        let previous = checkpoint(&mut plan, &mut gpu, &dump)?;
        let mut replay = plan.record(&gpu, TokenMode::Faithful, false, PROMPT, previous)?;
        let mut next = 0;
        for i in 0..WARM + REPLAYS {
            let token = if i < 8 {
                dump.manifest.tokens[(PROMPT + i) as usize].try_into()?
            } else {
                next
            };
            let info = replay.step(&mut gpu, token)?;
            sequence.push(token);
            next = info.argmax;
            if i >= WARM {
                first_pass_wall += info.wall.as_secs_f64();
            }
        }
    }
    println!("seed_wall_tok_s\t{:.3}", f64::from(REPLAYS) / first_pass_wall);
    for mode in MODES {
        let previous = checkpoint(&mut plan, &mut gpu, &dump)?;
        let mut replay = plan.record(&gpu, mode, false, PROMPT, previous)?;
        let mut samples = Vec::new();
        for (i, &token) in sequence.iter().enumerate() {
            let info = replay.step(&mut gpu, token)?;
            let usage = gpu.vram().usage;
            peak = peak.max(usage);
            if i >= WARM as usize {
                let ms = info
                    .report
                    .span_ns("begin", "end")
                    .context("missing endpoint timestamps")?
                    / 1e6;
                samples.push((ms, info.wall.as_secs_f64(), usage));
            }
        }
        let desktop = vram::system_dedicated_usage();
        let mut times = Vec::new();
        let mut wall = 0.0;
        let mut mode_peak = 0;
        for (i, (ms, elapsed, usage)) in samples.into_iter().enumerate() {
            println!(
                "sample\t{mode:?}\t{}\t{ms:.6}\t{:.6}\t{:.2}",
                i + (PROMPT + WARM) as usize,
                1000.0 * elapsed,
                usage as f64 / MIB
            );
            times.push(ms);
            wall += elapsed;
            mode_peak = mode_peak.max(usage);
        }
        times.sort_by(f64::total_cmp);
        let median = f64::midpoint(times[99], times[100]);
        let mean = times.iter().sum::<f64>() / f64::from(REPLAYS);
        let tok_s = f64::from(REPLAYS) / wall;
        let gate = if median <= 5.0 {
            "GO"
        } else if median <= 5.8 {
            "REVIEW"
        } else {
            "STOP"
        };
        println!(
            "timing\t{mode:?}\t{median:.5}\t{mean:.5}\t{tok_s:.3}\t{:.2}\t{desktop:?}\t{gate}",
            mode_peak as f64 / MIB
        );
    }
    println!("timing_peak_mib\t{:.2}", peak as f64 / MIB);
    drop(plan);
    drop(gpu);
    assert_no_validation_errors();
    Ok(())
}
