---
name: kernel-opt-loop
description: Closed-loop AutoKernel/AKO-style Vulkan compute shader optimization workflow using GGML_VK_PERF_LOGGER=1, parse_vk_perf.py, rga_analyze.py, verify_parity.py, and shader_gate.py with structured logging to bench_results/shader_experiments.jsonl.
---

# Closed-Loop Vulkan Kernel Optimization Workflow

Follow this disciplined **Profile -> Hypothesize -> Edit -> ISA Diff -> Parity -> Benchmark -> Keep/Revert** loop for every shader change in `qwen-rdna3-exp`. Never merge blind edits or skip parity verification.

## Golden Rules

1. **Never modify `bin-stock/`** — it is the immutable correctness & performance reference.
2. **One hypothesis per iteration** — keep diffs minimal so every tok/s or ISA delta has a single clear cause.
3. **Disable overlay layers** — all `scripts/*.py` wrappers disable Steam/EOS Vulkan layers automatically; if invoking `llama-*` directly, dot-source `. .\scripts\env.ps1` first.
4. **Always log every experiment** — `scripts/shader_gate.py` appends structured results to `bench_results/shader_experiments.jsonl` so subsequent iterations never repeat failed ideas.
5. **Respect a live `llama-server.exe`** — the user frequently runs `llama-server.exe` on this desktop for OpenCode. Check `Get-Process llama-server -ErrorAction SilentlyContinue` before profiling or benchmarking; never silently kill it or benchmark on top of it (exceeding `~23.1 GiB` Windows WDDM usable VRAM causes silent PCIe spill and invalidates timings).

## Step-by-Step Optimization Loop

### Step 1: Profile to Pick the Real Bottleneck
Run a profiled workload with `GGML_VK_PERF_LOGGER=1` and rank ops using `scripts/parse_vk_perf.py`:

```powershell
python scripts/vram_bench.py --perf-log -- llama.cpp/build/bin/llama-bench.exe `
  -m models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  -ngl 999 -fa 1 -lzm off -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q4_0 -ub 512 -p 512 -n 64 -r 1 `
  > bench_results/perf_current.log
python scripts/parse_vk_perf.py bench_results/perf_current.log 25
```

Target only kernels representing a meaningful share (`>= 5%`) of total GPU time.

### Step 2: Capture Baseline ISA & Hardware Limits
Check hardware limits (`scripts/vk_hw_caps.py`) and snapshot the target shader's current `gfx1100` ISA/occupancy before editing:

```powershell
# Inspect specialization constants first!
python scripts/rga_analyze.py <shader_spv_variant> --list-spec

# Save baseline RGA metrics JSON (pass realistic --spec values!)
python scripts/rga_analyze.py <shader_spv_variant> --spec 0=32 --spec 1=2 --spec 2=1 --livereg --json-out bench_results/rga_baseline.json
```

Formulate a concrete, falsifiable hypothesis tied to the ISA/profile evidence (e.g., *"Cutting VGPRs from 102 -> <=96 raises Wave32 occupancy from 12 to 16 waves/SIMD"* or *"Replacing LDS LUT loads with ALU unpack removes 120 `ds_load` ops and `lgkmcnt` stalls"*).

### Step 3: Edit the Shader(s)
Make a focused edit in `llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/*.comp` (or `.glsl` / `ggml-vulkan.cpp` dispatch). Keep the change cleanly revertible via `git -C llama.cpp checkout -- <files>`.

### Step 4: Run the Single-Command Optimization Gate (`shader_gate.py`)
`scripts/shader_gate.py` chains all five stages automatically:
1. Incremental CMake/Ninja rebuild in `llama.cpp/build` (never touching `bin-stock/`),
2. `scripts/rga_analyze.py` on changed shader(s) (with optional `--rga-baseline` diff & `--rga-spec`),
3. `scripts/verify_parity.py` against `bin-stock/` (perplexity `<= 0.5%` delta + deterministic greedy decode; add `--parity-mtp` / `--parity-sparse` for attention/MTP/MoE changes),
4. `llama-bench` (`pp512` & `tg128`) + `GGML_VK_PERF_LOGGER=1` parsed via `scripts/parse_vk_perf.py`,
5. Appends full JSON record + `KEEP` / `REVERT` / `INVESTIGATE` recommendation to `bench_results/shader_experiments.jsonl`.

```powershell
python scripts/shader_gate.py `
  --name iq4xs_hoist_scale `
  --hypothesis "Hoist subblock scale & avoid LDS LUT to cut ds_load stalls" `
  --shaders mul_mat_vec_iq4_xs_f16_f32 `
  --rga-spec 0=32 --rga-spec 1=2 --rga-spec 2=1 `
  --rga-baseline bench_results/rga_baseline.json
```

For fast inner-loop ISA iteration before running the full benchmark, you can run `rga_analyze.py` directly on the `.comp` file with `--diff bench_results/rga_baseline.json` (takes ~1 second), and only invoke `shader_gate.py` once the ISA looks cleaner!

### Step 5: Decide — Keep or Revert
Evaluate against strict acceptance criteria:
- **KEEP** only if:
  - Build succeeds cleanly,
  - `verify_parity.py` passes (PPL relative delta `<= 0.5%`, greedy decode matches or verified benign FP rounding, and `--parity-mtp` / `--parity-sparse` pass when applicable),
  - No new register spills (`VGPR_SPILLS=0`, `SCRATCH_MEM=0`) unless end-to-end throughput clearly improves,
  - End-to-end `tg` or `pp` tok/s improves by `>= +0.5%` without regressing the other metric by `> 1.5%`.
- **REVERT** immediately if parity fails, ISA spills regress without speedup, or tok/s is flat/regressed:
  ```powershell
  git -C llama.cpp checkout -- ggml/src/ggml-vulkan/
  ```
- **VRAM check (when changing staging buffers, descriptors, or KV/cache kernels):** Verify no unexpected WDDM Dedicated/Shared VRAM spike with `scripts/vram_bench.py` (Windows usable ceiling is `~23.1 GiB`; leave `~2.5–3.1 GiB` for the user's desktop apps).

### Step 6: Review Experiment History Before Next Hypothesis
Inspect `bench_results/shader_experiments.jsonl` to see prior attempts, baselines, and RGA deltas before designing the next iteration.
