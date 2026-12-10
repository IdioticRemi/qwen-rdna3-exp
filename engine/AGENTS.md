# `engine/` — Agent Guide

Rust + Vulkan inference engine dedicated to **Qwen4-35B-A3B on the RX 7900 XTX (`gfx1100`)**.
The roadmap and gates are in [`PLAN.md`](PLAN.md). The repo-wide rules in `../AGENTS.md` still apply,
especially the single-GPU-process rule and the **never kill the user's `llama-server`** rule.

## Setup

- **Toolchain:** Rust 1.100.1 (`x86_64-pc-windows-gnullvm`), installed locally in `../tools/rust/` and linked with the repo's `llvm-mingw`.
- **Git Bash:** `source ../scripts/env.sh`.
- **cmd:** `..\scripts\env.cmd`.
- **PowerShell:** `. ..\scripts\env.ps1`.

Run every `cargo` command from `engine/`.

## Commands (the only workflow you need)

| Command | Use |
|---|---|
| `cargo xtask check` | Before every hand-off: fmt, clippy `-D warnings` on all targets, CPU unit tests |
| `cargo xtask test-gpu [-p pkg] [--test bin] [filter]` | GPU tests, one at a time, with Vulkan validation on (`--no-validation` to time without it). `--test <bin>` (defaults to `-p qx-model`) builds only that test target |
| `cargo xtask caps` | Live device caps and WDDM budget |
| `cargo xtask oracle check <case>` | Validate a dump in `bench_results/engine/oracle/<case>` (structure, every hash, shapes vs the GGUF) |
| `cargo xtask oracle diff <a> <b>` | Reproducibility / numeric diff of two dumps (KL + top-1 on logits) |
| `cargo xtask oracle layer <case> <step> <layer>` | Ordered name/op/type/ne table of one layer |

## Crates

| Crate | Role | `unsafe` |
|---|---|---|
| `qx-spirv` | SPIR-V reflection; the frozen `KernelMeta` contract | forbidden |
| `qx-kernels` | `shaders/*.comp` + `kernels.toml`; `build.rs` compiles, validates and generates typed modules | forbidden |
| `qx-vk` | The gfx1100-only Vulkan runtime: device, buffers, kernels, run/timestamps, GPU guard | **allowed, audited** |
| `qx-ref` | CPU reference implementations (f64) and `compare` | forbidden |
| `qx-gguf` | GGUF v3 reader (metadata, tensor tables, split models); validates every tensor size against file offsets | forbidden (mmap path later: allowed, audited) |
| `qx-oracle` | Reader, validator and metrics (KL, top-1, cosine) for `qx-oracle-v1` dumps; see `crates/qx-oracle/FORMAT.md` | forbidden |
| `qx-lab` | Lab CLI | forbidden |
| `xtask` | Workflow entry point | forbidden |

## Rules

1. **`unsafe` only in `qx-vk`** (and later `qx-gguf`).
   - Every block needs a `// SAFETY:` comment and holds exactly one unsafe operation. Clippy enforces both.
   - Do not widen the safety model in `qx-vk/src/lib.rs` without updating its docs.
2. **Adding a kernel:**
   - Add the `.comp` file to `shaders/` and an entry to `kernels.toml`.
   - Use the generated `qx_kernels::<name>::{META, Push, spec, binding}`.
   - Never hand-write push-constant structs or spec ids. The build asserts that they match the SPIR-V.
3. **Every kernel needs a `qx-ref` oracle test** (random inputs, seconds, no model needed) before it is used anywhere. Tolerances follow `PLAN.md` §5.
4. **GPU tests are `#[ignore]`d** and run only through `cargo xtask test-gpu`. They must call `assert_no_validation_errors()` at the end.
5. **GPU guard:**
   - `Gpu::new` refuses to run while any `llama-*` process is alive, or while another process holds `%TEMP%\qx-rdna3-gpu.lock`.
   - `scripts/vram_bench.py` honours the same lock.
   - Never bypass it.
6. **VRAM:** device-local allocations are checked against the `VK_EXT_memory_budget` budget minus a 512 MiB margin.
   - That budget is per-process: it does not subtract what DWM, browsers and games hold.
   - Above 4 GiB of own usage, `qx-vk` therefore also caps at `QX_VRAM_CEILING_MIB` (default 23,600) minus the other processes' dedicated usage. That usage is measured once via the PDH counter `GPU Adapter Memory\Dedicated Usage`, in `qx_vk::vram`.
7. **Buffer limits (measured):**
   - `maxBufferSize` is **2 GiB** and `maxStorageBufferRange` is 4 GiB - 1 MiB.
   - Model weights (about 20 GiB) must be split across many buffers.
   - `Buffer::new` rejects oversize or over-budget requests before calling Vulkan.
8. **`glslc` spec-constant aliasing:**
   - `local_size_x_id = N` plus `constant_id = N ... = V` emits two `SpecId N` constants. The workgroup one defaults to **1**.
   - `qx-kernels/build.rs` rewrites that default to `V` (and fails on conflicts), so pipelines without overrides still get the declared size.
9. **Shader compile facts:** `glslc -O` strips all `OpName`/`OpMemberName`. Reflection uses an unoptimized twin build for names and cross-checks its layout against the shipped `-O` binary.
10. **FP16 float controls:** like the fork's `ggml_vk_create_pipeline_func`, the build inserts `RoundingModeRTE 16` + `DenormPreserve 16` (and `SPV_KHR_float_controls`) into every shipped module (`qx_spirv::patch`). `qx-vk` requires `shaderRoundingModeRTEFloat16` + `shaderDenormPreserveFloat16` (both true on gfx1100). This changes f16 conversion/arithmetic rounding: RGA numbers must come from the shipped `SPV_PATH`.

## Phase status

- **Phase 0 (toolchain + skeleton): PASSED 2026-12-09.**
  - `cargo xtask check` is green.
  - `cargo xtask test-gpu`: 7/7 tests pass with validation on.
    - Coopmat GEMM 128x96x512 matches `qx-ref` in Wave32 and Wave64 (max_abs 6.5e-5).
    - `vec_add` streaming runs at **808 GB/s** (84% of the 960 GB/s peak). This is the practical bandwidth ceiling to compare kernels against.
- **Phase 1 (oracle): PASSED 2026-12-09.**
  - Patch `0029` (`llama-dump-tensors`, fork `e1fd0b0`). Dumps were produced from `901320e` + that tool (recorded as `901320e+dirty`; the tool does not change inference).
  - `short`: 52 tokens, `p32,d8,b4,b8`, full dump of 60,313 tensors (8.6 GB). Bit-identical across runs.
  - `needle`: 53,333 tokens, `p53325,d4,b4`, layers 0/3/39 + indexer (2,090 tensors, 3.7 GB). Bit-identical except 47 `TOP_K` payloads: the radix shader assigns slots with `atomicAdd`, so row order varies while per-row sets are identical, and `TOP_K_CELLS` is bit-identical.
  - Rule: `TOP_K` payloads are compared as per-row sets (`qx_oracle::is_unordered_op`). Never require ordered top-k from the engine.
  - Per-layer tensor tables for one GDN and one QSA decode layer: `bench_results/engine/oracle/decode-layer-tensors.md`.
- **Model facts (from GGUF):**
  - `n_embd` 2048 with 4 hyper-connection streams; 41 blocks (40 + MTP `blk.40`); QSA every 4th layer (3, 7, ..., 39).
  - Indexer: 4 heads x 128, top-2048. 256 experts, top-8, expert FFN 512, shared FFN 512.
  - PLE injected only at layer 1 (trigram, 16 hashed heads).
  - Weight types: `iq4_xs` 10.9 GiB, `q4_K` 5.8 GiB, `q5_K` 1.4 GiB, `q8_0` 0.8 GiB, `q6_K` 0.5 GiB, plus bf16/f32.
- **Phase 2 CPU half (in progress, 2026-12-09):**
  - `qx-ref::dequant` is bit-exact against ggml's CPU `to_float` for f32, f16, bf16, q4_0, q8_0, q4_K, q5_K, q6_K, iq4_nl and iq4_xs (282K values from real model rows, 0 mismatches; harness `tools/ggml-dequant-ref`, Sol).
  - `qx-gguf::MappedModel` gives zero-copy mmap of every shard (one audited `unsafe`, write-denying share lock, verified on the real model).
  - `qx-ref::ops` plus `crates/qx-oracle/tests/moe_vs_dump.rs` check the whole MoE FFN block (router, softmax, top-8, routed IQ4_XS/Q4_K experts, shared Q8_0 expert, gating) on real weights against the `short` dump: all 40 layers, `n = 1` and `n = 4`. Top-8 routing matches on 200/200 token-layers.
- **Numerics rule: llama.cpp's Vulkan matvec path decides the rounding** (`ggml_vk_should_use_mmvq`):
  - `n = 1`, `k >= 2048`, type not `q8_0` (e.g. routed IQ4_XS gate/up): **MMVQ**. Activations are rounded to **q8_1** (32-blocks, `d = amax/127` stored as f16).
  - `n = 1` with `q8_0` or `k < 2048` (shared expert, q4_K down): **dequant matvec** with exact f32 activations.
  - `n = 2..8` (verify batches): **MMVQ** for most types, with two exceptions measured on the oracle:
    - `q6_K` never uses MMVQ on AMD (HC `up`, `output.weight`) and stays exact f32.
    - The RDNA 3 special case `q8_0`, `m = 260`, `n = 2`, `k = 8192` (two-column HC down) stays f32.
  - Prefill (wide `n`, e.g. 32): **MMQ** (q8_1 tiles) for quantized weights, including q6_K. The output-head HC down/up sees only the selected output rows, so it may fall back to the f32 matvec.
  - K-quant MMVQ/MMQ applies the block-min term with q8_1's independently rounded f16 block sum. Modelling this brings GDN `q5_K` QKVZ from 5.7e-4 to 9e-8.
  - BF16 weights (PLE key/value, indexer): f32 activations at n = 1..8, BF16 activations in prefill.
  - The PLE depthwise conv runs through an f16 matmul in batches: taps are rounded to f16 and accumulated in f16 for n > 1.
  - Modelling the right path reproduces the oracle to ~1e-7 normalised error. Using the wrong path shows ~1e-2 (cos ~0.99996), which is *not* a bug.
  - Known residual: K-quant MMVQ (q4_K, n > 1) is ~2e-3 off, because it applies the block-min term via q8_1's `s = f16(d * sum(q))`.
  - Measured references: `crates/qx-oracle/tests/{moe,hc,gdn,ple}_vs_dump.rs` (Phase 2c by Sol). Every op is within ~1e-7 at n = 1/4 under the right path model; prefill chains reach 1e-4 because q8_1 re-quantization amplifies one-code differences.
  - Engine choice to make in Phase 3: either replicate this path selection for bit-closeness, or use exact f32 activations everywhere (more accurate, ~1e-2 per-op deviation) and judge only by end-to-end KL/PPL (`PLAN.md` §5).
- **Phase 2 CPU half: COMPLETE (2026-12-09).** Every op of a forward pass has an f64 reference in `qx-ref` (`ops`, `hc`, `gdn`, `ple`, `qsa`), checked against the Vulkan oracle on real weights by `crates/qx-oracle/tests/{moe,hc,gdn,ple,qsa,head}_vs_dump.rs` (`cargo test --release -p qx-oracle -- --ignored`, CPU only, about 70 s).
  - Single ops are within ~1e-7 under the right kernel-path model. KV and pooled-key `SET_ROWS` q8_0 payloads are byte-exact (440/440). Top-k sets match 454/454 with no cutoff ties.
  - `TOP_K_MASK` / `TOP_K_CELLS` are exact; needle indexer scores 7e-8; output logits KL ~1e-13 with top-1 14/14.
  - Documented residual: `FLASH_ATTN_EXT` (CM1) is ~8e-4 normalised error, cosine > 0.99999999. Scaled Q, K/V, exp and pairwise P x V products are rounded to f16 in the kernel, and the reference models P x V only approximately.
  - Needle `attn_output-3/39` is not independently reproducible: that dump lacks the main Q/K/V and gate inputs. Fix this when dumps are regenerated with patch 0030 (needs a GPU run, ask the user).
  - More kernel numerics (Sol, Phase 2d):
    - The scalar indexer rounds products and sums to f16; CM1 rounds Q/K to f16 and accumulates in f32.
    - RDNA 3 q8_0 cache quantization has its own midpoint rounding.
    - Vulkan RoPE uses `pow` per phase, not the CPU recurrence.
- **GPU courtesy:** the user games on this PC. Never load the full model (any `llama-*` run or engine model load) without asking first.
- **Phase 2 GPU half: PASSED 2026-12-10** (ports `f86ffc9`, Sol; timing benchmark: Sol + Gemini).
  - 102 fork shader files ported verbatim (`qx-kernels/shaders/{matvec,hc_gdn,qsa}`) with typed wrappers in `qx-model::ops`. Every unfused kernel reproduces the oracle bit-exactly (needs the FP16 float controls, rule 10); fused production kernels are within 3.5e-7 normalised. 0 spills on all timed n = 1 pipelines.
  - Timing (`tests/layer_timing_gpu.rs`, write-up `bench_results/engine/phase2_timing.md`): fork-style per-node `ALL_COMMANDS` timestamps in one submit, 200 ms warm-up, weights cycled over 4 layers per kind, vs the fork perf log graphs 2-65. GDN layer **125.0 vs 137.0 µs** (-8.7%), QSA **213.3 vs 240.0** (-11.1%), PLE 111.1 vs 145.3, head 478.5 vs 500.8; extrapolated **6.47 vs 7.15 ms/token**. No layer kind is slower than the fork. Engine-faster deltas partly reflect warmer cache in the 8-layer replay; Phase 3 confirms on 40 layers.
  - Small ops over +5% (all < 1.2 µs absolute: GDN conv+SiLU, GDN gated norm, QSA Q/K norm, Q FWHT, keep-mask fill) are attributed to bindings/barrier context; revisit only if Phase 3 shows them.
  - Measurement rule: never time an op alone in its own submit on a cold GPU. That shows a ~4 µs floor (cold single dispatch 7.0 µs; warm fork-style interval 0.68 µs).
  - Open: `qx-ref` `quantize_q8_1` rounds ties away from zero, the GPU's `round()` is ties-to-even; some N = 8 matvec variants have 272-656 B scratch (check against the fork's build); PLE `IM2COL` uses descriptors where the fork uses BDA.
- **Phase 3a (2026-12-10): REVIEW.** Full 40-layer n = 1 token recorded once and replayed (`qx-vk` `Gpu::record`/`replay`, `qx-model::decode`, `tests/token_replay_gpu.rs`; write-up `docs/phase3a.md`). 200 replays, peak 18.75 GiB VRAM.
  - Faithful kernels: **6.498 ms/token GPU, 151.1 tok/s wall** (fork 154.7): replay alone buys nothing at n = 1. With the opt fusions (CM1 attention): **5.780 ms, 169.5 tok/s**; with scalar opt attention 5.684 ms (short context only).
  - Parity vs the unfused short oracle (state seeded from the prefill checkpoint, steps 1-8): top-1 8/8 in all modes, but mean logits KL ~8e-4 to 1.5e-3 vs the 1e-5 target; step 4 flips router top-8 sets (worst layer cosine 0.984 faithful). The faithful path uses the fork's *fused production* kernels while the oracle is unfused, so the gate needs calibrating against the fork's own fused-vs-unfused KL before it can be judged.
- **Next:** decide Phase 3b (find ~0.8 ms more) vs the plan's STOP branch (port the winning fusions back into the fork).
