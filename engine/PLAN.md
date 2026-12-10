# `engine/` — Dedicated Qwen4-35B-A3B × RX 7900 XTX Inference Engine (Rust)

Status: **Phases 0-1 passed (2026-12-09), Phase 2 passed (2026-12-10)**; see `AGENTS.md` § Phase status for measured results.
Scope: one model family (`Qwen4-35B-A3B`, `UD-IQ4_XS` + `Q8_0` Engram PLE), one GPU (`gfx1100`), one OS (Windows 11 WDDM).
The existing `llama.cpp/` fork, `patches/`, and launchers stay untouched and remain the **production server and the reference oracle** until the engine beats them on every gate.

---

## 1. Goals and non-goals

**Goals**
- Close the gap to the hardware ceilings estimated on 2026-12-09:
  - n=1 decode: ~307 tok/s byte floor vs 154.7 today.
  - MTP-3: ~650 tok/s vs ~215 today.
  - N=8 verify: ~1,390 tok/s vs 568 today.

  We get there by using things a generic engine can't:
  - fixed shapes
  - command buffers recorded once and replayed
  - whole-layer fusion
  - a speculative loop that stays on the GPU end to end
  - n=2..8 verify treated as a first-class shape
- Make agent iteration fast and bugs easy to catch:
  - kernel tests that run in seconds without loading the model
  - typed host/shader interfaces that fail at build time
  - one command per workflow step
- Same intelligence: identical weights, KV precision, PLE, and sampling semantics. Parity is defined numerically in §5.

**Non-goals (for now)**
- Any other model, GPU vendor, or OS. The engine refuses to start on anything except `gfx1100`.
- Rewriting kernels from scratch on day one. We port the fork's GLSL first, then improve it.
- Replacing `llama-server` before the engine has passed the go/no-go gate (§4, Phase 3).

---

## 2. Language and stack decisions

| Layer | Choice | Why |
|---|---|---|
| Host code | **Rust** (stable), `#![forbid(unsafe_code)]` in every crate except `qx-vk` and `qx-gguf` (mmap) | Agents can lean on the compiler. Unsafe code is confined to two small crates with documented invariants. |
| Vulkan bindings | **`ash`** (raw, thin) | We need `VK_KHR_cooperative_matrix`, `VK_EXT_subgroup_size_control`, `maintenance9`, timeline semaphores, and pipeline-cache control. Higher-level wrappers hide or lag these. |
| GPU memory | Hand-rolled arena allocator in `qx-vk` | The memory layout is static and known at load time. That gives an exact VRAM budget before launch and no general-purpose allocator to debug. |
| Kernels | **GLSL → SPIR-V via `glslc`** (already in `tools/VulkanSDK/Bin`) | Reuses the fork's ~187 shaders and our custom ones, plus the existing `rga_analyze.py` / RGA workflow. Rust-GPU lacks cooperative matrix and fine control. |
| Host/shader interface checks | `build.rs` reflects SPIR-V (`rspirv`/`spirq`) and asserts that the push-constant, binding, and spec-constant layouts match the `#[repr(C)] bytemuck::Pod` Rust structs | Catches the most common agent bug, a silent layout mismatch, at compile time. |
| Toolchain | `rustup` installed **locally under `tools/rust/`** (`RUSTUP_HOME`/`CARGO_HOME`, gitignored like the other tools). Target `x86_64-pc-windows-gnullvm`, linked with the existing `llvm-mingw`. | MSVC Build Tools aren't installed and `llvm-mingw` already is. Fallback is `x86_64-pc-windows-gnu`. `scripts/env.cmd` gains the Rust PATH entries. |
| Server (Phase 6) | `axum` + `tokio`, `minijinja` for the GGUF chat template, a tokenizer built from GGUF vocab/merges | All in Rust. Calling llama.cpp's C++ `common` (chat/tool parsing) from Rust over FFI would be brittle. |

**What Rust does *not* buy:** GLSL kernels are still unchecked code. Their correctness comes from the two-oracle test system in §5, not from the language.

---

## 3. Layout

```
engine/
  PLAN.md
  Cargo.toml                 # workspace
  rust-toolchain.toml        # pinned version + gnullvm target
  crates/
    qx-gguf/                 # mmap GGUF (split files + engram .gguf_file + loop/dmtp sidecars), typed metadata, tensor table
    qx-vk/                   # ash runtime: gfx1100 device check, queues, arenas, staging/ReBAR, pipelines+cache,
                             #   cmd-buffer record/replay, timestamps, WDDM VRAM query (DXGI budget)
    qx-kernels/              # shaders/*.comp + build.rs (glslc, spirv-val, layout reflection), typed dispatch wrappers
    qx-ref/                  # safe-Rust CPU reference impls (dequant IQ4_XS/Q5_K/Q6_K/Q8_0, matvec, GDN step,
                             #   QSA sparse attn, top-k, rms_norm, hc mix, sampling); f64 accumulation
    qx-oracle/               # reads llama.cpp tensor dumps; tolerance policy; KL/top-1 metrics
    qx-model/                # Qwen4 forward: static graph plan, KV/GDN state, PLE host gather, MTP, spec loop
    qx-lab/                  # CLI: kernel microbench, layer replay, full-token replay, experiment JSONL logging
    qx-server/               # (Phase 6) OpenAI-compatible SSE server, tokenizer, chat template, tool/reasoning parsing
  xtask/                     # `cargo xtask <cmd>` — single entry point for agents (see §6)
```

Large artifacts (oracle dumps, bench logs) go to the existing gitignored `bench_results/engine/`.

---

## 4. Phases and gates

Each phase ends with a **measurable gate**. Nothing moves forward on "looks right".

### Phase 0 — Toolchain and skeleton (~1 agent-day)
- Install `rustup` under `tools/rust/`, pin the toolchain, extend `scripts/env.{cmd,ps1}`.
- Create the workspace, `xtask check` (fmt, clippy `-D warnings`, tests, shader compile and `spirv-val`), and the GPU process lock (§6).
- `qx-vk`: create the device, assert `gfx1100` / RX 7900 XTX, query caps the same way `scripts/vk_hw_caps.py` does.
- **Gate:** `cargo xtask test` runs a vector-add plus a 16×16×16 cooperative-matrix dispatch on the GPU, matching `qx-ref` with GPU timestamps reported.

### Phase 1 — Oracle from the llama.cpp fork (~1–2 agent-days)
- Add a small dump tool to the fork, built from `examples/eval-callback`: `llama-dump-tensors`. For fixed cases it writes named per-node tensors (layer inputs/outputs, attention/indexer intermediates, router IDs/weights, GDN state, logits) to `bench_results/engine/oracle/<case>/`. The dumps use a simple header + raw format that `qx-oracle` reads.
- The cases cover:
  - a short prompt (prefill n=32), then 8 decode steps at n=1
  - one n=4 and one n=8 verify step
  - a 53K-needle prefill with a sampled subset of layers dumped
- **Gate:** two dump runs are bitwise identical, and `qx-oracle` loads every tensor with the expected shape/type from the GGUF metadata.

### Phase 2 — Kernel lab: one layer of each type (~3–5 agent-days)
- `qx-gguf` loads the real model and uploads one GDN layer, one QSA layer, the MoE FFN, hc pre/post, PLE, and `lm_head`.
- Port the fork's kernels verbatim (MIT, with attribution kept in shader headers), including our custom fusions from patches `0012–0028`.
- Every kernel gets:
  - a `qx-ref` test on random inputs (seconds, no model needed)
  - an oracle test on real layer data
- `qx-lab bench layer=<id>` times each layer type with GPU timestamps and compares against the `GGML_VK_PERF_LOGGER=1` per-op numbers from the fork.
- **Gate:** every ported kernel passes both oracles (§5 tolerances). Per-layer GPU time is within ±5% of the fork's per-op sum, which proves the port is faithful before any optimization.

### Phase 3 — GO / NO-GO: full 40-layer n=1 token (~2–3 agent-days)
- Build the full static decode plan for one token at short context.
- Record it into command buffers once and replay them each step. Per-step dynamic values (position, KV length, sampling params) live in a host-visible ReBAR uniform buffer, not push constants. Shape-dependent branches (sparse vs dense QSA, top-k sizes) use GPU-written `vkCmdDispatchIndirect` arguments, so the command buffer never changes.
- Measure in two steps:
  - **3a:** verbatim kernels, replay only. This isolates the scheduling/submit overhead.
  - **3b:** first whole-layer fusions, e.g. full GDN-block and MoE-block megakernels.
- **Gate (GPU ms/token at 0K, n=1, same weights):**
  - **≤ 5.0 ms (≥ 200 tok/s): GO**, continue to Phase 4.
  - **5.0–5.8 ms: review.** Continue only if the 3b trend shows a clear path to ≤ 5.0.
  - **> 5.8 ms: STOP.** Keep `qx-lab` and `qx-ref` as a fast kernel lab, and port winning kernels back into the fork as patches.
- Today's reference: about 6.5 ms/token (154.7 tok/s).

### Phase 4 — Decode engine MVP, `balanced` profile equivalent (~1–2 agent-weeks)
- 128K context; `q4_0`/`q4_0` and `q8_0` KV; QSA indexer with the compact `kpool` (`0028` design); GDN state; sparse QSA.
- PLE gather on the CPU from the mmapped `Q8_0` engram file into pinned staging memory, uploaded asynchronously and overlapped with the preceding layers.
- GPU sampling (argmax, plus top-k/top-p/min-p/temperature matching `0024` semantics).
- Prefill ports the fork's CM1 GEMM kernels as-is (target: match 3,272 tok/s at 53K). Optimizing prefill comes later.
- **Gate:**
  - parity (§5) on the PPL corpus, 256-token greedy match, and the 53K needle
  - decode ≥ 1.25× the fork at 0K and 128K
  - VRAM ≤ the fork's `balanced` profile, measured with the WDDM sampler

### Phase 5 — Speculative decoding done properly (~1–2 agent-weeks)
- n=2..8 verify as a first-class shape. Every fusion gets an N-variant with RGA-checked rows per workgroup (avoiding the `use_four_rows` scratch cliff).
- Fully GPU-resident MTP-1..4 cycle (draft, verify, accept, KV/GDN rollback), with one host sync per step for streaming only.
- 32K session shortlist for the draft `lm_head` (`0026` design), plus ngram drafting.
- **Gate:**
  - fresh MTP-3 ≥ 280 tok/s (vs 215)
  - edit ≥ 700 tok/s (vs 568)
  - byte-exact versus non-speculative greedy output of the **engine itself**
  - acceptance rates within ±1% of the fork

### Phase 6 — Server and OpenCode integration (~1–2 agent-weeks)
- `qx-server`: OpenAI chat completions with SSE, `qwen4-35b-a3b` alias, bearer key from `.api-key.txt`, Tailscale-IP-only bind (same rules as the launchers).
- Tokenizer from GGUF vocab/merges plus the Qwen pre-tokenizer regex.
- Chat template from GGUF via `minijinja`; Qwen tool-call and reasoning parsing.
- Prefix and prompt cache, `-np` slots.
- **Gate:**
  - tokenization matches `llama-tokenize` 100% on all of `bench_data/`
  - rendered prompts byte-identical to `llama-server` for a recorded set of OpenCode requests
  - a real OpenCode session completes a multi-tool task end to end

### Phase 7 — Feature parity by usage priority (ongoing)
1. `work` profile: 512K `Q8_0` KV + `Q8_0` indexer + `-np 2` + `--qsa-kv-host` equivalent.
2. 256K–1M profiles.
3. 4-agent profiles.
4. Loop4-HC v3.0 T=3.
5. D-MTP.

`llama-server` stays the default launcher until the engine wins on that profile's numbers. Then the launchers gain an `-Engine qx` switch.

Rough total: **~1.5–2 weeks to the go/no-go decision**, then ~5–8 agent-weeks to replace `llama-server` for daily use.

---

## 5. Correctness policy (two oracles)

The engine cannot be bit-exact with llama.cpp: fused kernels change reduction order. So "same intelligence" is defined numerically and checked automatically:

| Level | Oracle | Tolerance |
|---|---|---|
| Dequant (`IQ4_XS`, `Q5_K`, `Q6_K`, `Q8_0`) | `qx-ref` | **Bit-exact** |
| Single kernels (matvec, norms, GDN step, attention, top-k) | `qx-ref` (f64) | Max relative error ≤ 1e-3 (f16 paths) / ≤ 1e-5 (f32 paths). Top-k index sets exact except for ties within 1e-6. |
| Layer outputs | llama.cpp dumps | Cosine ≥ 0.99999; MoE router top-8 IDs exact |
| Logits (teacher-forced, PPL corpus) | llama.cpp | Mean KL ≤ 1e-5 nats, top-1 agreement ≥ 99.9%, PPL delta ≤ 0.05% |
| End to end | llama.cpp + `bench_data` | 256-token greedy match on the deterministic coding prompts; 53K needle recalled at 53K/256K/512K/1M |
| Speculative decoding | the engine's own non-speculative greedy output | **Byte-exact** (verify must be lossless) |

These tolerances are a starting proposal and get tightened once Phase 2 shows the real numeric noise floor.

---

## 6. Agent workflow (`cargo xtask …`)

| Command | Does |
|---|---|
| `xtask check` | fmt + clippy + unit tests + shader compile + `spirv-val` + layout reflection |
| `xtask test-gpu [filter]` | GPU kernel tests vs `qx-ref` (no model load) |
| `xtask oracle <case>` | Runs the engine on an oracle case and prints the per-tensor error table |
| `xtask rga <kernel> [--spec k=v]` | Wraps `scripts/rga_analyze.py` with the kernel's real spec constants (no `local_size_x_id=1` mistakes) |
| `xtask bench <scenario>` | Interleaved A/B/A runs with GPU timestamps; appends to `bench_results/engine_experiments.jsonl` |
| `xtask parity` | Full §5 suite (PPL, KL, greedy, needle) |
| `xtask gate --name … --hypothesis …` | check → rga → test-gpu → parity → bench in one go (the engine's `shader_gate.py`) |

**GPU safety rules (same as the repo's):**
- Every GPU command takes a machine-wide named lock.
- It refuses to run if any `llama-*` or `qx-*` process is alive, and never kills the user's server.
- It checks the WDDM budget before allocating and aborts with a clear message instead of spilling.
- Child processes are reaped in all paths.

**Docs:** `engine/AGENTS.md` (engine-specific rules) plus a new skill section in `.claude/skills/kernel-opt-loop` when Phase 2 lands.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| Parity drift in long contexts (QSA top-k selection order, Loop prompt-split) | Oracle cases at 53K+; top-k set comparison with tie policy; needle tests every phase |
| AMD Windows driver quirks (32 KiB LDS cap, TDR on long submits, LLPC codegen) | Reuse proven fork kernels first; cap per-submit GPU time; RGA on every change |
| Scope creep into the server before the speed is proven | Hard go/no-go at Phase 3; server work starts only after Phase 5 |
| Losing upstream Qwen4 fixes | Fork remains the oracle; upstream model fixes land in the fork first, then oracle dumps are regenerated and engine diffs show up as test failures |
| `unsafe` Vulkan code is a bug magnet | Confined to `qx-vk`; documented invariants; validation layers on in debug/test builds (`VK_LAYER_KHRONOS_validation` from the local SDK) |

---

## 8. Open decisions (defaults chosen; change if you disagree)

1. **Folder/crate naming:** `engine/` with `qx-*` crates.
2. **Server language:** Rust-native (§2) rather than FFI into llama.cpp `common`.
3. **Parity tolerances in §5:** KL ≤ 1e-5 and PPL ≤ 0.05% instead of demanding 0.0000%, which is impossible once reduction order changes.
4. **Toolchain target:** `gnullvm` with the existing `llvm-mingw` rather than installing MSVC Build Tools.
