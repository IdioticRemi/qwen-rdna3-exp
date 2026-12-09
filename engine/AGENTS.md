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
| `cargo xtask test-gpu [filter]` | GPU tests, one at a time, with Vulkan validation on (`--no-validation` to time without it) |
| `cargo xtask caps` | Live device caps and WDDM budget |

## Crates

| Crate | Role | `unsafe` |
|---|---|---|
| `qx-spirv` | SPIR-V reflection; the frozen `KernelMeta` contract | forbidden |
| `qx-kernels` | `shaders/*.comp` + `kernels.toml`; `build.rs` compiles, validates and generates typed modules | forbidden |
| `qx-vk` | The gfx1100-only Vulkan runtime: device, buffers, kernels, run/timestamps, GPU guard | **allowed, audited** |
| `qx-ref` | CPU reference implementations (f64) and `compare` | forbidden |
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
   - **Known gap:** that budget is per-process. It does *not* subtract what DWM, browsers and other apps are using (measured: budget 23,748 MiB with "0 MiB in use").
   - Before model-sized allocations (Phase 4), add a system-wide dedicated-usage check (PDH `GPU Adapter Memory\Dedicated Usage`, like `scripts/vram_bench.py`).
7. **Buffer limits (measured):**
   - `maxBufferSize` is **2 GiB** and `maxStorageBufferRange` is 4 GiB - 1 MiB.
   - Model weights (about 20 GiB) must be split across many buffers.
   - `Buffer::new` rejects oversize or over-budget requests before calling Vulkan.
8. **`glslc` spec-constant aliasing:**
   - `local_size_x_id = N` plus `constant_id = N ... = V` emits two `SpecId N` constants. The workgroup one defaults to **1**.
   - `qx-kernels/build.rs` rewrites that default to `V` (and fails on conflicts), so pipelines without overrides still get the declared size.
9. **Shader compile facts:** `glslc -O` strips all `OpName`/`OpMemberName`. Reflection uses an unoptimized twin build for names and cross-checks its layout against the shipped `-O` binary.

## Phase status

- **Phase 0 (toolchain + skeleton): PASSED 2026-12-09.**
  - `cargo xtask check` is green.
  - `cargo xtask test-gpu`: 7/7 tests pass with validation on.
    - Coopmat GEMM 128x96x512 matches `qx-ref` in Wave32 and Wave64 (max_abs 6.5e-5).
    - `vec_add` streaming runs at **808 GB/s** (84% of the 960 GB/s peak). This is the practical bandwidth ceiling to compare kernels against.
- **Next:** Phase 1 (oracle tensor dumps from the llama.cpp fork).
