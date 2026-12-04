# qwen-rdna3-exp — Agent Guide

Project workspace for profiling and iteratively optimizing **AMD RDNA 3 (`gfx1100`) Vulkan compute shaders** in `llama.cpp` for local LLM inference (primary target: Qwen4-35B-A3B `UD-IQ4_XS`).

## Hardware & Authoritative Vulkan Limits

- **GPU:** AMD Radeon RX 7900 XTX (`gfx1100`, Navi 31, 96 CUs / 48 WGPs / 192 SIMD32)
  - **VRAM:** 24 GiB GDDR6 (384-bit, ~960 GB/s), **ReBAR enabled** (23.98 GiB host-visible coherent VRAM)
  - **Caches:** 96 MiB Infinity Cache (L3), 6 MiB L2, 32 KiB L0/CU
  - **Registers:** 1,536 VGPRs/SIMD32 (max 256/thread; granule 24 in Wave32, 12 in Wave64; max 16 waves/SIMD), 106 SGPRs/wave
  - **Shared Memory / LDS:** **32 KiB** Vulkan `maxComputeSharedMemorySize` per workgroup on AMD Windows LLPC (hardware LDS is 64 KiB/CU, 128 KiB/WGP, 32 banks x 4B)
  - **Subgroups:** Default 64, supported `32..64` (`VK_EXT_subgroup_size_control` supported in compute)
  - **Matrix Cores:** `VK_KHR_cooperative_matrix` (CM1) **16x16x16** only (`f16*f16->f32/f16`, `s8/u8->s32`); **`VK_NV_cooperative_matrix2` (CM2) is NOT supported**
  - **Push Constants:** 256 B max; **Int8 packed dot (`sdot`/`udot`/`sudot`):** hardware-accelerated
- **CPU / RAM:** AMD Ryzen 7 7800X3D, 64 GB DDR5-6000
- Never guess Vulkan capabilities — run `python scripts/vk_hw_caps.py` to query live driver limits.

## Directory Layout

| Path | Purpose | Policy |
|---|---|---|
| `llama.cpp/` | Git repo containing `ggml-vulkan` & `vulkan-shaders/*.comp` | Active optimization target (separate git repo) |
| `llama.cpp/build/` | Ninja/CMake build dir (`bin/`, `ggml/src/ggml-vulkan/vulkan-shaders.spv/`) | Rebuild target for experiments |
| `bin-stock/` | Untouched stock reference binaries (`llama-bench`, `llama-completion`, `llama-perplexity`) | **READ-ONLY — NEVER overwrite or modify** |
| `models/` | Local GGUF models (gitignored) | Read-only |
| `bench_data/` | Deterministic coding prompts, PPL corpus, 40K sparse needle prompt | Read-only reference inputs |
| `bench_results/` | Benchmark logs, JSON snapshots, `shader_experiments.jsonl` (gitignored) | Experiment records |
| `scripts/` | Python & shell tooling wrappers | Run directly from repo root |
| `tools/` | Local `rga/`, `VulkanSDK/Bin/`, `cmake`, `ninja`, `llvm-mingw`, `aria2` (gitignored) | Auto-resolved by `scripts/` |

## Local Tools & Scripts

All Python wrappers auto-resolve `tools/rga/` and `tools/VulkanSDK/Bin/` relative to the repo root and disable third-party Vulkan overlay layers (Steam/EOS) automatically.

| Tool / Script | Purpose | Typical Command |
|---|---|---|
| `scripts/vk_hw_caps.py` | Live RX 7900 XTX Vulkan spec card + WMMA shapes | `python scripts/vk_hw_caps.py [--json]` |
| `scripts/rga_analyze.py` | Compile `.comp` or inspect `.spv` via `glslc` + `rga` (`gfx1100`): VGPRs, SGPRs, LDS, spills, Wave32/64 occupancy, ISA mix, `--diff`, `--livereg`, `--dump-isa` | `python scripts/rga_analyze.py mul_mat_vec_iq4_xs_f16_f32 --spec 0=32 --spec 1=2 --spec 2=1` |
| `scripts/shader_gate.py` | Single-command AutoKernel/AKO gate: incremental build -> RGA check -> parity -> `llama-bench` + `GGML_VK_PERF_LOGGER=1` -> `bench_results/shader_experiments.jsonl` | `python scripts/shader_gate.py --name exp1 --hypothesis "..." --shaders <spv>` |
| `scripts/verify_parity.py` | Perplexity (`<=0.5%` delta), greedy decode, optional `--mtp` & `--sparse-check` vs `bin-stock/` | `python scripts/verify_parity.py --opt llama.cpp/build/bin` |
| `scripts/parse_vk_perf.py` | Ranks `GGML_VK_PERF_LOGGER=1` GPU kernel timings by category and exact op | `python scripts/parse_vk_perf.py <logfile> [top_n]` |
| `scripts/vram_bench.py` | Runs any `llama.cpp` command while sampling Windows WDDM Dedicated/Shared GPU memory | `python scripts/vram_bench.py --perf-log -- llama.cpp/build/bin/llama-bench.exe ...` |
| `scripts/env.ps1` / `env.cmd` | Adds local `cmake`, `ninja`, `llvm-mingw`, `VulkanSDK/Bin` to PATH & disables overlays | `. .\scripts\env.ps1` |
| `tools/rga/rga.exe` | AMD Radeon GPU Analyzer 2.15 (`gfx1100` ISA, live VGPRs, AMDPAL ELF) | Invoked by `rga_analyze.py` |
| `tools/VulkanSDK/Bin/` | `glslc`, `spirv-dis`, `spirv-val`, `spirv-opt`, `vulkaninfoSDK` | Invoked by `rga_analyze.py` & `vk_hw_caps.py` |

## Mandatory Kernel Optimization Rule

**Never keep a shader change without passing all three gates:**
1. **Profile first:** Identify the hottest kernel via `GGML_VK_PERF_LOGGER=1` + `scripts/parse_vk_perf.py` before editing code.
2. **Inspect RDNA 3 ISA & occupancy:** Run `scripts/rga_analyze.py` with realistic `--spec` constants (check `--list-spec` first so `local_size_x_id=0` is not left at `1`), verifying zero register spills (`SCRATCH_MEM=0`), VGPR cliff impact, and ISA mix diff (`--diff baseline.json`).
3. **Verify parity & speedup:** Run `scripts/shader_gate.py` (or `scripts/verify_parity.py` + `llama-bench` against `bin-stock/`). Revert immediately on parity failure, register spill regression without net gain, or flat/regressed tok/s.

## Project-Local Skills

Load these skills when working on Vulkan shaders in this repo (mirrored identically in `.agents/skills/` and `.claude/skills/`):
- **`rdna3-vulkan-kernel`**: RDNA 3 (`gfx1100`) microarchitecture & Vulkan compute optimization playbook (Wave32 vs Wave64, VGPR cliffs, 32 KiB WG / 64 KiB CU LDS banking, Infinity Cache coalescing, CM1 WMMA, dequant/LUT pitfalls, `rga_analyze.py` recipes).
- **`kernel-opt-loop`**: Closed-loop `AutoKernel`/`AKO`-style experiment loop using `shader_gate.py`, `GGML_VK_PERF_LOGGER=1`, `parse_vk_perf.py`, and `verify_parity.py`.
