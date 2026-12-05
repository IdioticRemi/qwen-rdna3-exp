# qwen-rdna3-exp — Agent Guide

Project workspace for profiling, optimizing, and serving **Qwen4-35B-A3B (`UD-IQ4_XS` + `Q8_0` Engram PLE)** with custom **AMD RDNA 3 (`gfx1100`) Vulkan compute shaders** in `llama.cpp` on Windows 11.

---

## Project Objective & Real-World User Context (Read First!)

Future agents cannot guess these constraints from the scripts alone — treat them as hard requirements:

1. **Primary Use Case:** Local **agentic coding at 128K–200K context** (OpenCode routed via CPA proxy over Tailscale/Headscale + T3 Code), running on the user's **live daily-driver Windows desktop**, NOT a dedicated headless server.
2. **Real Desktop VRAM Reality (RX 7900 XTX 24 GiB on Windows WDDM):**
   - Physical GDDR6 is `24 GiB`, but Windows WDDM usable dedicated VRAM ceiling is **`~23.1 GiB` (`~23,600 MiB`)**.
   - While coding locally, the user normally keeps **Windows DWM (`~1.5–1.8 GiB`)**, **T3 Code (`~185 MiB`)**, **Discord (`~180 MiB`)**, **terminal/explorer (`~350 MiB`)**, and often a **browser / video player like Helium (`~0.5–0.8 GiB`)** open at the same time.
   - Normal desktop GPU baseline is **`~2.4–3.2 GiB`**, leaving **`~20.0–20.7 GiB`** for `llama-server`.
   - **The WDDM Spill Cliff:** Crossing `~23.1 GiB` total dedicated VRAM causes silent Windows eviction to shared system RAM over PCIe, collapsing decode from **`~130–155 tok/s` down to `~25–35 tok/s`**. Never recommend memory-heavier flags (`-ctk q8_0` at 200K, `-b 2048`, MTP-2 on a busy desktop) without checking real WDDM headroom.
   - Launcher profiles in `scripts/start_qwen4_tailnet.ps1` encode this reality:
     - **`safe`** (`128K`, `q4_0/q4_0`, `MTP=0`, `-b 512`): `~20.0 GiB` VRAM, `~34 GB` RAM — daily driver with IDE + Discord + Helium/video (`~3.1 GiB` VRAM headroom).
     - **`balanced`** (`128K`, `q4_0/q4_0`, `MTP-2`, `-b 512`, auto if `>= 21,900 MiB` free): `~21.2 GiB` VRAM, `~34 GB` RAM — light desktop + fast MTP-2 coding (`~1.9 GiB` headroom).
     - **`max`** (`200K`, `q4_0/q4_0`, `MTP-2`, `-b 512`, auto if `>= 22,450 MiB` free): `~21.8 GiB` VRAM, `~34 GB` RAM — clean/headless desktop (`~1.3 GiB` headroom).
3. **System RAM & Q8_0 Engram PLE Offload:**
   - The `64 GB DDR5-6000` host RAM holds the **20.5B `Q8_0` Engram PLE table (`21.76 GB`, `models/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`)** via `-ot per_layer_token_embd=CPU --ple ...` (**0 extra VRAM**, 14× lower RMSE than default `IQ4_NL` shard 2: `0.0053` vs `0.0758`), plus a `12 GiB` prompt cache (`--cache-ram 12288`) -> **`~34 GB` total RAM**.
   - Both server launchers auto-detect this `Q8_0` PLE file when present (disable with `-NoQ8Ple`).
4. **Live `llama-server.exe` Courtesy Rule:**
   - The user frequently leaves `llama-server.exe` running in the background while coding in OpenCode.
   - **Always check `Get-Process llama-server -ErrorAction SilentlyContinue` before launching GPU benchmarks or another server.** Never silently kill the user's running server, and never run `llama-bench` / `shader_gate.py` while another `llama-server` holds `~20 GiB` VRAM (both will spill into shared RAM and invalidate measurements).
5. **Networking & Client Integration:**
   - `scripts/start_qwen4_tailnet.cmd` binds strictly to this PC's Tailscale/Headscale IPv4 (never `0.0.0.0`), uses a persistent gitignored `.api-key.txt`, and aliases the model as `qwen4-35b-a3b`.
   - OpenCode is configured in `%USERPROFILE%\.config\opencode\opencode.jsonc` (`cpa/qwen4-35b-a3b`, `128K` context, `32K` output, tools + reasoning enabled).
   - Uncensored/abliterated `Qwen4-35B-A3B` GGUFs of the same architecture work plug-and-play with this custom build; just verify whether the variant ships its own PLE or expects the base `Q8_0` PLE.

---

## Hardware & Authoritative Vulkan Limits

- **GPU:** AMD Radeon RX 7900 XTX (`gfx1100`, Navi 31, 96 CUs / 48 WGPs / 192 SIMD32)
  - **VRAM:** 24 GiB GDDR6 (384-bit, ~960 GB/s), **ReBAR enabled** (23.98 GiB host-visible coherent VRAM; `~23.1 GiB` usable under Windows WDDM)
  - **Caches:** 96 MiB Infinity Cache (L3), 6 MiB L2, 32 KiB L0/CU
  - **Registers:** 1,536 VGPRs/SIMD32 (max 256/thread; granule 24 in Wave32, 12 in Wave64; max 16 waves/SIMD), 106 SGPRs/wave
  - **Shared Memory / LDS:** **32 KiB** Vulkan `maxComputeSharedMemorySize` per workgroup on AMD Windows LLPC (hardware LDS is 64 KiB/CU, 128 KiB/WGP, 32 banks x 4B)
  - **Subgroups:** Default 64, supported `32..64` (`VK_EXT_subgroup_size_control` supported in compute)
  - **Matrix Cores:** `VK_KHR_cooperative_matrix` (CM1) **16x16x16** only (`f16*f16->f32/f16`, `s8/u8->s32`); **`VK_NV_cooperative_matrix2` (CM2) is NOT supported**
  - **Push Constants:** 256 B max; **Int8 packed dot (`sdot`/`udot`/`sudot`):** hardware-accelerated
- **CPU / RAM:** AMD Ryzen 7 7800X3D, 64 GB DDR5-6000
- Never guess Vulkan capabilities — run `python scripts/vk_hw_caps.py` to query live driver limits.

---

## Current Optimization State & Verified Baseline

The active custom fork lives in `llama.cpp/` on branch **`rdna3-qwen4-opt`** (forked from upstream `ggml-org/llama.cpp` `0570c97`), mirrored as 4 patches in `patches/`:

| Patch / Commit | Key Changes |
|---|---|
| `0001` (`bf53730`) | Sparse QSA prefill (`N > 8`, top-2051 cells, `-97..173 MiB` VRAM), skip full-cache F16 KV dequant, direct `q8_0` pooled-key read in `lightning_indexer.comp`, single-dispatch radix `TOP_K` |
| `0002` (`a9b5cbb`) | Wave32 short-K `Q6_K` (`K=256`) half-wave matvec, single-dispatch batched MTP `MUL_MAT_ID` with token-aware router fusion, 2-col `Q8_0` fix |
| `0003` (`96473d3`) | Kernel fusions (`HC_POST_SIGMOID` `-160`, `MUL_MAT_SCALE` `-80`, `Q6_K+SiLU` `-80`, `RMS_NORM_MUL_SIGMOID_MUL` `-60`), GDN in-place state write (`-30` 4MB CPYs), Win32 `max_nodes_per_submit = 400` (`-21%` dispatches/tok: `1,974 -> 1,556`) |
| `0004` (`aff21f8`) | Wave32 indexed `Q4_K x Q8_1` (`K=512`, `Waitcnt 270 -> 119`, `+75` VOPD pairs), `subgroup_require_full_support` guard on short `Q6_K`, output-flag & live-input overlap safety guards on GDN state elision |

**Current Verified Numbers (Stock `bin-stock/` -> Custom `llama.cpp/build/bin/`):**
- **Prefill:** `0K` `3,702 -> 3,700` (`1.00×`), `53K` `1,880 -> 2,381` (`+26.7%`), `128K` `781 -> 2,413` (**`3.09×`**), `200K (q4_0/q4_0)` `622 -> 2,242` (**`3.61×`**).
- **Base Decode:** `0K` `123.9 -> 136.0` (`+9.8%`), `53K` `105.1 -> 117.1` (`+11.4%`), `128K` `95.0 -> 106.9` (`+12.6%`), `200K (q4_0/q4_0)` `82.3 -> 98.8` (`+20.1%`).
- **Coding (`llama-cli` 256 tok):** `0K Base` `118.0 -> 129.1`, `0K MTP-2` `141.7 -> 155.0`, `0K MTP-3` `120.8 -> 130.2`, `200K + MTP-2 (q4_0/q4_0, zero spill)` **`157.5 tok/s`**.
- **Parity & ISA:** PPL `2.039 vs 2.039` (`0.0000%` delta on `q8_0/q4_0`; `2.0556` on `q4_0/q4_0`), byte-exact 256-tok Base/MTP-2/MTP-3 decode, 53K needle `0x7900XTX_A3B_42` recalled, `VGPR_SPILLS=0`, `SCRATCH_MEM=0`.

### Known Dead Ends / Reverted Experiments (Do NOT Retry)

- **Packed 4-word `IQ4_XS` register LUT:** Removed 736 `ds_load`s but blew up `Waitcnt` (`560 -> 1,325`) and dropped `tg128` (`136.02 -> 130.48`).
- **Narrower CM1 prefill tiles (`BN=16/32`):** Regressed `pp512` at both 0K and 128K.
- **GDN `PACKED_ROWS`, GDN Wave32, GDN 16-lane reduction:** Regressed throughput or drifted PPL (`2.039 -> 2.049`).
- **`lightning_indexer` Wave32:** LDS-limited at `19.5 KB/WG`; regressed vs Wave64.
- **GDN in-place state elision:** Must preserve the `GGML_TENSOR_FLAG_OUTPUT` and live-input overlap checks added in `0004` (`aff21f8`).

---

## Directory Layout & Git Safety Rules

| Path | Purpose | Policy |
|---|---|---|
| `llama.cpp/` | Separate git repo (`rdna3-qwen4-opt` off `0570c97`) | **NEVER push to `ggml-org/llama.cpp`** — export commits to `patches/` instead |
| `llama.cpp/build/` | Ninja/CMake build dir (`bin/`, `vulkan-shaders.spv/`) | Rebuild target (`llvm-mingw` needs `-D_WIN32_WINNT=0x0A00 -DNTDDI_VERSION=0x0A000000`) |
| `patches/` | Exported `git format-patch` series from `llama.cpp/` | Keep synced whenever `llama.cpp/` commits change; push only via outer repo (`IdioticRemi/qwen-rdna3-exp`) |
| `bin-stock/` | Untouched stock reference binaries (`0570c97`) | **READ-ONLY — NEVER overwrite or modify** |
| `models/` | Local GGUF weights + `Q8_0` Engram PLE (gitignored) | Read-only |
| `bench_data/` | Deterministic coding prompts, PPL corpus, 53K sparse needle | Read-only reference inputs |
| `bench_results/` | Benchmark logs, JSON snapshots, `shader_experiments.jsonl` (gitignored) | Experiment records |
| `scripts/` | Python & PowerShell/CMD tooling wrappers | Run directly from repo root (`.cmd` wrappers bypass PS 5.1 Restricted policy) |
| `tools/` | Local `rga/`, `VulkanSDK/Bin/`, `cmake`, `ninja`, `llvm-mingw`, `aria2` (gitignored) | Auto-resolved by `scripts/` |
| `.api-key.txt` | Persistent Tailnet server bearer token (gitignored) | **NEVER commit or expose** |

---

## Local Tools & Scripts

All Python wrappers auto-resolve `tools/rga/` and `tools/VulkanSDK/Bin/` relative to the repo root and disable third-party Vulkan overlay layers (Steam/EOS) automatically.

| Tool / Script | Purpose | Typical Command |
|---|---|---|
| `scripts/start_qwen4_tailnet.{cmd,ps1}` | Tailnet `llama-server` with `-Profile auto\|max\|balanced\|safe`, live WDDM check, `.api-key.txt`, auto `Q8_0` PLE | `.\scripts\start_qwen4_tailnet.cmd [-Profile safe\|balanced\|max] [-DryRun]` |
| `scripts/start_qwen4_server.{cmd,ps1}` | Localhost (`127.0.0.1`) `llama-server` with identical profile & WDDM logic | `.\scripts\start_qwen4_server.cmd [-Profile auto]` |
| `scripts/vk_hw_caps.py` | Live RX 7900 XTX Vulkan spec card + WMMA shapes | `python scripts/vk_hw_caps.py [--json]` |
| `scripts/rga_analyze.py` | Compile `.comp` or inspect `.spv` via `glslc` + `rga` (`gfx1100`): VGPRs, SGPRs, LDS, spills, Wave32/64 occupancy, ISA mix, `--diff`, `--livereg`, `--dump-isa` | `python scripts/rga_analyze.py mul_mat_vec_iq4_xs_f16_f32 --spec 0=32 --spec 1=2 --spec 2=1` |
| `scripts/shader_gate.py` | Single-command AutoKernel/AKO gate: incremental build -> RGA check -> parity -> `llama-bench` + `GGML_VK_PERF_LOGGER=1` -> `bench_results/shader_experiments.jsonl` | `python scripts/shader_gate.py --name exp1 --hypothesis "..." --shaders <spv>` |
| `scripts/verify_parity.py` | Perplexity (`<=0.5%` delta), greedy decode, optional `--mtp` & `--sparse-check` vs `bin-stock/` | `python scripts/verify_parity.py --opt llama.cpp/build/bin` |
| `scripts/parse_vk_perf.py` | Ranks `GGML_VK_PERF_LOGGER=1` GPU kernel timings by category and exact op (auto-decodes UTF-16LE PS logs) | `python scripts/parse_vk_perf.py <logfile> [top_n]` |
| `scripts/vram_bench.py` | Runs any `llama.cpp` command while sampling Windows WDDM Dedicated/Shared GPU memory | `python scripts/vram_bench.py --perf-log -- llama.cpp/build/bin/llama-bench.exe ...` |
| `scripts/env.ps1` / `env.cmd` | Adds local `cmake`, `ninja`, `llvm-mingw`, `VulkanSDK/Bin` to PATH & disables overlays | `. .\scripts\env.ps1` |

---

## Mandatory Kernel Optimization Rule

**Never keep a shader change without passing all three gates:**
1. **Profile first:** Identify the hottest kernel via `GGML_VK_PERF_LOGGER=1` + `scripts/parse_vk_perf.py` before editing code (making sure no `llama-server.exe` is occupying VRAM first).
2. **Inspect RDNA 3 ISA & occupancy:** Run `scripts/rga_analyze.py` with realistic `--spec` constants (check `--list-spec` first so `local_size_x_id=0` is not left at `1`), verifying zero register spills (`SCRATCH_MEM=0`), VGPR cliff impact, and ISA mix diff (`--diff baseline.json`).
3. **Verify parity & speedup:** Run `scripts/shader_gate.py` (or `scripts/verify_parity.py` + `llama-bench` against `bin-stock/`). Revert immediately on parity failure, register spill regression without net gain, or flat/regressed tok/s.

---

## Project-Local Skills

Load these skills when working on Vulkan shaders in this repo (mirrored identically in `.agents/skills/` and `.claude/skills/`):
- **`rdna3-vulkan-kernel`**: RDNA 3 (`gfx1100`) microarchitecture & Vulkan compute optimization playbook (Wave32 vs Wave64, VGPR cliffs, 32 KiB WG / 64 KiB CU LDS banking, Infinity Cache coalescing, CM1 WMMA, dequant/LUT pitfalls, `rga_analyze.py` recipes).
- **`kernel-opt-loop`**: Closed-loop `AutoKernel`/`AKO`-style experiment loop using `shader_gate.py`, `GGML_VK_PERF_LOGGER=1`, `parse_vk_perf.py`, and `verify_parity.py`.
