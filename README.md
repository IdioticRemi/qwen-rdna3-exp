<img src="assets/icon.svg" width="64" height="64" alt="qwen-rdna3-exp">

# qwen-rdna3-exp

Custom **AMD RDNA 3 (`gfx1100`) Vulkan compute shader & runtime optimizations** in `llama.cpp` for running **Qwen4-35B-A3B (`UD-IQ4_XS` + `Q8_0` Engram PLE)** locally on a Windows daily-driver workstation (RX 7900 XTX 24 GiB + Ryzen 7 7800X3D + 64 GB DDR5-6000).

**Objective:** Deliver **128K–200K long-context agentic coding** (OpenCode, T3 Code, Tailnet API) with **zero Windows WDDM VRAM spill**, **exact numerical parity (`0.0000%` PPL delta)**, and real desktop headroom while other apps (IDE, Discord, browser/video) stay open.

---

## Performance Overview

![Qwen4-35B-A3B RDNA 3 Vulkan Benchmark Showcase](assets/benchmark-showcase.png)

### Verified Benchmarks (Stock `llama.cpp` `0570c97` vs Custom RDNA 3 Fork)

All measurements taken on the same RX 7900 XTX (`gfx1100`, Vulkan, Windows 11) with ReBAR enabled, overlay layers disabled, and verified zero WDDM spill:

| Workload | Context | KV Cache | Stock `llama.cpp` | Custom RDNA 3 | Gain |
|---|---|---|---:|---:|---:|
| **Prompt Prefill (`pp512`)** | `0K` | `q8_0 / q4_0` | `3,702 tok/s` | `3,700 tok/s` | `1.00×` |
| **Prompt Prefill (`53K` sparse)** | `53K` | `q8_0 / q4_0` | `1,880 tok/s` | `2,381 tok/s` | **`+26.7%`** |
| **Prompt Prefill (`pp512`)** | `128K` | `q8_0 / q4_0` | `781 tok/s` | `2,413 tok/s` | **`3.09×`** |
| **Prompt Prefill (`pp512`)** | `200K` | `q4_0 / q4_0` | `622 tok/s` | `2,242 tok/s` | **`3.61×`** |
| **Base Decode (`tg128`)** | `0K` | `q8_0 / q4_0` | `123.9 tok/s` | `136.0 tok/s` | **`+9.8%`** |
| **Base Decode (`53K`)** | `53K` | `q8_0 / q4_0` | `105.1 tok/s` | `117.1 tok/s` | **`+11.4%`** |
| **Base Decode (`tg64`)** | `128K` | `q8_0 / q4_0` | `95.0 tok/s` | `106.9 tok/s` | **`+12.6%`** |
| **Base Decode (`tg64`)** | `200K` | `q4_0 / q4_0` | `82.3 tok/s` | `98.8 tok/s` | **`+20.1%`** |
| **Coding Decode (256 tok, Base)** | `0K` | `q8_0 / q4_0` | `118.0 tok/s` | `129.1 tok/s` | **`+9.4%`** |
| **Coding Decode (256 tok, MTP-2)** | `0K` | `q8_0 / q4_0` | `141.7 tok/s` | `155.0 tok/s` | **`+9.4%`** |
| **Coding Decode (256 tok, MTP-3)** | `0K` | `q8_0 / q4_0` | `120.8 tok/s` | `130.2 tok/s` | **`+7.8%`** |
| **Peak Coding (MTP-2, zero spill)** | `200K` | `q4_0 / q4_0` | — | **`157.5 tok/s`** | **Spill-free** |

**Correctness & ISA Gates (100% Pass):**
- **Perplexity:** `2.039` (stock) vs `2.039` (custom) — **`0.0000%` delta** on `q8_0 / q4_0` (`2.0556` on `q4_0 / q4_0`).
- **Greedy Decode Parity:** 256-token `llama-cli` outputs (Base, MTP-2, MTP-3) are **byte-identical** to `bin-stock/`.
- **Long-Context Recall:** 53K sparse needle (`0x7900XTX_A3B_42`) recalled accurately under both Base and MTP-2.
- **RDNA 3 ISA (`rga.exe` / `gfx1100`):** Every modified shader passes with **`VGPR_SPILLS = 0`** and **`SCRATCH_MEM = 0`**.

---

## Daily-Driver Server Profiles & Memory Budget

On Windows 11, an RX 7900 XTX (`24 GiB` physical GDDR6) exposes **`~23.1 GiB` (`~23,600 MiB`) of usable WDDM dedicated VRAM**. A typical local coding desktop (Windows DWM + T3 Code + Discord + browser/video such as Helium) uses **`~2.4–3.2 GiB`** of VRAM on its own.

> **Why VRAM headroom matters:** Exceeding the `~23.1 GiB` WDDM budget causes silent driver eviction to shared system RAM over PCIe, collapsing decode speed from **`~130–155 tok/s` down to `~28–30 tok/s`**.

The launchers (`scripts/start_qwen4_tailnet.cmd` and `scripts/start_qwen4_server.cmd`) sample live Windows WDDM VRAM on startup, warn if desktop apps threaten spill, automatically pick up the `Q8_0` Engram PLE table in DDR5 (`0` extra VRAM), and auto-select the fastest safe profile:

| Profile | Context | KV Cache | MTP | Est. VRAM | Est. RAM* | Short Decode | Long-Ctx Decode | Prefill | Best For |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`safe`** | `128K` | `q4_0 / q4_0` | Off | `~20.0 GiB` | `~34 GB` | `~125–136 t/s` | `~105–110 t/s` | `~2,410 t/s` | Daily coding with IDE, Discord & browser/video open (`~3.1 GiB` VRAM headroom) |
| **`balanced`** | `128K` | `q4_0 / q4_0` | `MTP-2` | `~21.2 GiB` | `~34 GB` | `~145–155 t/s` | `~125–140 t/s` | `~2,410 t/s` | Auto-selected on a light desktop (`>= 21.9 GiB` free VRAM) for MTP-2 speed |
| **`max`** | `200K` | `q4_0 / q4_0` | `MTP-2` | `~21.8 GiB` | `~34 GB` | `~155–158 t/s` | `~115–135 t/s` | `~2,240 t/s` | Auto-selected on a clean/headless desktop (`>= 22.45 GiB` free VRAM) |

*\*RAM usage includes the **20.5B `Q8_0` Engram PLE table (`21.76 GB`)** pinned in DDR5 (`-ot per_layer_token_embd=CPU`, **14× lower RMSE** than `IQ4_NL`: `0.0053` vs `0.0758`, **0 VRAM**) plus a `12 GiB` prompt prefix cache (`--cache-ram 12288`).*

### Quick Start

```powershell
# Start Tailnet-bound server (auto-selects profile, binds Tailscale IP, loads .api-key.txt & Q8_0 PLE)
.\scripts\start_qwen4_tailnet.cmd

# Force a specific profile or dry-run the live WDDM VRAM pre-flight check
.\scripts\start_qwen4_tailnet.cmd -Profile safe
.\scripts\start_qwen4_tailnet.cmd -Profile balanced
.\scripts\start_qwen4_tailnet.cmd -Profile max
.\scripts\start_qwen4_tailnet.cmd -DryRun

# Localhost-only equivalent (127.0.0.1:8080)
.\scripts\start_qwen4_server.cmd
```

*(Use the `.cmd` wrappers on Windows so PowerShell's default Restricted execution policy is bypassed cleanly.)*

---

## What Changed: The 4-Patch RDNA 3 Optimization Series

The custom `llama.cpp` fork (`rdna3-qwen4-opt`, based on `ggml-org/llama.cpp` commit `0570c97`) is exported cleanly in [`patches/`](patches/):

1. **[`0001-vulkan-rdna3-qwen4-sparse-QSA-prefill-direct-q8_0-in.patch`](patches/0001-vulkan-rdna3-qwen4-sparse-QSA-prefill-direct-q8_0-in.patch)**
   - **Sparse QSA prefill (`N > 8`)** attending only to top-2051 cells instead of the full 128K–200K KV cache (saving `97–173 MiB` VRAM and driving the `3.09×–3.61×` long-context prefill speedup).
   - Skips full-cache F16 KV dequantization when sparse indices are active.
   - Direct `q8_0` pooled-key read in `lightning_indexer.comp` (eliminating `~25 MiB/layer` F32 key copies) and single-dispatch radix `TOP_K` replacing the 6-pass sort.
2. **[`0002-vulkan-rdna3-qwen4-Wave32-short-K-Q6_K-batched-MTP-M.patch`](patches/0002-vulkan-rdna3-qwen4-Wave32-short-K-Q6_K-batched-MTP-M.patch)**
   - Wave32 short-K `Q6_K` (`K=256`) half-wave matvec.
   - Single-dispatch batched MTP `MUL_MAT_ID` with token-aware `MUL_MAT_ID+MUL` router fusion.
   - 2-column `Q8_0` fix.
3. **[`0003-vulkan-rdna3-qwen4-HC_POST_SIGMOID-MUL_MAT_SCALE-GDN.patch`](patches/0003-vulkan-rdna3-qwen4-HC_POST_SIGMOID-MUL_MAT_SCALE-GDN.patch)**
   - Kernel fusions cutting GPU dispatches per token by **21%** (`1,974 -> 1,556`): `HC_POST_SIGMOID` (`-160`), `MUL_MAT_SCALE` (`-80`), `Q6_K+SiLU` (`-80`), `RMS_NORM_MUL_SIGMOID_MUL` (`-60`).
   - Gated DeltaNet (GDN) in-place state write (eliminating 30 × 4 MB `CPY` ops/token) and Win32 `max_nodes_per_submit = 400` submit coalescing.
4. **[`0004-vulkan-rdna3-qwen4-Wave32-indexed-Q4_K-K-512-full-su.patch`](patches/0004-vulkan-rdna3-qwen4-Wave32-indexed-Q4_K-K-512-full-su.patch)**
   - Wave32 indexed `Q4_K × Q8_1` (`K=512`, `Waitcnt 270 -> 119`, `+75` dual-issue VOPD pairs).
   - `subgroup_require_full_support` guard on short `Q6_K` and output-flag / live-input overlap safety guards on GDN state elision.

### Reproducing the Fork from Upstream `llama.cpp`

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 0570c97
git checkout -b rdna3-qwen4-opt
git am ../patches/0001-*.patch ../patches/0002-*.patch ../patches/0003-*.patch ../patches/0004-*.patch
```

On Windows with the local portable `llvm-mingw` + Ninja + Vulkan SDK toolchain (`tools/`), configure with `-DGGML_VULKAN=ON` and `-D_WIN32_WINNT=0x0A00 -DNTDDI_VERSION=0x0A000000` (required for `CreateFile2` on MinGW).

---

## Tooling & Workflow (`scripts/`)

| Script | Purpose |
|---|---|
| `scripts/start_qwen4_tailnet.{cmd,ps1}` | Primary Tailnet/Headscale `llama-server` launcher (auto VRAM profiles, live WDDM check, persistent `.api-key.txt`, auto `Q8_0` PLE) |
| `scripts/start_qwen4_server.{cmd,ps1}` | Localhost (`127.0.0.1`) equivalent with identical profile & WDDM logic |
| `scripts/rga_analyze.py` | Compiles `.comp` or inspects `.spv` via `glslc` + AMD RGA 2.15 (`gfx1100`): VGPRs, SGPRs, LDS, spills, Wave32/64 occupancy, ISA diff |
| `scripts/shader_gate.py` | Automated AutoKernel/AKO gate: build -> RGA check -> parity -> `llama-bench` + `GGML_VK_PERF_LOGGER=1` -> JSONL log |
| `scripts/verify_parity.py` | Perplexity (`<=0.5%` delta), byte-exact greedy decode (Base/MTP-2/MTP-3), and 53K sparse needle recall vs `bin-stock/` |
| `scripts/parse_vk_perf.py` | Ranks `GGML_VK_PERF_LOGGER=1` Vulkan kernel timings by category and op |
| `scripts/vram_bench.py` | Wraps any `llama.cpp` command while sampling Windows WDDM Dedicated & Shared VRAM |
| `scripts/vk_hw_caps.py` | Queries live RX 7900 XTX Vulkan limits & `VK_KHR_cooperative_matrix` WMMA shapes |

For agent instructions, hardware limits, daily-driver constraints, and reverted shader dead ends, see [`AGENTS.md`](AGENTS.md) and [`CLAUDE.md`](CLAUDE.md).
