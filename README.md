<img src="assets/icon.svg" width="64" height="64" alt="qwen-rdna3-exp">

# qwen-rdna3-exp

Custom **AMD RDNA 3 (`gfx1100`) Vulkan compute shader & runtime optimizations** in `llama.cpp` for running **Qwen4-35B-A3B (`UD-IQ4_XS` + `Q8_0` Engram PLE)** locally at **128K to 1,048,576 (1M) native context** on a single **RX 7900 XTX 24 GiB** Windows daily-driver workstation (Ryzen 7 7800X3D + 64 GB DDR5-6000).

**Objective:** Deliver **128K–1M long-context local agentic coding** (OpenCode, T3 Code, Tailnet API) with **zero Windows WDDM VRAM spill**, **exact numerical parity (`0.0000%` PPL delta)**, and real desktop headroom while other apps (IDE, Discord, browser/video) stay open.

---

## Performance Overview

![Qwen4-35B-A3B RDNA 3 Vulkan 128K-1M Benchmark Showcase](assets/benchmark-showcase.svg)

![Qwen4-35B-A3B Optimization Trajectory Across Patches 0001-0034](assets/optimization-trajectory.svg)

![Qwen4-35B-A3B Multi-Agent Concurrency & Looped-Qwen4 Showcase](assets/multi-agent-showcase.svg)

### Verified Benchmarks (Stock `llama.cpp` `0570c97` / Pre-Opt vs Custom RDNA 3 Patches `0001–0034`)

> **Benchmark Hygiene Note (`*Dec 7 Official MTP Weights`):** On Dec 7, Qwen released updated official `blk.40` MTP weights (`Qwen/Qwen4-35B-A3B@e45bb95`, grafted in-place via Unsloth `MTP/graft_mtp.py`, `0.59 GB`, SHA-256 verified), lifting built-in `MTP-3` acceptance from `87/49/16%` (`2.51` mean len) to **`85/68/54%` (`3.07` mean len)**. All rows using those updated weights are explicitly marked **`*`**, and every Patch `0024`–`0032` A/B comparison was measured on **identical weights** so shader/runtime gains are never conflated with weight updates.

All measurements taken on the same RX 7900 XTX (`gfx1100`, Vulkan, Windows 11) with ReBAR enabled, overlay layers disabled, and verified zero WDDM spill:

| Workload | Context | KV / Offload | Baseline | Custom RDNA 3 | Gain |
|---|---|---|---:|---:|---:|
| **Prompt Prefill (`pp2048`, `ub=512 / 1024 / 2048`, `0033`)** | `0K` | `f16`, `ncmoe=0` | `3,345 / 3,839 / 4,106` *(0032)* | **`3,994 / 4,573 / 4,862 tok/s`** | **`+16.4%` (`+41.7%` vs `ub=512`)** |
| **Prompt Prefill (`53K` sparse, `ub=512 / 2048`, `0033`)** | `128K–256K` | `q4_0/q4_0`, `ncmoe=0` | `1,880 tok/s` *(stock)* | **`3,106` (w/ MTP-3) / `3,479 tok/s`** (`15.3s`) | **`1.85×` stock (`+40.5%` vs `0032`)** |
| **Prompt Prefill (`pp512`)** | `128K` | `q8_0/q4_0`, `ncmoe=0` | `781 tok/s` *(stock)* | **`2,544 tok/s`** | **`3.26×`** |
| **Prompt Prefill (`pp512`)** | `200K` | `q4_0/q4_0`, `ncmoe=0` | `622 tok/s` *(stock)* | **`2,242 tok/s`** | **`3.61×`** |
| **Prompt Prefill (`53K` sparse)** | `512K` | `q4_0/q4_0`, `ncmoe=0` (`0013`) | `1,416 tok/s` *(pre-0005)* | **`2,621 tok/s`** | **`+85.1%`** |
| **Prompt Prefill (`53K` sparse)** | **`1M`** | `q4_0/q4_0`, `ncmoe=0` (`0018`) | `1,147 tok/s` *(pre-0005)* | **`2,802 tok/s`** | **`2.44×`** |
| **Prompt Prefill (`53K` sparse, Q8 KV)** | **`1M`** | **`q8_0/q8_0`**, `ncmoe=0` (`0018`) | — | **`2,491 tok/s`** | **100% GPU + Q8 KV!** |
| **Base Decode (`tg128`, `0031`)** | `0K` | `q4_0/q4_0`, `ncmoe=0` (`~428` disp/tok) | `123.9 tok/s` *(stock)* | **`166.9 tok/s`** | **`+34.7%`** |
| **Base Decode (`tg128`, `0016`)** | `128K` | `q4_0/q4_0`, `ncmoe=0` | `95.0 tok/s` *(stock)* | **`129.7 tok/s`** | **`+36.5%`** |
| **Full-GPU Decode (0K / 53K)** | `256K` | `q4_0/q4_0`, `ncmoe=0` | — | **`140+ / 122+ tok/s`** | **100% GPU** |
| **Q8 KV Decode (`53K`, `0013`)** | `256K` | **`q8_0/q8_0`**, `ncmoe=0` | `85.7 tok/s` *(pre-0005)* | **`113.5 tok/s`** (`19.5 GiB`) | **`+32.4%`** |
| **Half-Million Decode (`53K`, `0013`)** | `512K` | `q4_0/q4_0`, `ncmoe=0` | `80.3 tok/s` *(pre-0005)* | **`117.3 tok/s`** (`19.9 GiB`) | **`+46.0%`** |
| **Native 1M Decode (`53K`, q4 / Q8 KV)** | **`1M`** | `ncmoe=0`, `--qsa-kv-host` (`0018`) | `49.6 tok/s` *(pre-0005)* | **`120.2 / 118.4 tok/s`** (`20.9 GiB`) | **`2.42×` (`Q8 ≈ q4`!)** |
| **Zero-Draft Code (Fused MTP-1 + GPU `t=1`, `0024`)** | `128K` | `q4_0/q4_0`, `8K` SL + GPU sampler | `115.9–126.3 t/s` *(t=1 pre-0024)* | **`184.0–189.8` (`t=1`)** / **`210.8` edit** | **`+59–64%` (`t=1`!)** |
| **Built-in One-Sync `MTP-3*` (`0031–0034`, `32K` SL, `0` extra VRAM)** | `128K` | `q4_0/q4_0`, `N=1..4` megakernels | `141.7 tok/s` *(stock)* | **`249.1` (`t=1`)** / **`293.6` edit** / **`217.3` @ 53K!** | **`2.07×` edit (`249` `t=1`!)** |
| **Built-in `ngram-mod,draft-mtp*` (`0026`, `n=3`)** | `128K` | `q4_0/q4_0`, `0` extra draft file! | `141.7 tok/s` *(stock)* | **`213.5` fresh / `546.6–568.1` edit** / **`219.3` `t=1`** | **`4.01×` edit!** |
| **D-MTP + 16K Shortlist + `0025` `N=8` (`n=5 / n=7`)** | `128K` | `dmtp BF16` + `16K` SL (`20.6 GiB`) | `141.7 tok/s` *(stock)* | **`395.5` edit** / **`183.5` fresh (`n=5`)** | **`2.79×` edit!** |
| **Dual-Stream `T=1` & `Loop v3.0 T=3` (`0025–26`, `-np 2`)** | `128K–512K` | `ncmoe=0`, `N=2` + multi-stream split | `203.8` / `113.0` *(pre-0025)* | **`210.8` (`T=1`)** / **`116.2–117.0` (`Loop T=3`)** agg | **`+3.5%` + `1.5×` pp!** |
| **Work Setup (`512K Q8/Q8 + Q8 Idx + 2× Loop T=3 + MTP-3*`, `0031–0034`)** | **`512K`** | `ncmoe=0`, `N=1..4` megakernels (`20.9 GiB`!) | `77.2` 1s / `109.8` 2s *(spill-free base)* | **`133.4` 1s (`t=1`) / `206.2` 2s mix** · **`175.6` edit** · **`136.9` @ 53K!** | **`+73–127%` & `-2.6 GiB`!** |
| **Swift Work (`512K Q8/Q8 + Q8 Idx + 2× + One-Sync MTP-3`, `0031–0034`)** | **`512K`** | `ncmoe=0`, `Swift-Qwen4` (`20.5 GiB`!) | `175.2` 1s / `227.8` edit *(0028)* | **`212.8` 1s (`t=1`)** · **`270.0` edit** · **`232.4` 2s mix** · **`211.1` @ 53K!** | **`+21.5%` 1s & `211` @ 53K!** |
| **Loop4-HC v3.0 `T=3` (`Depth-AttnRes`, `0020`)** | `128K` | `--qwen4-loop-decode-only` | `77.1 tg / 1,636 pp` *(v4)* | **`81.0 tg` / `2,451 pp`** (`19.5 GiB`) | **`1.50×` prefill!** |
| **Looped-Qwen4 `T=3` + Fixed MTP-2** | `128K` | `q4_0/q4_0`, `ncmoe=0` | `72` eff. layers, `75%` acc | **`121.5 tok/s`** (thinking) | **`+57.6%` vs base `T=3`** |
| **Multi-Agent `4×` Streams (`256K` / `512K`)** | `256K` / `512K` | `ncmoe=0`, `--qsa-kv-host` (`0011`) | `129.5 tok/s` *(solo)* | **`322.2 / 317.9 tok/s`** agg | **`19.3 / 19.9 GiB` VRAM!** |
| **Multi-Agent `4×` Streams (`1M` Unified!)** | **`1M`** | `ncmoe=0`, `--qsa-kv-host` (`0011`) | `129.5 tok/s` *(solo)* | **`300.2 tok/s`** agg (`75` ea) | **`21.0 GiB` VRAM!** |
| **Multi-Agent `2×` / `4×` (`Looped T=3`)** | `128K` | `ncmoe=0` / `ncmoe=4` | `77.1 tok/s` *(solo)* | **`124.7 / 175.8 tok/s`** agg | **`62.3 / 44.0` ea** |

**Correctness & ISA Gates (100% Pass):**
- **Perplexity:** `2.039` (stock) vs `2.039` (custom) — **`0.0000%` delta** (`+0.17%` at 24K long-context PPL, inside `±0.010` noise).
- **Greedy Decode Parity:** Base, MTP-2, and MTP-3 outputs match stock **byte-for-byte**.
- **Long-Context Recall:** 53K sparse needle (`0x7900XTX_A3B_42`) recalled accurately at **`53K`**, **`256K` (`q4/q4` & `q8/q8`)**, **`512K`**, **`1,048,576` (1M)**, and **`128K` with Looped-Qwen4 `T=3`** (`1,636 tok/s` 53K prefill, `70.1 tok/s` decode, 0 CPU graph splits).
- **RDNA 3 ISA (`rga.exe` / `gfx1100`):** Every new and modified shader passes with **`VGPR_SPILLS = 0`** and **`SCRATCH_MEM = 0`** (including `top_k_cells.comp` at 17 VGPRs / 100% occ, `mul_mat_vec_q6_k_hc_pre.comp` at 53 VGPRs / Wave32 100% occ, `mul_mat_vec_id_iq4_xs_q8_1_f32_glu` dropping `124 → 40` VGPRs / `31.2% → 100%` occ, `sigmoid_mul_add.comp` at 5 VGPRs / 100% occ, and `lightning_indexer_cm1.comp` at 190 VGPRs / 18.9 KiB LDS).

---

## Daily-Driver Server Profiles & Memory Budget (`128K` → `1M`)

On Windows 11, an RX 7900 XTX (`24 GiB` physical GDDR6) exposes **`~23.1 GiB` (`~23,600 MiB`) of usable WDDM dedicated VRAM**. A typical coding desktop (Windows DWM + T3 Code + Discord + browser/video) uses **`~2.4–3.2 GiB`** of VRAM on its own.

> **Why VRAM headroom matters:** Crossing the `~23.1 GiB` WDDM budget causes silent driver eviction to shared system RAM over PCIe, collapsing decode speed from **`~130–164 tok/s` down to `~28–30 tok/s`**.

Both launchers (`scripts/start_qwen4_tailnet.cmd` and `scripts/start_qwen4_server.cmd`) sample live Windows WDDM VRAM on startup, use `--load-mode none` (eliminating OS mmap bloat), automatically load the `Q8_0` Engram PLE table in DDR5 (`0` extra VRAM), and support six calibrated profiles:

| Profile | Context | KV Cache (`Vulkan0_SysMem`) | Spec / Offload | Measured VRAM | Est. RAM* | Prefill | Decode | Best For |
|---|---|---|---|---:|---:|---:|---:|---|
| **`safe`** | `128K` | `q4_0/q4_0` | **`ncmoe=0`**, MTP off | `~19.4 GiB` | `~35 GB` | `~2,544 t/s` | `~134 t/s` | Ultra-safe daily driver (`~3.7 GiB` headroom) |
| **`balanced`** | `128K` | `q4_0/q4_0` | **Fused MTP-1 + Shortlist**, **`ncmoe=0`** | `~20.0 GiB` | `~35 GB` | `~2,544 t/s` | **`183–201 t/s`** | Fastest zero-draft coding (`~3.1 GiB` headroom!) |
| **`max` / `256k`** | **`256K`** | `q4_0/q4_0` | **`ncmoe=0`** (100% GPU) | `~19.5 GiB` | `~36 GB` | **`~2,650 t/s`** | **`~115–134 t/s`** | Full-GPU 256K |
| **`256k-q8`** | **`256K`** | **`q8_0/q8_0`** (`idx=q4_0`) | **`ncmoe=0`** (100% GPU) | `~19.5 GiB` | `~38 GB` | **`2,326 t/s`** | **`113.5 t/s`** | Zero-KV-quant 256K at 100% GPU |
| **`512k`** | **`512K`** | `q4_0/q4_0` | **`ncmoe=0`** (100% GPU) | `~19.9 GiB` | `~38 GB` | **`2,621 t/s`** | **`117.3 t/s`** | Half-million token repos at 100% GPU |
| **`1m`** | **`1M`** | `q4_0/q4_0` | **`ncmoe=0`** (100% GPU!) | `~20.9 GiB` | `~41 GB` | **`2,802 t/s`** | **`120.2 t/s`** | Native `1,048,576` context, ZERO MoE offload! |
| **`1m-q8`** | **`1M`** | **`q8_0/q8_0`** (`idx=q4_0`) | **`ncmoe=0`** (100% GPU!) | `~20.9 GiB` | `~43 GB` | **`2,491 t/s`** | **`118.4 t/s`** | Zero-KV-quant `1M` native context (~98.5% of q4 speed!) |
| **`agents`** | **`256K`** | `q4_0/q4_0` unified | **`-np 4`**, **`ncmoe=0`**, `-b 512` | **`~19.3 GiB`** | `~36 GB` | `~2,500 t/s` | **`322 t/s` agg** (`81` × 4) | 2 threads + 2 subagents (`3.8 GiB` headroom!) |
| **`agents-512k`** | **`512K`** | `q4_0/q4_0` unified | **`-np 4`**, **`ncmoe=0`**, `-b 512` | **`~19.9 GiB`** | `~38 GB` | `~2,500 t/s` | **`318 t/s` agg** (`80` × 4) | Heavy 4-agent workflows (`~128K` avg/agent) |
| **`agents-1m`** | **`1M`** | `q4_0/q4_0` unified | **`-np 4`**, **`ncmoe=0`**, `-b 512` | **`~21.0 GiB`** | `~41 GB` | `~2,500 t/s` | **`300 t/s` agg** (`75` × 4) | 4 parallel agents sharing `1,048,576` context! |

*\*RAM includes the **20.5B `Q8_0` Engram PLE table (`21.76 GB`)** pinned in DDR5 (`-ot per_layer_token_embd=CPU`, **14× lower RMSE** than `IQ4_NL`: `0.0053` vs `0.0758`, **0 VRAM**) plus prompt prefix cache (`8–12 GiB`) and `--qsa-kv-host` sparse QSA K/V (`1.4–10.6 GiB`). Multi-slot note: after Patch `0011`'s unified `kpool` fix, each extra `-np` slot adds only `~52 MiB` VRAM on `T=1` (down from `~450 MiB`); plain `T=1` is faster than MTP-2 at `>=2` streams (so launchers auto-disable MTP when `-Parallel >= 2`), and `--kv-unified` must fit all simultaneously active agents' contexts or `llama-server` cancels active slots.*

### Quick Start

```powershell
# Auto-select best spill-free profile (max -> balanced -> safe) over Tailnet
.\scripts\start_qwen4_tailnet.cmd

# Force a specific context / quality tier or multi-agent concurrency profile
.\scripts\start_qwen4_tailnet.cmd -Profile balanced
.\scripts\start_qwen4_tailnet.cmd -Profile 256k -Parallel 2
.\scripts\start_qwen4_tailnet.cmd -Profile agents            # 4 parallel slots, 256K unified KV
.\scripts\start_qwen4_tailnet.cmd -Profile agents-512k       # 4 parallel slots, 512K unified KV
.\scripts\start_qwen4_tailnet.cmd -Profile 256k-q8
.\scripts\start_qwen4_tailnet.cmd -Profile 512k
.\scripts\start_qwen4_tailnet.cmd -Profile 1m
.\scripts\start_qwen4_tailnet.cmd -DryRun

# Localhost-only equivalent (127.0.0.1:8080)
.\scripts\start_qwen4_server.cmd -Profile 256k

# Toggle ON D-MTP block-diffusion drafting (182.9 fresh / 351.2 edit at n=5; 381.9 edit at n=7)
.\scripts\start_qwen4_tailnet.cmd -Dmtp
.\scripts\start_qwen4_tailnet.cmd -Dmtp -DmtpDraftMax 7

# Toggle ON UkisAI Swift-Qwen4-35B-A3B (IQ4_XS + Swift Q8_0 PLE; -50.5% think tokens, 1.83x faster wall-clock @ high)
.\scripts\start_qwen4_tailnet.cmd -Swift -Profile balanced -MtpDraftMax 3 -GpuTokenEmbd
.\scripts\start_qwen4_swift_work.cmd                                 # 512K Q8_0/Q8_0, -np 2, One-Sync MTP-3 (20.3 GiB, 213 1s / 232 2s)
.\scripts\start_qwen4_swift_work.cmd -ReasoningEffort xhigh          # Optional xhigh eval effort

# Toggle ON Loop4-HC v3.0 (Depth-AttnRes + Prompt-Split: 2,451 pp / 81.0 tg, 19.5 GiB)
.\scripts\start_qwen4_tailnet.cmd -LoopV3 -LoopDecodeOnly

# Toggle ON Looped-Qwen4 v4 recurrent depth (T=3 default: +18.33 pp LiveCodeBench v6)
.\scripts\start_qwen4_tailnet_loop.cmd
.\scripts\start_qwen4_tailnet_loop.cmd -LoopDepth 2          # Faster T=2 (~97 tok/s base)
.\scripts\start_qwen4_tailnet_loop.cmd -LoopCd 0.15          # T=3 + LoopCD-Hidden
.\scripts\start_qwen4_server_loop.cmd                        # Localhost Looped T=3
```

*(Use the `.cmd` wrappers on Windows so PowerShell's default Restricted execution policy is bypassed cleanly. Pass `-Dmtp` (`-DmtpDraftMax 5|7`) for D-MTP block-diffusion drafting, `-DFlash2` for external `dflash2-Qwen4-35B-A3B-Q8_0.gguf`, or `-LoopV3 -LoopDecodeOnly` / `-Loop` to toggle [Loop4-HC v3.0 / Looped-Qwen4](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) on or off — zero overhead when off. Convert safetensors via `python scripts/convert_qwen4_loop_gguf.py` or `python scripts/convert_qwen4_dmtp_gguf.py`.)*

---

## What Changed: The 34-Patch RDNA 3 Optimization Series

The custom `llama.cpp` fork (`rdna3-qwen4-opt`, based on `ggml-org/llama.cpp` commit `0570c97`) is exported cleanly in [`patches/`](patches/):

1. **[`0001`](patches/0001-vulkan-rdna3-qwen4-sparse-QSA-prefill-direct-q8_0-in.patch)** — Sparse QSA prefill (`N > 8`, top-2051 cells), skip full-cache F16 KV dequant, direct `q8_0` pooled-key read in `lightning_indexer.comp`, single-dispatch radix `TOP_K`.
2. **[`0002`](patches/0002-vulkan-rdna3-qwen4-Wave32-short-K-Q6_K-batched-MTP-M.patch)** — Wave32 short-K `Q6_K` (`K=256`) half-wave matvec, single-dispatch batched MTP `MUL_MAT_ID` with token-aware router fusion, 2-col `Q8_0` fix.
3. **[`0003`](patches/0003-vulkan-rdna3-qwen4-HC_POST_SIGMOID-MUL_MAT_SCALE-GDN.patch)** — Kernel fusions cutting GPU dispatches/tok by **21%** (`1,974 -> 1,556`): `HC_POST_SIGMOID`, `MUL_MAT_SCALE`, `Q6_K+SiLU`, `RMS_NORM_MUL_SIGMOID_MUL`, GDN in-place state write, Win32 `max_nodes_per_submit = 400`.
4. **[`0004`](patches/0004-vulkan-rdna3-qwen4-Wave32-indexed-Q4_K-K-512-full-su.patch)** — Wave32 indexed `Q4_K × Q8_1` (`K=512`, `Waitcnt 270 -> 119`, `+75` VOPD pairs), full-subgroup guard on short `Q6_K`, GDN state-elision safety guards.
5. **[`0005`](patches/0005-vulkan-rdna3-qwen4-pinned-MoE-cache-maps-scales-idle.patch)** — **Zero-stall Vulkan MoE cache (`+19–25%` decode at 256K–1M):** pinned `Vulkan_Host` slot maps & scales (eliminating per-layer staging fences), idle ReBAR mapped readback for small router IDs, batched multi-region disjoint expert uploads, `VK_KHR_maintenance9` / concurrent queue sharing, and `GGML_VK_PERF_LOGGER=1` sync fix.
6. **[`0006`](patches/0006-vulkan-rdna3-qwen4-GGML_OP_TOP_K_CELLS-direct-sparse.patch)** — **`GGML_OP_TOP_K_CELLS` (`-939 MiB` VRAM at 1M):** builds the sorted ≤2,051-cell list directly in LDS (`17 VGPRs`, `100%` occupancy) for sparse Flash Attention, eliminating the dense `[n_kv, n_tok]` f16 QSA mask (`256 MiB / 512 MiB / 1 GiB`) and compaction double-scan — freeing 2–3 `-ncmoe` layers at `512K` & `1M`.
7. **[`0007`](patches/0007-vulkan-rdna3-qwen4-key-stationary-CM1-WMMA-lightning.patch)** — **Key-stationary CM1 WMMA `lightning_indexer_cm1.comp` (`4.7×` faster: `18.84 -> 4.00 ms` at 128K, Wave64, `0` spills)** plus tuned `3×/4×` sparse QSA crossover (`+16.8%` on 53K prefill at 256K, `+9.0%` at 1M).
8. **[`0008`](patches/0008-qwen4exp-backport-upstream-MTP-nextn.hnorm-full-widt.patch)** — Backported upstream Qwen4 MTP fixes (`#33778` full `hc*n_embd` `nextn.hnorm` + `#33702` 2D `mtp_eh_proj`), pushing coding decode to **`164.4 tok/s`** (`MTP-2`) and **`150.5 tok/s`** (`MTP-3`).
9. **[`0009`](patches/0009-qwen4exp-opt-in-Looped-Qwen4-v4-recurrent-depth-qwen.patch)** — **Opt-in Looped-Qwen4 `v4` recurrent depth (`--qwen4-loop`, `--qwen4-loop-cd`, `--qwen4-loop-cd-ref`):** loops middle 16 layers (`L12..27`) for `T=2` or `T=3` passes via a `22.8 MiB` pure-recurrence GGUF sidecar (`delta_rms_match`, 4-stream `WorkspaceEntry` + `L15/19/23/27` cross-pass mixers, distinct virtual QSA KV/indexer & GDN state slots, 0 CPU splits, `0.8%` loop-op overhead, stacks with Fixed MTP-2 at **`121.5 tok/s`** reasoning; bit-exact zero-overhead when omitted).
10. **[`0010`](patches/0010-vulkan-qwen4-qsa-kv-host-GPU-accessible-Vulkan0_SysM.patch)** — **`--qsa-kv-host` (`Vulkan0_SysMem` sparse host-backed QSA KV):** adds a non-`DEVICE_LOCAL` GPU-accessible Vulkan system-RAM buffer type (`Heap[0]` DDR5) strictly for Qwen4's sparse QSA K/V cache (`5.6 GiB @ 1M q4_0`, `10.6 GiB @ 1M Q8_0`), keeping all 40 MoE layers (`ncmoe=0`), indexer, GDN, and rotations in VRAM (`FLASH_ATTN_EXT` costs only `779 µs` total across 10 layers at `1M` -> **`+90%` prefill & `+60%` decode at `1M`**, `0.0000%` PPL delta, byte-exact greedy decode!).
11. **[`0011`](patches/0011-qwen4exp-fix-unified-kpool-reserve-bloat-515-MiB.2.7.patch)** — **Unified `kpool` reserve fix (`-515 MiB` @ `1M`, `-2.7 GiB` @ `256K -np 4`) + `--idx-type`:** stops over-reserving `n_new` and multiplying unified pools by `n_seq_max`, and decouples the QSA indexer quant (`--idx-type q4_0`) from `-ctk q8_0` -> unlocks **`1M Q8_0/Q8_0` (`2,313 pp` / `100.9 tg`, `20.9 GiB`)** and **`1M -np 4` (`300.2 tok/s` agg, `21.0 GiB`)** all at **`ncmoe=0`!**
12. **[`0012`](patches/0012-vulkan-rdna3-qwen4-fuse-Q6_K-hc_up-DSV4_HC_PRE-and-G.patch)** — **Fused `Q6_K` `hc_up` + `DSV4_HC_PRE` (`-80` dispatches, `684 -> 407 µs`, Wave32 100% occ) & Fused `GDN` Pre-Ops (`q/k` L2-norm + `beta` sigmoid + `gate` softplus-mul inside scan, `-210` dispatches, `775 -> 244 µs`):** cuts 1M decode dispatches **`1,828 -> 1,538` (`-15.9%`)** and GPU kernel time **`10,171 -> 9,098 µs` (`-10.6%`)**, lifting `0K tg128` to **`139.8 tok/s`** and `128K tg128` to **`119.1 tok/s`**.
13. **[`0013`](patches/0013-vulkan-rdna3-qwen4-fuse-routed-MoE-IQ4_XS-GLU-31-100.patch)** — **Fused Routed MoE `MUL_MAT_ID_VEC_GLU` (`IQ4_XS × Q8_1`, `124 -> 40` VGPRs, `31.2% -> 100%` Wave64 occ, `-80` dispatches) & Shared-Expert `SIGMOID_MUL_ADD` (`5` VGPRs, `249 -> 81 µs`, `-40` dispatches):** cuts `1M` dispatches to **`1,427`** (`-401` vs `0011`, `-22%`) and pushes decode to **`143.2 tok/s`** (`0K`), **`121.5 tok/s`** (`128K`), **`113.5 tok/s`** (`256K Q8_0`), **`117.3 tok/s`** (`512K q4_0`), and **`113.9 / 105.8 tok/s`** (`1M q4_0 / Q8_0`).
14. **[`0014`](patches/0014-vulkan-rdna3-qwen4-fuse-HC_POST-RMS_NORM-F32-Q8_0-GL.patch)** — **Dual-output `HC_POST_SIGMOID_RMS_NORM` (`13` VGPRs, `100%` occ, `-78` disp, `658 -> 288 µs`), F32 `Q8_0` shared-expert `MUL_MAT_VEC_F32_GLU` (zero `Q8_1` barrier, `-80` disp), & `SIGMOID_DOT_MUL_ADD` (`14` VGPRs, `-40` disp):** slashes `1M` dispatches **`1,427 -> 1,238`** (`-590` vs `0011`, `-32.3%`) & GPU kernel time **`8,251 -> 7,474 µs` (`-9.4%`)**, lifting decode to **`145.4 tok/s`** (`0K`, `+17.4%` vs stock), **`122.3 tok/s`** (`128K`, `+28.7%` vs stock), and **`114.2 tok/s`** (`1M q4_0`), with `0.0000%` PPL delta and byte-exact greedy decode!
15. **[`0015`](patches/0015-vulkan-rdna3-qwen4-ramp-up-submit-dual-tile-IQ4_XS-G.patch)** — **Ramp-up command submit (`32 -> 160 -> 400`), Dual-Tile Load-Overlapped Routed MoE `IQ4_XS` GLU (`rows=2`, `47` VGPRs, `100%` Wave64 occ, Waitcnt `238 -> 123`, `790 -> 701 µs`), & 2×-Wave `Q6_K_HC_PRE` (`57` VGPRs, `100%` Wave32 occ, Waitcnt `49 -> 25`, `407 -> 386 µs`):** smashes **`151.1 tok/s`** (`0K`, **`+22.0%`** vs stock), **`127.8 tok/s`** (`128K`, **`+34.5%`** vs stock), and **`117.8 tok/s`** (`1M q4_0`, **`2.38×`** pre-0005) with `0.0000%` PPL delta, byte-exact greedy decode, and `0` VGPR spills!
16. **[`0016`](patches/0016-vulkan-fused-MUL_MAT_TOPK_MOE-router-topk-and-fast-C.patch)** — **Fused MoE Router + TopK (`MUL_MAT_TOPK_MOE`, `51` VGPRs, `0` spills, `0 B` LDS, `-40` dispatches, `482.6 -> 337.1 µs`) & Fast Stateless CPU `record`/`elide` (empty-view fast-skip, integer-range hazard tracking, single-pass elision candidate collection):** cuts `1M` dispatches to **`1,198`** (`-630` vs `0011`, `-34.5%`) and lifts decode to **`154.7 tok/s`** (`0K`, **`+24.9%`** vs stock) and **`129.7 tok/s`** (`128K`, **`+36.5%`** vs stock) with `0.0000%` PPL delta and byte-exact greedy decode!
17. **[`0017`](patches/0017-vulkan-rdna3-qwen4-fixed-shape-Q5_K-Q4_K-IQ4_XS-GEMV.patch)** — **Fixed-Shape `0`-Spill RDNA 3 GEMVs (`Q5_K K=2048` `43` VGPRs / Waitcnt `23`, `Q4_K K=512` Wave32 `53` VGPRs / Waitcnt `31`, routed `IQ4_XS` GLU `K=2048` `30` VGPRs / Waitcnt `87`), Hoisted QSA `FILL`s (`-18` disp), Final-Head `Q6_K_HC_PRE` (`il >= -1`, `-7` disp), & Single-Token WDDM Submit Ramp:** cuts `1M` dispatches to **`1,168`** (`-660` vs `0011`, `-36.1%`), jumps **`1M` prefill to `2,781 tok/s` (`2.42×`)**, **`1M` decode to `119.4 tok/s` (`2.41×`)**, and lifts `draft-mtp (n=2)` by `+5.8 tok/s` fresh (`160.8 tok/s`) / **`198.5–201.3 tok/s`** on code edits, with `0.0000%` PPL delta and byte-exact greedy decode!
18. **[`0018`](patches/0018-vulkan-rdna3-qwen4-generation-tagged-VRAM-QSA-row-mi.patch)** — **Generation-Tagged VRAM QSA Row Mirror for `--qsa-kv-host` (`qsa_mirror_plan` `8` VGPRs, `qsa_mirror_update` `10` VGPRs, `flash_attn_cm1_mirror` `131–132` VGPRs, `0` spills, lazy `23.1 MiB` `q4_0` / `43.1 MiB` `q8_0` VRAM):** caches the hot top-2051 sparse QSA KV rows in GDDR6 across adjacent tokens with exact `SET_ROWS` slot invalidation & bulk generation bumps — cuts `1M Q8_0` `FLASH_ATTN_EXT` from **`1,098 → 801 µs` (`1.37×`)**, lifting **`1M Q8_0` steady decode to `118.4 tok/s`** (`+12.6 tok/s` vs `0013` `105.8`, within `1.5%` of `q4_0`!) and pushing **`1M q4_0` past `120.2 tok/s`** (`2,802 tok/s` prefill), with `0.0000%` PPL delta and byte-exact 128-token match!
19. **[`0019`](patches/0019-qwen4exp-vulkan-one-sync-fused-MTP-1-blk.40-in-targe.patch)** — **One-Sync Fused MTP-1 (`blk.40` cached inside target KV, zero `ctx_dft`, zero catch-up decode) & Wide-Vocab `argmax_wide.comp` (`22 / 11` VGPRs, `0` spills, `100%` Wave64 occ, replaces serial `argmax.comp` for `ne0 >= 16384`):** appends `blk.40` directly onto the tail of `qwen4exp::graph` (`build_post_sampling()`), reusing target rollback/prompt-cache/QSA mirror automatically — lifts fresh C++ `draft-mtp (n=1)` from `157.8 → 172.8 tok/s` (host `token_embd`) and **`181.1 tok/s` fresh / `191.0 tok/s` edit** with `-ot ^token_embd\.weight$=Vulkan0` (`+23.4 tok/s` vs legacy `n=1`, `+20.2 tok/s` faster than legacy `MTP-2` `160.9`!), `0.0000%` PPL delta (`LLAMA_MTP_FUSED=0` to toggle)!
20. **[`0020`](patches/0020-qwen4exp-Loop4-HC-v3.0-Depth-AttnRes-Prompt-Split-qw.patch)** — **Loop4-HC v3.0 (`Depth-AttnRes` + Prompt-Split, `--qwen4-loop-prompt-passes` / `--qwen4-loop-decode-only`):** auto-detects `depth_attnres_v3` sidecars (`51` T2 / `66` T3 tensors, preserving `v4` compatibility), adds Prompt-Split (1-pass prefill mirroring K/V, indexer, conv, & GDN state into virtual pass slots) — lifts `T=3` short decode to **`81.0 tok/s`** and jumps 53K `128K` prefill **`1.50×`** (`1,636 → 2,451 tok/s`, exact `0x7900XTX_A3B_42` needle recall at `19.5 GiB` VRAM)!
21. **[`0021`](patches/0021-dflash-qwen4exp-D-MTP-draft-model-post_next_hc_mix-t.patch)** — **D-MTP Block-Diffusion Draft Model (`--spec-type draft-dmtp`):** full 111-tensor `dmtp-Qwen4-35B-A3B-BF16.gguf` loader & forward graph (4-stream HC, block-local conv, `T1` low-rank residual, 16-candidate selector, clipped SwiGLU, interleaved M-RoPE, inclusive SWA), `post_next_hc_mix` target taps `[0, 10, 20, 30, 39]`, and fused `(T1, h_MTP)` 7-token block drafting (`[A, T1, MASK×6]`, zero CPU splits on draft, `3.5 ms` draft time) — reaches **`372.9 tok/s`** (`260/267 = 97.4%` acc, byte-exact!) on code edits (`335.7` at `n=5`, `172.5` fresh at `n=3`)!
22. **[`0022`](patches/0022-vulkan-qwen4exp-lossless-session-hot-vocab-shortlist.patch)** — **Lossless Session Hot-Vocab Shortlist (`SPEC 2`, `mul_mat_vec_q6_k_shortlist.comp`, `52/71/87/105` VGPRs at `n=1/2/6/8`, `0` spills) & Targeted RDNA 3 `Q8_0` `N>=5` Spill Fix:** scores the fused `blk.40` draft `lm_head` over a fixed-shape `8,192`-slot hot shortlist (`4K` base + `4K` session tokens, target verify stays full `248,320` vocab -> **`185.0 tok/s` fresh / `200.8–201.2 tok/s` edit**, `+9.7 tok/s` edit, byte-exact!) and fixes `Q8_0` `rows=4` `464 B` scratch spills at `N>=5` (leaving `Q5_K`/`IQ4_XS` on `rows=4`) — rocketing D-MTP `n=7` from **`115.0 → 136.4 tok/s` fresh (`+18.6%`)** and **`309.7 → 370.1–372.9 tok/s` edit (`+20.5%`)**!
23. **[`0023`](patches/0023-dmtp-wire-lossless-session-hot-vocab-shortlist-16384.patch)** — **D-MTP Lossless Session Hot-Vocab Shortlist (`16,384` default = `12K` static + `4K` session, `LLAMA_DMTP_SHORTLIST=0|1`, `LLAMA_DMTP_SHORTLIST_SIZE`):** plugs `GGML_OP_MUL_MAT_ROWS` (`mul_mat_vec_q6_k_shortlist.comp`, `87` VGPRs at `n=6`, `0` spills, `splits = 1` zero CPU splits) directly into D-MTP's 6-slot draft `lm_head` & maps top-16 selector candidates back to global vocab IDs while target verify stays full `248,320` — slashes draft `lm_head` **`743.7 → 23.9 µs` (`31.1×`)** and `TOP_K` **`391.2 → 12.4 µs` (`31.7×`)**, lifting D-MTP `n=5` to **`182.9 tok/s` fresh / `351.2 tok/s` edit** (`100%` acc) and `n=7` to **`166.8 tok/s` fresh (`+22.0%`!) / `381.9 tok/s` edit** (`97.4%` acc, byte-exact, `20.62 GiB` VRAM)!
24. **[`0024`](patches/0024-vulkan-qwen4exp-GPU-top-k-top-p-temp-sampling-in-One.patch)** — **Stochastic GPU `top-k / top-p / min-p / temp` Sampling inside One-Sync Fused MTP-1 (`sample_top_k.comp`, `15` VGPRs, `0` spills, `24,248/24,248` CPU-vs-GPU test parity, `LLAMA_MTP_GPU_SAMPLE=0|1`):** uploads the host sampler's exact double-precision RNG draws into `build_post_sampling()` so `blk.40` receives the actual `temp > 0` sampled token in a single graph instead of speculating on `argmax` and missing ~64% of steps — rockets `temp=1.0, top_p=0.95, top_k=20` OpenCode thinking from **`115.9 → 189.8 tok/s` (`+63.8%`!)** and `temp=1.0` code edits from `202.6 → 218.3 tok/s` (100% byte-exact, `0.0000%` PPL)!
25. **[`0025`](patches/0025-vulkan-rdna3-multi-token-N-2.8-HC_PRE-HC_POST-fusion.patch)** — **Multi-Token `N=2..8` RDNA 3 Fusions (`mul_mat_vec_q6_k_hc_pre_n28.comp` Wave32 & `dsv4_hc_post_rms_norm_n28.comp` Wave64, all `49` RGA cases + `7` Wave32 checks = `0` spills / `0 B` scratch, `GGML_VK_N28_FUSIONS=0|1`):** extends our two biggest multi-token winners (`HC_PRE` + `HC_POST`, keeping experimental `ROUTED_GLU`/`ROUTER`/`SHARED_GLU`/`SHARED_DOT` opt-in after per-family live ablation) across `N=2..8` — lifts **Dual-Stream `T=1`** `203.8 → 210.8 tok/s` agg (`+3.5%`), **Dual-Stream `Loop4-HC v3.0 T=3`** `113.0 → 117.0 tok/s` agg (`+3.5%`), **Built-in Dec 7 `MTP-3*`** to **`198.5 tok/s` (`temp=1.0`!) / `256.3 tok/s` edit**, and **D-MTP `n=7` edit** from `371.9 → 395.5 tok/s` (`+23.5 tok/s`, byte-exact; `N=4` PPL `1.7434 → 1.7447`, `+0.07%` at `2.11×` faster pass time)!
26. **[`0026`](patches/0026-mtp-fast-GPU-resident-MTP-2.4-32K-shortlist-multi-st.patch)** — **Fast GPU-Resident Built-In MTP-2..4 + `32K` Lossless Shortlist + `ngram+mtp` GPU Sampling + Multi-Stream Loop Prompt-Split:** keeps target and recursive draft hidden rows on GPU in `ctx_dft` (skipping FFN/`lm_head` on catch-up, syncing same-buffer Vulkan copies, reading back 1 token ID/step, and defaulting to a `32,768`-entry lossless hot-vocab shortlist = `28K` static + `4K` live session ring; `LLAMA_MTP_FUSED=0` / `LLAMA_MTP_SHORTLIST=0` to opt out), enables Patch `0024` GPU `top-k/top-p/temp` sampling on `ngram-mod,draft-mtp`, and fixes `--qwen4-loop-decode-only` for multi-stream `-np 2..4` (`ubatch.n_seq_tokens > 1`) — rockets **Built-In `MTP-3*` (`0` extra VRAM!)** from `192.6 / 257.3 / 200.3` to **`210.2–215.1` fresh (`+11.7%`) / `286.2–288.6` edit (`+12.2%`) / `219.8 tok/s` `temp=1.0` (`+9.7%`) / `224.7 tok/s` at 53K sparse needle (`69/76` acc, exact recall!)**, **`ngram-mod,draft-mtp* (n=3)`** to **`213.5` fresh / `546.6–568.1` edit (`289/289`) / `219.3` `t=1.0`**, and **`Loop4-HC v3.0 T=3 -np 2` Prompt-Split** to `116.2 tok/s` agg (full `T=3` decode + `1.5×` prefill)!
27. **[`0027`](patches/0027-vulkan-RDNA-3-Wave32-INT8-CM1-prefill-specialization.patch)** — **RDNA 3 Wave32 INT8 CM1 Prefill Specializations (`Q5_K` + Low-M `Q8_0`, `0` spills, `0 B` scratch, `<= 32 KiB` LDS, `GGML_VK_PREFILL_OPT=0|1`):** audited Wave32 INT8 `VK_KHR_cooperative_matrix` prefill tiles for `ne11 ∈ [512, 1024]` (`Q8_0 M=260, K=8192` `32×64` + `split_k>=2` cutting GPU time `89.9 → 72.3 ms`, **`-19.6%` / `1.24×`**, and `Q5_K M=12288, K=2048` `64×64` cutting GPU time `161.6 → 150.3 ms`, **`-7.0%`**; dropped 3 regressing tile families after interleaved `A/B/A` + hardware-timer profiling) — lifts `llama-bench pp2048` by **`+1.30%` to `+1.53%`** (`3,599` @ `ub=512`, `3,956` @ `ub=1024`) and pushes **real 53K sparse prefill** to **`2,865.1 tok/s` (`ub=512`, `+1.46%`)** and **`3,271.5 tok/s` (`ub=1024`, `+1.65%`, `1.74×` stock!)**, `0.0000%` PPL delta, byte-exact greedy decode!
28. **[`0028`](patches/0028-qwen4exp-split-raw-indexer-keys-to-SysMem-compact-de.patch)** — **Split & Compact QSA Indexer (`-2.09 GiB` VRAM) + Lean MTP `ctx_dft` (`-550 MiB` VRAM, `LLAMA_QSA_COMPACT_IDX=0|1`):** moves 1×-width raw indexer keys to `Vulkan0_SysMem` (eliminating `18` `CONCAT` dispatches/step) and packs pooled keys into a compact `[128, n_cells/4 + pad]` `Vulkan0` buffer with generation-tracked O(1) slot reclamation (`2,448 → 306 MiB` at `512K` `Loop4-HC v3.0 T=3` `Q8_0` idx, `8×` denser L2/L3 stride), and caps MTP `ctx_dft` `n_ubatch=64` + `q4_0` draft indexer — supercharging `start_qwen4_work.cmd` (`512K` unified `Q8_0/Q8_0` KV + `Q8_0` idx + `Loop4-HC v3.0 T=3` + `-np 2` + `Fast MTP-3*`, `ncmoe=0`) to **`117.2 tok/s` 1s `t=1` (`+51.7%`) / `158.7` 1s edit (`+111.1%`) / `159.1` 2s `t=1` (`+44.9%`) / `164.6` 2s mix (`+63.1%`) / `116.6` @ 53K needle (`+74.8%`)** at **`20.74 GiB` VRAM** (`0.0000%` PPL delta, byte-exact)!
29. **[`0029`](patches/0029-examples-add-llama-dump-tensors-qx-oracle-v1-referen.patch)** & **[`0030`](patches/0030-dump-tensors-record-graph-src-view_src-links-per-dum.patch)** — **Oracle Tensor Dumper Tooling (`llama-dump-tensors`, no inference change):** writes `qx-oracle-v1` teacher-forced reference tensor dumps with FNV-1a checksums and graph `src`/`view_src` links for kernel parity verification.
30. **[`0031`](patches/0031-vulkan-RDNA-3-decode-megakernels-MoE-down-shared-GDN.patch)** — **3 RDNA 3 Decode Megakernels (`moe_down_shared_fuse.comp` Wave32 `50` VGPRs `0 B` LDS 100% occ, `gdn_mega_step.comp` Wave64 `77` VGPRs `1 KiB` LDS `queuefamilycoherent`, `qsa_qkv_prep.comp` Wave64 `19–20` VGPRs `0 B` LDS 100% occ; all `0` spills / `0 B` scratch; env toggles `GGML_VK_RDNA3_{MOE_DOWN_FUSE,GDN_MEGA,QSA_QKV_PREP}=0|1`):** cuts single-token decode dispatches by **`~740`/token** (`~1,168 → ~428`), lifting `0K T=1 tg128` from **`150.7 → 166.9 tok/s`** (**`+10.7%`**, **`+34.7%`** vs stock `123.9`), with `4.8e-8..2.4e-7` L0–L5 max_abs and 100% byte-exact 128-token greedy parity!
31. **[`0032`](patches/0032-speculative-true-one-sync-MTP-2.4-with-folded-KV-onl.patch)** — **True One-Sync `MTP-2..4` with Folded Accepted-Only KV-Only Catch-Up (`LLAMA_MTP_ONESYNC=0|1`, default ON, `0.00 GiB` extra VRAM):** folds `C` accepted-only `build_layer_attn_kv_only` catch-up tokens + `K=2..4` unrolled GPU-chained `blk.40` draft steps into **ONE** `ctx_dft` graph compute and **ONE** Vulkan fence sync (eliminating 3 of 4 WDDM syncs and `gf_res_prev` graph-realloc ping-pong) — stacked with `0031`, lifts **Base `128K MTP-3*`** to **`212.3` fresh / `249.1` `t=1` / `290.7` edit / `216.1` @ 53K**, **Base `512K Loop T=3` Work** to **`126.1` 1s `t=1` (`+7.3%`) / `167.1` edit (`+8.5%`) / `160.7` 2s mix (`+7.4%`) / `129.2` @ 53K (`+7.9%`)**, and **Swift `512K Q8_0` Work** to **`212.8` 1s `t=1` (`+21.5%`!) / `270.0` edit (`+18.5%`!) / `202.2` @ 53K (`+17.6%`!)** (100% byte-exact edit/needle, 62/62 `test-batch-alloc` pass)!
32. **[`0033`](patches/0033-vulkan-RDNA-3-prefill-stack-F16-CM1-GDN-BF16-F16-WMM.patch)** — **RDNA 3 Prefill Stack (7 hardware-verified kernels, all `0` spills / `<= 32 KiB` LDS):** (1) `BF16 → F16` CM1 WMMA (`ple_key` `12.1×`, `index_wq` `7.3×`, `ple_value` `10.5×`, `GGML_VK_BF16_F16_CM1=0|1`); (2) `mul_mmq_cm1.comp` `BK_STEP=2` for `Q5_K` + extended `Q8_LOW_M` (`ne11 >= 512`, `GGML_VK_MMQ_BK2=0|1`); (3) Wave32 `F16` CM1 Chunked GDN Prefill (`gated_delta_net_f16_cm1.comp`, `C=16, V=32, 110 VGPRs, 21.25 KiB LDS, 3 WG/CU`, `82.6 → 43.3 ms` = **`1.91×`**, `GGML_VK_GDN_F16_CM1=0|1`); (4) all-`N` `HC_POST_SIGMOID_RMS_NORM` (`2..65535`, `-158` disp); (5) fused `MUL_MAT_ID + MUL(route_w)` `Q4_K` CM1 (`30.5 → 6.8 ms`, `GGML_VK_PREFILL_MMID_MUL=0|1`); (6) fused `IQ4_XS` `gate+up+SwiGLU` CM1 (`mul_mmq_cm1_id_iq4_xs_glu.comp`, `117` VGPRs, `16.8 KiB` LDS, `149.7 → 129.7 ms`, `GGML_VK_PREFILL_MMQ_GLU=0|1`); (7) fused PLE dilated 1D depthwise conv + transpose + SiLU (`ple_dwconv_silu.comp`, `7` VGPRs, `100%` occ, `8.60 → 0.23 ms` = **`37.4×`**, `GGML_VK_RDNA3_PLE_DWCONV=0|1`) — rockets `pp2048` to **`3,994` (`ub=512`, `+16.4%`) / `4,573` (`ub=1024`) / `4,862 tok/s` (`ub=2048`, `+41.7%`!)** and **real 53K sparse prefill** to **`3,479.0 tok/s` (`15.3s`, `1.85×` stock `1,880`, `+40.5%` vs `0032`!)** with `-0.09%` PPL delta and exact 53K needle recall!
33. **[`0034`](patches/0034-vulkan-RDNA-3-N-1.4-decode-megakernels-sdot-MoE-down.patch)** — **`N=1..4` RDNA 3 Decode Megakernels + `v_dot4_i32_i8` MoE Down + `N=2..4` GLU Fusions (`0` spills / `0 B` scratch across all pipelines):** upgrades `moe_down_shared_fuse.comp` to `NUM_ROWS=4` + `N=1..4` with per-`vec4` in-register int8 quantization (`dotPacked4x8EXT`, `55` VGPRs, `100%` Wave32 occ, `GGML_VK_RDNA3_MOE_DOWN_SDOT=0|1`), splits `gdn_mega_step.comp` into branchless `N=1` (`244 µs`) + register-resident `N=2..4, n_seqs=1..4` (`74` VGPRs, `490 µs` for 30 layers), extends `qsa_qkv_prep.comp` to `N=1..4` (`20` VGPRs, `100%` occ), and enables routed + shared `GLU` fusion specifically for `N=2..4` (`GGML_VK_N24_{ROUTED,SHARED}_GLU=0|1`, leaving `N=5..8` D-MTP untouched) — lifting `pp64 ub=4` to **`472.8 tok/s` (`+3.9%`)**, **Base `512K Loop T=3` Work** to **`133.4` 1s `t=1` (`+5.8%`) / `175.6` edit (`+5.1%`) / `206.2` 2s mix (`+28.3%`!) / `136.9` @ 53K (`+6.0%`)**, **Base `128K MTP-3*`** to **`293.6` edit / `217.3` @ 53K**, and **Swift `512K Q8` Work** to **`211.1` @ 53K (`+4.4%`)**, with 100% byte-exact 128-tok greedy parity, `+0.22%` `ub=4` PPL, and 3/3 exact 53K needle recall!

### Reproducing the Fork from Upstream `llama.cpp`

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 0570c97
git checkout -b rdna3-qwen4-opt
git am ../patches/00*.patch
```

On Windows with the local portable `llvm-mingw` + Ninja + Vulkan SDK toolchain (`tools/`), configure with `-DGGML_VULKAN=ON` and `-D_WIN32_WINNT=0x0A00 -DNTDDI_VERSION=0x0A000000` (required for `CreateFile2` on MinGW).

---

## Tooling & Workflow (`scripts/`)

| Script | Purpose |
|---|---|
| `scripts/start_qwen4_work.{cmd,ps1}` | One-click unattended work launcher: `512K` shared `--kv-unified`, full `Q8_0/Q8_0` KV + compact `Q8_0` indexer (`0028`), GPU `token_embd`, `-np 2`, `-b 512`, `Loop4-HC v3.0 T=3` + One-Sync `MTP-3*` (`0031+0032`), `ncmoe=0` (`~20.7 GiB` VRAM, **`126.1` 1s `t=1` / `167.1` edit / `160.7` 2s mix**) |
| `scripts/start_qwen4_swift_work.{cmd,ps1}` | One-click Tailnet work launcher for **`ukisai/Swift-Qwen4-35B-A3B`** (`IQ4_XS` + Swift `Q8_0` PLE, `effort=high` default): `512K` shared `Q8_0/Q8_0` KV + compact `Q8_0` indexer, GPU `token_embd`, `-np 2`, One-Sync `MTP-3` (`0031+0032`), `ncmoe=0` (`20.31 GiB` VRAM, **`212.8` 1s `t=1` / `270.0` edit / `232.4` 2s mix**, **`-50.5%` think tokens / `1.83×` wall-clock speedup** vs Base) |
| `scripts/start_qwen4_tailnet.{cmd,ps1}` | Primary Tailnet/Headscale `llama-server` launcher (`auto/safe/balanced/256k/256k-q8/512k/1m/agents/agents-512k`, `-Swift`, `-ReasoningEffort`, `-Parallel`, `-Dmtp`, `-GpuTokenEmbd`, `-LoopV3 -LoopDecodeOnly`, `-Loop`, live WDDM check, `.api-key.txt`, auto `Q8_0` PLE) |
| `scripts/start_qwen4_tailnet_loop.cmd` | One-click Tailnet launcher with Looped-Qwen4 `T=3` enabled (`-Loop`; accepts `-LoopDepth 2`, `-LoopCd 0.15`, `-Parallel ...`, `-Profile ...`) |
| `scripts/start_qwen4_server.{cmd,ps1}` | Localhost (`127.0.0.1`) equivalent (`start_qwen4_server_loop.cmd` toggles `-Loop` on) |
| `scripts/bench_multi_agent.py` | Live multi-stream (`-np 2`/`-np 4`) SSE throughput, ITL stall-spike, RAM-cache restore, and unified KV-overflow stress benchmark |
| `scripts/convert_qwen4_loop_gguf.py` | Pure-Python stdlib converter from official `Looped-Qwen4-35B-A3B` `mlx/default_t{2,3}` safetensors to GGUF v3 sidecars |
| `scripts/rga_analyze.py` | Compiles `.comp` or inspects `.spv` via `glslc` + AMD RGA 2.15 (`gfx1100`): VGPRs, SGPRs, LDS, spills, Wave32/64 occupancy, ISA diff |
| `scripts/shader_gate.py` | Automated AutoKernel/AKO gate: build -> RGA check -> parity -> `llama-bench` + `GGML_VK_PERF_LOGGER=1` -> JSONL log |
| `scripts/verify_parity.py` | Perplexity (`<=0.5%` delta), byte-exact greedy decode, and 53K sparse needle recall vs `bin-stock/` |
| `scripts/parse_vk_perf.py` | Ranks `GGML_VK_PERF_LOGGER=1` Vulkan kernel timings by category and op |
| `scripts/vram_bench.py` | Hardened WDDM Dedicated/Shared VRAM sampler (UTF-8 stdio, `try/finally` child reaping, refuses concurrent `llama-*` runs) |
| `scripts/vk_hw_caps.py` | Queries live RX 7900 XTX Vulkan limits & `VK_KHR_cooperative_matrix` WMMA shapes |

For agent instructions, hardware limits, daily-driver constraints, and reverted shader dead ends, see [`AGENTS.md`](AGENTS.md) and [`CLAUDE.md`](CLAUDE.md).
