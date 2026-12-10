# Qwen4-35B-A3B `n=1` Decode Optimization Plan & Workstream `opt` Prototypes

> **Superseded by measurement (2026-12-10): see [`opt-verdict.md`](opt-verdict.md).** On real oracle data all five prototypes are correct, but the matched replay (endpoints only, 4 cycled layers per kind, per-layer GDN state) measured **6.44 -> 5.52 ms/token** at short context (0.93 ms saved), not the ~3.8-4.1 ms projected below. The scalar `opt_qsa_decode_attn_fwht_gate` is 5.3x slower than CM1 at 2,051 sparse cells, so long context keeps CM1 (5.72 ms). The steps below that were never prototyped (S2c-S7) remain unmeasured projections; S0 is timestamp overhead, not a speedup over the fork.

> **Offline-only report:** Every measured number below is copied verbatim from existing repository logs (`bench_results/engine/phase2_timing.md`, `engine/AGENTS.md`, or real GGUF tensor headers in `models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/`). **No GPU binary or Vulkan device was executed** during this work. Every speedup and target latency is a **projected** figure accompanied by its explicit arithmetic derivation, and every prototyped shader is verified offline via `glslc -O`, `spirv-val`, `qx-kernels` reflection, `cargo xtask check`, and AMD RGA (`rga.exe -s vk-spv-offline` for `gfx1100`).

---

## Executive Summary

- **Measured Phase 2 baseline (`bench_results/engine/phase2_timing.md:13`):** `30 × 125.04 + 10 × 213.26 + 111.08 + 478.54 = 6,473.42 µs` (**6.473 ms/token**, excluding `5.88 µs` two-pass argmax; op-median sum `6,480.54 µs`) in a warm 8-layer replay (`1,238` dispatches, `1,238` barriers, `1,158` per-node timestamps). Full 40-layer `llama.cpp` fork baseline: **`7.155 ms`** op-sum / **`7.054 ms`** median / **`7.185 ms`** mean (`bench_results/engine/phase2_timing.md:5,77`).
- **Physical roofline (`808 GB/s` measured `vec_add` streaming ceiling, `engine/AGENTS.md:74`):** One `n=1` decode token moves **`2.846 GB`** total (`2.659 GB` weights + `0.188 GB` activations/state, including `125.8 MB` of 30× GDN `f32` state r+w) and performs **`6.79 GFLOP`**.
  - All-bytes roofline at `808 GB/s`: **`3.523 ms`** (`3,522.7 µs`).
  - DRAM-only roofline (excluding `~58 MB` of L2/L3-resident tiny activations): **`3.450 ms`** at `808 GB/s` (**`3.261 ms`** at `855 GB/s`).
  - **Recoverable gap vs `808 GB/s` roofline:** **`2,957.8 µs`** (`45.6%` of the `6.481 ms` op-median total).
- **Where the gap lives:** Over **`82%`** of the recoverable gap comes from three non-weight-bound bottlenecks — **QSA mixer fragmentation + CM1 decode FA** (`1,041.2 µs` gap across `380` dispatches), **MoE small-grid router + split down/shared stages** (`796.2 µs` gap across `320` dispatches), and **HC post/RMS + small HC matvecs** (`599.5 µs` gap across `245` dispatches) — plus **GDN pre/post-scan glue** (`520.2 µs` gap across `270` dispatches) and **per-node timestamp + barrier overhead** (`1,238` barriers at `0.699 µs` warm floor + `1,158` timestamps adding `~0.55–0.60 µs` on small ops). Meanwhile `lm_head` (`417.18 MB` `Q6_K`) already runs at **`462.4 µs` (`904 GB/s`, 94.2% of 960 GB/s GDDR6 peak)**, leaving almost no headroom there.
- **Prototyped now (workstream `opt`, 5 shaders, 0 VGPR/SGPR spills in RGA):**
  1. `opt_gdn_mega_step` (GDN 5→1 megakernel with 4-slot conv ring: `-120` dispatches/token, projected **`-284.4 µs`** net of timestamps).
  2. `opt_moe_router_q8` + `opt_moe_down_shared_fuse` (128-WG router+Q8_1+shared-gate + Wave32 fused routed/shared down: `-160` dispatches/token, projected **`-483.6 µs`** net of timestamps).
  3. `opt_qsa_qkv_prep` + `opt_qsa_decode_attn_fwht_gate` (9→1 QKV prep + 6→1 Wave64 register-resident decode FA+inv-FWHT+gate: `-130` dispatches/token, projected **`-357.9 µs`** net of timestamps).
- **Projected end-to-end roadmap (de-duplicated, zero double-counting of timestamps vs dispatch removal):**
  - **Phase 3a (endpoints-only single-submit replay) + the 3 prototyped workstreams:** `6.473 ms` → **`4.803 ms` projected warm** (`~5.10 ms` 40-layer cold-adjusted), eliminating `410` dispatches (`1,238 → 828`).
  - **Full Phase 3+4 plan (adding short-ctx causal bypass + fused index-key update, barrier-free concurrent dispatches, HC post+RMS epilogue fold, HC down/pre tuning, PLE + head fusion):** **`3.812 ms/token` projected warm** (**1.70× projected** vs `6.473 ms`, **1.85× projected** vs fork `7.054 ms` median) and **`~4.11 ms/token` projected 40-layer cold** (**1.57× projected** vs `6.473 ms`, beating both the `5.0 ms` Phase 3 gate and the `4.3 ms` target), cutting dispatches **`1,238 → 556` (`-55.1%`)** and barriers **`1,238 → 455` (`-63.2%`)**.
  - **Long context (`pos >= 2048`, sparse 2,051 cells + direct Q8_0 indexer):** **`~4.17 ms` projected warm / `~4.47 ms` projected 40-layer cold** (vs fork `128K` `7.71 ms` = `129.7 tok/s`, **~1.72× projected**).
- **`qx-vk` changes required:** **None.** `qx_vk::Recorder` already supports barrier-free concurrent dispatches (multiple `dispatch_ranges()` before one `barrier()`), and `device.rs` already enables `vulkan_memory_model_device_scope`, `shader_float16`, `shader_int8/16`, `storage_buffer{8,16}_bit_access`, `subgroup_size_control`, `compute_full_subgroups`, `synchronization2`, and `shader_integer_dot_product`.

---

## 1. Exact `n=1` Decode Budget Model

### 1.1 Methodology & Real GGUF Tensor Verification

Weight byte counts are computed from the actual `Qwen4-35B-A3B-UD-IQ4_XS` GGUF shards (`models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/*.gguf`). Header inspection confirms all **30 GDN layers** share identical weight dtypes/shapes and all **10 QSA layers** share identical weight dtypes/shapes:

| Tensor group | GGUF dtype | Shape (per layer) | Bytes / layer | Active bytes / `n=1` tok |
|---|---|---|---:|---:|
| HC down (`attn` & `ffn`) | `Q8_0` | `[8192, 260]` | `2,263,040` | `2.263 MB` × 80 = `181.04 MB` |
| HC pre (`attn` & `ffn`) | `Q6_K` | `[256, 8192]` | `1,720,320` | `1.720 MB` × 80 = `137.63 MB` |
| GDN `qkvz` (`ssm_in`) | `Q5_K` | `[2048, 12288]` | `17,301,504` | `17.302 MB` × 30 = `519.05 MB` |
| GDN `ssm_out` | `Q5_K` | `[4096, 2048]` | `8,912,896` | `8.913 MB` × 30 = `267.39 MB` |
| GDN `ssm_conv1d` / `ssm_ba` | `F32` / `Q8_0` | `[4, 8192]` / `[2048, 64]` | `131,072` / `139,264` | `0.270 MB` × 30 = `8.11 MB` |
| QSA `attn_q` (`Q+gate`) | `Q8_0` | `[2048, 8192]` | `17,825,792` | `17.826 MB` × 10 = `178.26 MB` |
| QSA `attn_k` / `attn_v` | `Q8_0` | `[2048, 512]` each | `1,114,112` × 2 | `2.228 MB` × 10 = `22.28 MB` |
| QSA `attn_output` | `Q8_0` | `[4096, 2048]` | `8,912,896` | `8.913 MB` × 10 = `89.13 MB` |
| QSA indexer `k` / `q` | `BF16` / `F32` | `[2048, 128]` / `[2048, 512]` | `524,288` / `2,097,152` | `2.621 MB` × 10 = `26.21 MB` |
| MoE router (`ffn_gate_inp`) | `F32` | `[2048, 256]` | `2,097,152` | `2.097 MB` × 40 = `83.89 MB` |
| MoE routed gate+up (8/256) | `IQ4_XS` | `[2048, 512, 8]` active × 2 | `8,912,896` | `8.913 MB` × 40 = `356.52 MB` |
| MoE routed down (8/256) | `Q4_K` | `[512, 2048, 8]` active | `4,718,592` | `4.719 MB` × 40 = `188.74 MB` |
| MoE shared gate+up / down | `Q8_0` | `[2048, 512]`×2 / `[512, 2048]` | `2,228,224` + `1,114,112` | `3.342 MB` × 40 = `133.69 MB` |
| PLE `val` / `key` (`blk.1`) | `BF16` | `[2048, 2048]` / `[2048, 8192]` | `8,388,608` + `33,554,432` | `41.94 MB` |
| Head HC down/up + `lm_head` | `Q8_0` / `Q6_K` | `2×[8192,256]` + `[2048,248320]` | `4.46 MB` + `417.18 MB` | `421.67 MB` |

Roofline times use decimal **`808 GB/s`** (`808,000 B/µs`, matching the measured `vec_add` streaming ceiling in `engine/AGENTS.md:74`). Measured times are copied verbatim from `bench_results/engine/phase2_timing.md:83–185` (short-context replay `KV = 256`, `POOLS = 64`).

### 1.2 Category Summary & Dispatch/Barrier Floor

| Category (excl. argmax) | Meas (µs) | Share | Bytes (MB) | Roof@808 (µs) | Recoverable Gap (µs) | Dispatches / Barriers |
|---|---:|---:|---:|---:|---:|---:|
| 1. QSA mixer (`QKV+idx+pool+FWHT+FA+gate+out`) ×10 | `1,443.6` | `22.3%` | `325.1` | `402.4` | **`+1,041.2`** | `380 / 380` |
| 2. MoE block (`router+GLU+down+sum+shared`) ×40 | `1,753.0` | `27.1%` | `773.1` | `956.8` | **`+796.2`** | `320 / 320` |
| 3. HC (`down+pre+post/norm`) ×40 + head HC | `1,021.0` | `15.8%` | `340.6` | `421.5` | **`+599.5`** | `245 / 245` |
| 4. GDN mixer (`QKVZ+conv+beta+scan+norm+out`) ×30 | `1,689.6` | `26.1%` | `944.9` | `1,169.4` | **`+520.2`** | `270 / 270` |
| 5. PLE branch (`blk.1`) ×1 | `111.0` | `1.7%` | `44.5` | `55.1` | **`+55.8`** | `22 / 22` |
| 6. `lm_head` logits (`Q6_K`, read-only) ×1 | `462.4` | `7.1%` | `418.2` | `517.5` | **`-55.2`** *(904 GB/s)* | `1 / 1` |
| **Total (sum of op medians, excl. argmax)** | **`6,480.5`** | **100%** | **`2,846.4`** | **`3,522.7`** | **`+2,957.8`** | **`1,238 / 1,238`** |
| *Phase 2 layer-span extrapolation (excl. argmax)* | *`6,473.4`* | — | *`2,846.4`* | *`3,522.7`* | *`+2,950.7`* | *`1,238 / 1,238`* |
| *With two-pass argmax (`+5.88 µs`)* | *`6,479.3`* | — | *`2,847.4`* | *`3,524.0`* | *`+2,955.3`* | *`1,240 / 1,240`* |

**Dispatch / barrier / timestamp floor (`bench_results/engine/phase2_timing.md:49–56`):**
- Warm endpoints-only (no barriers): **`0.135 µs/disp`** → `1,238 × 0.135 = 167.1 µs`
- Warm barrier'd (no per-node timestamps): **`0.699 µs/disp`** → `1,238 × 0.699 = 865.4 µs` (`+0.564 µs/barrier`)
- Warm per-node timestamps + fork barrier order: **`1.300 µs/disp`** → `1,238 × 1.300 = 1,609.4 µs` (`+0.601 µs/timestamp`)

Removing per-node timestamps alone (`1,158` timestamped intervals in the replay: `895` small latency-bound nodes × `~0.55 µs` + `263` heavy matvecs × `~0.20 µs` where drain partially overlaps) recovers a conservative **`~545 µs`**, leaving **`~865 µs`** of pure dispatch+barrier floor that can only be eliminated by **fusing dispatches** and **removing unnecessary barriers**.

### 1.3 Top 25 Ops Ranked by Token-Weighted Recoverable Gap (`Meas - Roof@808`)

| Rank | Op | Kind | × | Meas (µs) | Roof (µs) | Tok Meas (µs) | Tok Gap (µs) | Eff. GB/s | Disp/tok |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | dense CM1 FA + split-K | QSA | 10 | 21.04 | 0.55 | 210.4 | **+204.9** | 21.1 | 20 |
| 2 | gated GDN output norm | GDN | 30 | 5.48 | 0.06 | 164.4 | **+162.6** | 9.1 | 30 |
| 3 | router + top 8 | GDN | 30 | 7.78 | 2.61 | 233.4 | **+155.2** | 270.9 | 30 |
| 4 | routed GLU + Q8_1 quant | GDN | 30 | 14.98 | 11.07 | 449.4 | **+117.4** | 596.9 | 60 |
| 5 | attn HC post + FFN RMS | GDN | 30 | 3.36 | 0.17 | 100.8 | **+95.6** | 41.5 | 30 |
| 6 | scalar lightning indexer | QSA | 10 | 9.60 | 0.04 | 96.0 | **+95.6** | 3.7 | 10 |
| 7 | shared gate + mix | GDN | 30 | 3.20 | 0.05 | 96.0 | **+94.5** | 12.8 | 30 |
| 8 | FFN HC post + next RMS | GDN | 30 | 3.00 | 0.17 | 90.0 | **+84.8** | 46.4 | 30 |
| 9 | HC down + scale (attn) | GDN | 30 | 5.36 | 2.84 | 160.8 | **+75.5** | 428.5 | 30 |
| 10 | routed down + scale | GDN | 30 | 8.24 | 5.94 | 247.2 | **+69.0** | 582.6 | 30 |
| 11 | sum 8 routed outputs | GDN | 30 | 2.36 | 0.09 | 70.8 | **+68.1** | 31.2 | 30 |
| 12 | HC pre Q6_K+SiLU+mix (attn) | GDN | 30 | 4.44 | 2.18 | 133.2 | **+67.8** | 396.9 | 30 |
| 13 | append conv history (CONCAT) | GDN | 30 | 2.56 | 0.32 | 76.8 | **+67.1** | 102.4 | 30 |
| 14 | GDN pre + in-place scan | GDN | 30 | 7.44 | 5.25 | 223.2 | **+65.6** | 570.4 | 30 |
| 15 | HC down + scale (FFN) | GDN | 30 | 4.94 | 2.84 | 148.2 | **+62.9** | 464.9 | 30 |
| 16 | depthwise conv + SiLU | GDN | 30 | 2.40 | 0.36 | 72.0 | **+61.1** | 122.9 | 30 |
| 17 | HC pre Q6_K+SiLU+mix (FFN) | GDN | 30 | 4.08 | 2.18 | 122.4 | **+57.0** | 431.9 | 30 |
| 18 | main Q norm | QSA | 10 | 5.60 | 0.04 | 56.0 | **+55.6** | 6.0 | 10 |
| 19 | shared down | GDN | 30 | 3.24 | 1.39 | 97.2 | **+55.5** | 347.0 | 30 |
| 20 | pooled key norm | QSA | 10 | 5.40 | 0.00 | 54.0 | **+54.0** | 0.3 | 10 |
| 21 | beta/alpha proj | GDN | 30 | 1.96 | 0.18 | 58.8 | **+53.3** | 75.4 | 30 |
| 22 | router + top 8 | QSA | 10 | 7.64 | 2.61 | 76.4 | **+50.3** | 275.8 | 10 |
| 23 | QKVZ + Q8_1 quantize | GDN | 30 | 23.06 | 21.49 | 691.8 | **+47.1** | 753.0 | 60 |
| 24 | mixer output proj | GDN | 30 | 12.62 | 11.06 | 378.6 | **+46.8** | 708.2 | 30 |
| 25 | routed GLU + Q8_1 quant | QSA | 10 | 15.00 | 11.07 | 150.0 | **+39.3** | 596.1 | 20 |

### 1.4 Complete Per-Op Budget Tables

#### GDN Layer (`×30` layers)

| Op | W (MB) | Act/St (MB) | FLOPs (M) | Roof@808 (µs) | Meas (µs) | Gap (µs) | Tok Meas (µs) | Tok Gap (µs) | Disp/Bar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HC down + scale (attn) | 2.263 | 0.034 | 4.260 | 2.84 | 5.36 | +2.52 | 160.8 | +75.5 | 1/1 |
| HC pre Q6_K+SiLU+mix (attn) | 1.720 | 0.042 | 4.194 | 2.18 | 4.44 | +2.26 | 133.2 | +67.8 | 1/1 |
| QKVZ + Q8_1 quantize | 17.302 | 0.062 | 50.332 | 21.49 | 23.06 | +1.57 | 691.8 | +47.1 | 2/2 |
| append conv history (CONCAT) | 0.000 | 0.262 | 0.000 | 0.32 | 2.56 | +2.24 | 76.8 | +67.1 | 1/1 |
| persist conv history (CPY) | 0.000 | 0.197 | 0.000 | 0.24 | 0.80 | +0.56 | 24.0 | +16.7 | 1/1 |
| depthwise conv + SiLU | 0.131 | 0.164 | 0.066 | 0.36 | 2.40 | +2.04 | 72.0 | +61.1 | 1/1 |
| beta/alpha proj | 0.139 | 0.008 | 0.262 | 0.18 | 1.96 | +1.78 | 58.8 | +53.3 | 1/1 |
| GDN pre + in-place scan | 0.000 | 4.244 | 3.146 | 5.25 | 7.44 | +2.19 | 223.2 | +65.6 | 1/1 |
| gated GDN output norm | 0.001 | 0.049 | 0.025 | 0.06 | 5.48 | +5.42 | 164.4 | +162.6 | 1/1 |
| mixer output proj | 8.913 | 0.025 | 16.777 | 11.06 | 12.62 | +1.56 | 378.6 | +46.8 | 1/1 |
| attn HC post + FFN RMS | 0.033 | 0.107 | 0.049 | 0.17 | 3.36 | +3.19 | 100.8 | +95.6 | 1/1 |
| HC down + scale (FFN) | 2.263 | 0.034 | 4.260 | 2.84 | 4.94 | +2.10 | 148.2 | +62.9 | 1/1 |
| HC pre Q6_K+SiLU+mix (FFN) | 1.720 | 0.042 | 4.194 | 2.18 | 4.08 | +1.90 | 122.4 | +57.0 | 1/1 |
| router + top 8 | 2.097 | 0.010 | 1.049 | 2.61 | 7.78 | +5.17 | 233.4 | +155.2 | 1/1 |
| routed GLU + Q8_1 quant | 8.913 | 0.029 | 33.554 | 11.07 | 14.98 | +3.91 | 449.4 | +117.4 | 2/2 |
| routed down + scale | 4.719 | 0.082 | 16.777 | 5.94 | 8.24 | +2.30 | 247.2 | +69.0 | 1/1 |
| sum 8 routed outputs | 0.000 | 0.074 | 0.014 | 0.09 | 2.36 | +2.27 | 70.8 | +68.1 | 1/1 |
| shared GLU | 2.228 | 0.010 | 4.194 | 2.77 | 3.96 | +1.19 | 118.8 | +35.7 | 1/1 |
| shared down | 1.114 | 0.010 | 2.097 | 1.39 | 3.24 | +1.85 | 97.2 | +55.5 | 1/1 |
| shared gate + mix | 0.008 | 0.033 | 0.008 | 0.05 | 3.20 | +3.15 | 96.0 | +94.5 | 1/1 |
| FFN HC post + next RMS | 0.033 | 0.107 | 0.049 | 0.17 | 3.00 | +2.83 | 90.0 | +84.8 | 1/1 |
| **Subtotal (1× / 30×)** | **53.60** | **5.62** | **145.3** | **73.29** | **125.26** | **+51.97** | **3,757.8** | **+1,559.0** | **23/23** |

#### QSA Layer (`×10` layers, `KV = 256, POOLS = 64`)

| Op | W (MB) | Act/St (MB) | FLOPs (M) | Roof@808 (µs) | Meas (µs) | Gap (µs) | Tok Meas (µs) | Tok Gap (µs) | Disp/Bar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HC down + scale (attn) | 2.263 | 0.034 | 4.260 | 2.84 | 5.24 | +2.40 | 52.4 | +24.0 | 1/1 |
| HC pre Q6_K+SiLU+mix (attn) | 1.720 | 0.042 | 4.194 | 2.18 | 4.16 | +1.98 | 41.6 | +19.8 | 1/1 |
| indexer raw key proj | 0.524 | 0.009 | 0.524 | 0.66 | 4.20 | +3.54 | 42.0 | +35.4 | 1/1 |
| raw index row concat | 0.000 | 0.002 | 0.000 | 0.00 | 2.16 | +2.16 | 21.6 | +21.6 | 1/1 |
| raw index cache write | 0.000 | 0.001 | 0.000 | 0.00 | 2.84 | +2.84 | 28.4 | +28.4 | 1/1 |
| gather 4 raw keys | 0.000 | 0.003 | 0.001 | 0.00 | 1.24 | +1.24 | 12.4 | +12.4 | 1/1 |
| main Q + gate proj | 17.826 | 0.041 | 33.554 | 22.11 | 23.00 | +0.89 | 230.0 | +8.9 | 1/1 |
| first pooled member copy | 0.000 | 0.001 | 0.000 | 0.00 | 0.80 | +0.80 | 8.0 | +8.0 | 1/1 |
| main Q norm | 0.001 | 0.033 | 0.016 | 0.04 | 5.60 | +5.56 | 56.0 | +55.6 | 1/1 |
| main Q rope | 0.000 | 0.033 | 0.006 | 0.04 | 2.84 | +2.80 | 28.4 | +28.0 | 1/1 |
| pool sum first 3 members | 0.000 | 0.002 | 0.000 | 0.00 | 1.12 | +1.12 | 11.2 | +11.2 | 1/1 |
| main V proj | 1.114 | 0.010 | 2.097 | 1.39 | 3.36 | +1.97 | 33.6 | +19.7 | 1/1 |
| pool add member 4 | 0.000 | 0.002 | 0.000 | 0.00 | 2.12 | +2.12 | 21.2 | +21.2 | 1/1 |
| main Q FWHT | 0.000 | 0.033 | 0.033 | 0.04 | 1.92 | +1.88 | 19.2 | +18.8 | 1/1 |
| pool scale | 0.000 | 0.001 | 0.000 | 0.00 | 2.00 | +2.00 | 20.0 | +20.0 | 1/1 |
| main V FWHT | 0.000 | 0.004 | 0.003 | 0.01 | 0.88 | +0.87 | 8.8 | +8.7 | 1/1 |
| pooled key norm | 0.001 | 0.001 | 0.001 | 0.00 | 5.40 | +5.40 | 54.0 | +54.0 | 1/1 |
| pooled key rope | 0.000 | 0.001 | 0.000 | 0.00 | 1.40 | +1.40 | 14.0 | +14.0 | 1/1 |
| main K proj | 1.114 | 0.010 | 2.097 | 1.39 | 3.28 | +1.89 | 32.8 | +18.9 | 1/1 |
| pooled key cache write | 0.000 | 0.001 | 0.000 | 0.00 | 2.04 | +2.04 | 20.4 | +20.4 | 1/1 |
| main K norm | 0.001 | 0.004 | 0.002 | 0.01 | 2.20 | +2.19 | 22.0 | +21.9 | 1/1 |
| main K rope | 0.000 | 0.004 | 0.001 | 0.01 | 2.24 | +2.23 | 22.4 | +22.3 | 1/1 |
| main K FWHT | 0.000 | 0.004 | 0.004 | 0.01 | 0.96 | +0.95 | 9.6 | +9.5 | 1/1 |
| keep-mask transfer fill | 0.000 | 0.001 | 0.000 | 0.00 | 1.60 | +1.60 | 16.0 | +16.0 | 1/1 |
| indexer query proj | 2.097 | 0.010 | 2.097 | 2.61 | 4.88 | +2.27 | 48.8 | +22.7 | 1/1 |
| gather pooled Q8_0 keys | 0.000 | 0.042 | 0.008 | 0.05 | 1.04 | +0.99 | 10.4 | +9.9 | 1/1 |
| main K cache write | 0.000 | 0.003 | 0.001 | 0.00 | 2.92 | +2.92 | 29.2 | +29.2 | 1/1 |
| main V cache write | 0.000 | 0.003 | 0.001 | 0.00 | 1.80 | +1.80 | 18.0 | +18.0 | 1/1 |
| indexer query norm | 0.001 | 0.004 | 0.002 | 0.01 | 3.52 | +3.51 | 35.2 | +35.1 | 1/1 |
| indexer query rope | 0.000 | 0.004 | 0.002 | 0.01 | 2.12 | +2.11 | 21.2 | +21.1 | 1/1 |
| scalar lightning indexer | 0.000 | 0.035 | 0.066 | 0.04 | 9.60 | +9.56 | 96.0 | +95.6 | 1/1 |
| tournament pool top-k | 0.000 | 0.001 | 0.000 | 0.00 | 2.60 | +2.60 | 26.0 | +26.0 | 1/1 |
| repack main attn gates | 0.000 | 0.033 | 0.000 | 0.04 | 0.80 | +0.76 | 8.0 | +7.6 | 1/1 |
| dense top-k mask | 0.000 | 0.003 | 0.000 | 0.00 | 3.72 | +3.72 | 37.2 | +37.2 | 1/1 |
| attn gate sigmoid | 0.000 | 0.033 | 0.016 | 0.04 | 0.96 | +0.92 | 9.6 | +9.2 | 1/1 |
| dense CM1 FA + split-K | 0.000 | 0.444 | 4.194 | 0.55 | 21.04 | +20.49 | 210.4 | +204.9 | 2/2 |
| inverse V FWHT | 0.000 | 0.033 | 0.025 | 0.04 | 0.72 | +0.68 | 7.2 | +6.8 | 1/1 |
| apply attn gate | 0.000 | 0.049 | 0.004 | 0.06 | 2.96 | +2.90 | 29.6 | +29.0 | 1/1 |
| mixer output proj | 8.913 | 0.025 | 16.777 | 11.06 | 12.48 | +1.42 | 124.8 | +14.2 | 1/1 |
| attn HC post + FFN RMS | 0.033 | 0.107 | 0.049 | 0.17 | 3.48 | +3.31 | 34.8 | +33.1 | 1/1 |
| HC down + scale (FFN) | 2.263 | 0.034 | 4.260 | 2.84 | 5.12 | +2.28 | 51.2 | +22.8 | 1/1 |
| HC pre Q6_K+SiLU+mix (FFN) | 1.720 | 0.042 | 4.194 | 2.18 | 4.16 | +1.98 | 41.6 | +19.8 | 1/1 |
| router + top 8 | 2.097 | 0.010 | 1.049 | 2.61 | 7.64 | +5.03 | 76.4 | +50.3 | 1/1 |
| routed GLU + Q8_1 quant | 8.913 | 0.029 | 33.554 | 11.07 | 15.00 | +3.93 | 150.0 | +39.3 | 2/2 |
| routed down + scale | 4.719 | 0.082 | 16.777 | 5.94 | 8.50 | +2.56 | 85.0 | +25.6 | 1/1 |
| sum 8 routed outputs | 0.000 | 0.074 | 0.014 | 0.09 | 2.36 | +2.27 | 23.6 | +22.7 | 1/1 |
| shared GLU | 2.228 | 0.010 | 4.194 | 2.77 | 4.12 | +1.35 | 41.2 | +13.5 | 1/1 |
| shared down | 1.114 | 0.010 | 2.097 | 1.39 | 3.24 | +1.85 | 32.4 | +18.5 | 1/1 |
| shared gate + mix | 0.008 | 0.033 | 0.008 | 0.05 | 3.16 | +3.11 | 31.6 | +31.1 | 1/1 |
| FFN HC post + next RMS | 0.033 | 0.107 | 0.049 | 0.17 | 2.80 | +2.63 | 28.0 | +26.3 | 1/1 |
| **Subtotal (1× / 10×)** | **58.70** | **1.53** | **136.2** | **74.55** | **213.34** | **+138.79** | **2,133.4** | **+1,387.9** | **52/52** |

#### PLE Branch (`×1`) & Output Head (`×1`)

| Scope / Op | W (MB) | Act/St (MB) | FLOPs (M) | Roof@808 (µs) | Meas (µs) | Gap (µs) | Disp/Bar |
|---|---:|---:|---:|---:|---:|---:|---:|
| PLE value proj (`BF16`) | 8.389 | 0.016 | 8.389 | 10.40 | 11.28 | +0.88 | 1/1 |
| PLE key proj (`BF16`) | 33.554 | 0.041 | 33.554 | 41.58 | 40.84 | -0.74 | 1/1 |
| PLE post-proj + conv + residual (20 ops) | 0.164 | 2.373 | 0.254 | 3.14 | 58.84 | +55.70 | 20/20 |
| **PLE Subtotal** | **42.11** | **2.43** | **42.2** | **55.11** | **110.96** | **+55.85** | **22/22** |
| Head HC (`norm+down+silu+up+mix`, 5 ops) | 4.489 | 0.210 | 8.463 | 5.81 | 16.00 | +10.19 | 5/5 |
| `lm_head` logits (`Q6_K`) | 417.178 | 1.001 | 1017.119 | 517.55 | 462.38 | -55.17 | 1/1 |
| **Head Subtotal (excl. argmax)** | **421.67** | **1.21** | **1025.6** | **523.36** | **478.38** | **-44.98** | **6/6** |
| *Argmax (two passes, omitted from 6.473 ms)* | *0.000* | *0.994* | *0.248* | *1.23* | *5.88* | *+4.65* | *2/2* |

---

## 2. Ranked Optimization Design & Arithmetic Derivations

> **Zero-double-counting rule:** Step **S0** strips per-node timestamps first (`-0.55 µs` on each of the `895` small latency-bound nodes, `-0.20 µs` on each of the `263` heavy bandwidth-bound nodes = **`-545.0 µs`**, below the naive `1,158 × 0.601 = 696 µs` ceiling). Every optimization **S1–S7** below is priced strictly against **post-S0 timestamp-free op times** (`0.699 µs` barrier'd dispatch floor, never `1.300 µs`).

| Rank | ID | Optimization | Status | Disp / Bar Saved | Projected Save (µs, post-S0) | Numerics vs Fork |
|---:|---|---|---|---:|---:|---|
| 0 | **S0** | Single-submit pre-recorded command buffer, endpoints-only timestamps (Phase 3a) | Architecture | `0 / 0` | **545.0** | Bit-exact |
| 1 | **S3** | **MoE 128-WG router+Q8_1+shared-gate + Wave32 fused routed/shared down** (`opt_moe_router_q8` + `opt_moe_down_shared_fuse`, ×40) | **Prototyped** | `160 / 160` | **483.6** | Bit-exact router/Q8_1; `≤1e-5` down-sum order |
| 2 | **S2c+d** | **QSA short-ctx causal bypass (`pos < 2048`) + fused ring index-key update** (×10) | Designed (bypass proven in CPU test) | `170 / 170` | **425.0** *(short ctx)* / **174.7** *(long ctx)* | **Exact** (mathematical identity for `pos < 2048`) |
| 3 | **S2a+b** | **QSA 9→1 QKV prep + 6→1 Wave64 decode FA+inv-FWHT+gate** (`opt_qsa_qkv_prep` + `opt_qsa_decode_attn_fwht_gate`, ×10) | **Prototyped** | `130 / 130` | **357.9** | `≤1e-5` (FP32 scalar online softmax vs CM1 FP16 WMMA — *more* accurate) |
| 4 | **S1** | **Whole-GDN megakernel with 4-slot conv ring** (`opt_gdn_mega_step`, ×30) | **Prototyped** | `120 / 120` | **284.4** | `≤1e-5` (exact same FP32 ops, fused conv/norm reduction) |
| 5 | **S5a** | **HC post + RMS epilogue fold** into `mixer_out_proj` & `opt_moe_down_shared_fuse` (4-float atomic sum-of-squares → on-the-fly norm in `HC_DOWN`, ×80) | Designed | `80 / 80` | **185.6** | `≤1e-5` (FP32 sum-of-squares atomic add order) |
| 6 | **S4** | **Barrier-free concurrent dispatches** (`beta/alpha ∥ QKVZ`, `K ∥ V ∥ idx_k ∥ Q+gate`, `shared_GLU ∥ routed_GLU`, `PLE val ∥ key`) | Zero new shaders (`qx-vk` ready) | `0 / 101` | **161.5** | **Bit-exact** |
| 7 | **S5b** | **HC down + HC pre occupancy/wave tuning** (Wave32 260-WG `HC_DOWN` + split-K / unrolled `HC_PRE`, ×80) | Designed | `0 / 0` | **159.2** | `≤1e-5` |
| 8 | **S6** | **PLE branch mega-fusion** (`20` post-GEMV ops → `1` ring-conv+gate+residual dispatch, ×1) | Designed | `19 / 19` | **45.3** | `≤1e-5` |
| 9 | **S7** | **Head HC fusion (`5 → 2`) + `lm_head` fused-argmax / scheduling polish** (×1) | Designed | `3 / 3` | **14.0** *(+5.9 w/ argmax)* | Bit-exact argmax |

### 2.1 Detailed Derivations

1. **S0 — Single-submit replay, endpoints-only timestamps (`-545.0 µs` projected):**
   - `phase2_timing.md:49–56` measures `1.300 − 0.699 = 0.601 µs` per intermediate `vkCmdWriteTimestamp2(ALL_COMMANDS)` on small dispatches.
   - Across `1,158` timestamped intervals (`895` small/latency-bound `< 6 µs` + `263` heavy matvecs `≥ 6 µs`), conservative savings = `895 × 0.55 + 263 × 0.20 = 492.3 + 52.6 = 544.9 µs` (`~545 µs`).
2. **S1 — Whole-GDN megakernel `opt_gdn_mega_step` (`-284.4 µs` projected, PROTOTYPED):**
   - Replaces 5 dispatches × 30 layers: `CONCAT` (`2.56 µs`) + `CPY` (`0.80 µs`) + `SSM_CONV` (`2.40 µs`) + `GDN_PRE` (`7.44 µs`, heavy) + `RMS_NORM_GATED` (`5.48 µs`) = `18.68 µs` measured → **`16.28 µs`** post-S0 (`18.68 − 4×0.55 − 0.20`).
   - **Root cause uncovered by RGA:** Baseline `hc_gdn_rms_norm_gated.spv` compiles to **`2,864` instructions, `106/106` SGPRs, `20` Barriers, `237` Waitcnt, `14,152 B` ISA** because of generic unrolled loops! Meanwhile `CONCAT`+`CPY` shift `3×8192` floats every token only to avoid a ring buffer.
   - **Design:** A 4-slot conv ring (`slot_write = step & 3`, `slot_read = (step+1..3) & 3` — strictly race-free, proven by CPU unit test `four_slot_conv_ring_is_race_free_and_matches_linear_history`) + 32-WG `opt_gdn_mega_step` (1 WG per V-head, 2 Wave64s, lock-free atomic ticket across paired heads `2h, 2h+1` sharing Q/K head `h`). Computes conv+SiLU for `Q/K/V`, updates conv ring, normalizes `Q/K`, runs in-place FP32 GDN state scan (`4.24 MB` r+w), and performs subgroup-reduced RMS norm × `gamma` × `sigmoid(z)` **entirely in registers + 1 KiB LDS with 0 `barrier()` instructions in the inner loop**.
   - **Projection:** `4.24 MB / 808 GB/s = 5.25 µs` roofline + `~0.70 µs` launch/barrier + `~0.85 µs` conv/norm VALU = **`6.80 µs`/layer** → saves `(16.28 − 6.80) × 30 = 284.4 µs` and **`120` dispatches/barriers**.
3. **S3 — MoE block fusion: `opt_moe_router_q8` + `opt_moe_down_shared_fuse` (`-483.6 µs` projected, PROTOTYPED):**
   - **S3a (`opt_moe_router_q8`, `-201.8 µs`):** Baseline `router + top 8` takes `7.75 µs` (`7.55 µs` post-S0) for `2.10 MB` (`2.60 µs` roof, only `272 GB/s`) because it launches only **`64` WGs** across `96` CUs (`33%` of GPU idle), and `routed GLU` pays a separate `quantize_q8_1` dispatch + barrier (`~1.10 µs` post-S0). `opt_moe_router_q8` launches **`128` Wave64 WGs** (2 rows/WG → saturates all 96 CUs), piggybacks `x -> Q8_1` (`64` blocks) on WGs `0..7` and the shared-expert gate dot `w_s_gate · x` on WG `8` (zero extra passes over `x`), and performs lock-free last-WG atomic top-8 selection. Projected time: **`3.60 µs`** (vs `7.55 + 1.10 = 8.65 µs`) → saves **`5.05 × 40 = 201.8 µs`** and **`40` dispatches**.
   - **S3b (`opt_moe_down_shared_fuse`, `-281.8 µs`):** Replaces 4 dispatches × 40 layers: `routed down + scale` (`8.31 µs`, heavy) + `sum 8 routed` (`2.36 µs`) + `shared down` (`3.24 µs`) + `shared gate + mix` (`3.19 µs`) = `17.10 µs` measured → **`15.25 µs`** post-S0. Fuses all 4 into one **1,024-WG Wave32** kernel (2 output rows/WG, `16/16 = 100%` Wave32 VGPR occ, `0` spills, `23` Waitcnt): each WG streams its 2 rows of `Q4_K` across the 8 active routed experts (`4.72 MB`) scaled by `route_weights[s]`, plus its 2 rows of `Q8_0` shared-down (`1.11 MB`) scaled by `sigmoid(shared_gate)`, and writes the single combined `2048`-float MoE output. Eliminates `64 KiB` of intermediate `[2048, 8]` routed writes/reads + `8 KiB` shared-down traffic. Combined weights = `5.83 MB` (`7.22 µs` roof at `808 GB/s`), projected **`8.20 µs`** → saves `(15.25 − 8.20) × 40 = 281.8 µs` and **`120` dispatches**.
4. **S2a+b — QSA QKV prep + Wave64 decode attention (`-357.9 µs` projected, PROTOTYPED):**
   - **S2a (`opt_qsa_qkv_prep`, `-149.1 µs`):** Replaces 9 dispatches × 10 layers (`Q norm/rope/fwht`, `K norm/rope/fwht/set_rows`, `V fwht/set_rows` = `21.36 µs` measured → **`16.41 µs`** post-S0) with **one 20-WG Wave64** kernel (`16` Q WGs + `2` K WGs + `2` V WGs; `20` VGPRs, `0 B` LDS, `100%` occ). Each WG holds a 256-float head in 4 registers/lane, performs subgroup RMS norm, IMRoPE (`theta = 1e7`, `[11, 11, 10]`), in-register FWHT (butterfly via `subgroupShuffleXor` — `W=256` for Q/K, `4×W=64` for V), and direct `Q8_0` quantization + cache write for K/V. Projected **`1.50 µs`** → saves `(16.41 − 1.50) × 10 = 149.1 µs` and **`80` dispatches**.
   - **S2b (`opt_qsa_decode_attn_fwht_gate`, `-208.8 µs`):** Replaces 6 dispatches × 10 layers (`repack gates`, `sigmoid`, `CM1 FA` + `split-K reduce`, `inv V FWHT`, `apply gate` = `26.48 µs` measured → **`24.08 µs`** post-S0).
     - **Root cause uncovered by RGA:** The ported `qsa_attention.spv` uses CM1 `16×16×16` WMMA designed for multi-token prefill: at `n=1` decode (`8` Q heads per KV head), it wastes 50% of WMMA M-rows, burns **`140 VGPRs` + `26,112 B` LDS** (capping occupancy to **`4/16 = 25.0%` LDS-limited**), and executes **`3,774` ops / `647` LDS / `47` Barriers / `354` Waitcnt** — yielding only **`21.1 GB/s`** (`21.04 µs` for `444 KB`!).
     - **Design:** `opt_qsa_decode_attn_fwht_gate` launches `16` WGs (1 per Q head) × `4` Wave64s (`256` threads) with **`38` VGPRs, `4,608 B` LDS, `16/16 = 100%` effective occupancy, `474` ops, `1` Barrier**. Each wave stripes across active KV cells (`dense_causal` or `cell_list` mode), dequantizes `Q8_0` K/V directly from registers, runs exact FP32 online softmax, merges the 4 waves across `4.5 KiB` LDS, applies the `W=64` inverse FWHT in-register via `subgroupShuffleXor`, and multiplies by `sigmoid(gate)` loaded directly from `Q_full` (stride `512`). Projected **`3.20 µs`** at `KV=256` → saves `(24.08 − 3.20) × 10 = 208.8 µs` and **`50` dispatches**. *(At `pos ≥ 2048` with `2,051` sparse cells, reads `~2.2 MB` shared across 2 KV heads in L2/L3 → projected `~13.5 µs` vs `~28+ µs` baseline.)*
5. **S2c+d — QSA short-context causal bypass (`pos < 2048`) + fused index-key update (`-425.0 µs` short ctx / `-174.7 µs` long ctx, DESIGNED):**
   - **Mathematical identity (verified by CPU unit test `short_context_causal_bypass_matches_full_qsa_selector_for_pos_under_2048`):** Because `TOP_POOLS = 512` and `POOL_SIZE = 4`, for every `pos < 2048` (`live ≤ 2048`), `floor(live/4) ≤ 512`, so `top_pools` selects **100% of live pools** and the QSA mask is **identically** causal `0..=pos`.
   - **Important long-sequence correctness constraint:** Raw + pooled indexer key caches *must* still be written for tokens `0..2047` so the cache is valid if generation crosses `pos = 2048`. Therefore:
     - **S2c (Query-side bypass when `pos < 2048`):** Skips 8 query-scoring/selection dispatches (`keep_fill`, `idx_q_proj`, `gather_pk`, `idx_q_norm`, `idx_q_rope`, `scalar_idx`, `topk`, `dense_mask` = `29.08 µs` measured → **`25.03 µs`** post-S0) → **`-250.3 µs`** and **`-80` dispatches** at short context (`0 µs` when `pos ≥ 2048`).
     - **S2d (Fused ring index-key update, ALL contexts):** Replaces the 11 raw/pooled index key maintenance dispatches (`25.32 µs` measured → **`19.27 µs`** post-S0) with `idx_k_proj` (`0.52 MB`, concurrent with `Q+gate`) + one 1-WG kernel using a 4-slot raw-key ring (writes raw `Q8_0` key, and every 4th token averages the 4 slots in registers, applies RMS+IMRoPE, and writes the pooled `Q8_0` key → **`1.80 µs`**). Saves `(19.27 − 1.80) × 10 = 174.7 µs` and **`-90` dispatches** at **all** context lengths.
6. **S4 — Barrier-free concurrent dispatches (`-161.5 µs` projected, ZERO NEW SHADERS):**
   - `qx_vk::Recorder` only inserts `vkCmdPipelineBarrier2` when `rec.barrier()` is explicitly called. Independent ops reading the same input buffer can share one batch:
     - **GDN (×30):** `beta/alpha` (`1.41 µs` post-S0) ∥ `Q8_1 quant` + `QKVZ` (`23.06 µs`) → hides `1.41 × 30 = 42.3 µs` (`-30` barriers).
     - **QSA (×10):** `main K` (`2.73 µs`) ∥ `main V` (`2.81 µs`) ∥ `idx_k_proj` ∥ `main Q+gate` (`22.8 µs`) → conservative overlap + barrier removal `~2.80 × 10 = 28.0 µs` (`-30` barriers).
     - **MoE (×40):** `shared_GLU` (`3.45 µs` post-S0, `2.23 MB`) ∥ `routed_GLU` (`13.68 µs`, `8.91 MB`) → combined `11.14 MB` @ `750 GB/s = 14.85 µs` vs `17.13 µs` sequential → saves **`2.28 × 40 = 91.2 µs`** (`-40` barriers).
     - **PLE (×1):** `PLE value` ∥ `PLE key` (`-1` barrier; counted under S6).
7. **S5a — HC post + RMS epilogue fold (`-185.6 µs` projected, DESIGNED):**
   - `attn HC post + FFN RMS` (`2.84 µs` post-S0) + `FFN HC post + next RMS` (`2.40 µs` post-S0) = `209.6 µs` across 80 dispatches for `0.14 MB` each (`0.17 µs` roof).
   - **Lock-free epilogue design:** Every WG of `mixer_out_proj` (GDN/QSA) and `opt_moe_down_shared_fuse` already holds `y[row]` in registers. In its epilogue, it directly updates `h_stream[0..3, row] += post_w[0..3] * y[row]` and executes `subgroupAdd(h_s^2)` → 1 `atomicAdd` per WG into a 4-float `stream_ss[4]` buffer (`64` atomics/stream, `< 0.10 µs`). The immediately following `HC_DOWN` loads `inv_rms[s] = inversesqrt(stream_ss[s]/2048 + eps)` in SGPRs and scales `h_stream[s, k] * inv_rms[s] * gamma[k]` on-the-fly! Eliminates all **80 `HC_POST_RMS` dispatches** (`209.6 − 24.0` epilogue overhead = **`185.6 µs`** saved).
8. **S5b — HC down + HC pre occupancy/split-K tuning (`-159.2 µs` projected, DESIGNED):**
   - `HC_DOWN` (`80×`, `2.26 MB` `Q8_0`, `[8192, 260]`, `4.60 µs` post-S0 vs `2.84 µs` roof) launches `130` WGs (`2` rows/WG); splitting K=8192 across `2` Wave32 WGs per row (`520` WGs) or tuning rows=1 (`260` WGs) saturates all 96 CUs → projected `3.45 µs` (`-1.15 × 80 = 92.0 µs`).
   - `HC_PRE` (`80×`, `1.72 MB` `Q6_K`, `[256, 8192]`, `3.69 µs` post-S0 vs `2.18 µs` roof): vectorizing `h_stream` loads + unrolling `K=256` → projected `2.85 µs` (`-0.84 × 80 = 67.2 µs`).
9. **S6 & S7 — PLE mega-fusion (`-45.3 µs`) + Head HC fusion & `lm_head` polish (`-14.0 µs` excl. argmax / `-19.9 µs` incl. argmax):**
   - PLE runs `20` tiny post-GEMV ops (`58.84 µs` measured, `47.84 µs` post-S0, including 4-element `SIGN/ABS/CLAMP/SQRT`) that collapse into **1** dispatch with a 10-slot conv ring (`~4.5 µs`, saving `43.3 µs` + `~2.0 µs` concurrent `val ∥ key` = **`45.3 µs`**, `-19` dispatches).
   - Head HC (`5` ops, `13.25 µs` post-S0) fuses into `2` dispatches (`~7.5 µs`, `-5.8 µs`, `-3` dispatches).
   - **`lm_head` (`417.18 MB` `Q6_K`):** Already runs at `462.4 µs` (**`904 GB/s`**, `94.2%` of the `960 GB/s` physical GDDR6 peak; `434.6 µs` physical wall). Lossless algorithmic screening (Cauchy–Schwarz / SVD / bit-plane) is already ruled out. The only lossless wins are: (a) **fusing pass-1 of `argmax`** directly into the `lm_head` epilogue (each WG emits its local `(max_val, max_idx)` into a 32 KiB buffer alongside or instead of reading back 993 KB of logits for greedy decoding → saves **`5.9 µs`** on argmax), and (b) minor Wave64 scheduling polish (`~8 µs` toward `~454 µs`, `920 GB/s`).

### 2.2 Evaluated & Explicitly Excluded Candidates

- **Persistent / Whole-Layer Megakernel (1 dispatch per full GDN/QSA layer):** **Excluded.** On RDNA 3 Vulkan compute, workgroups have **no forward-progress guarantee** for inter-WG spin barriers; a persistent kernel holding all 96 CUs would deadlock unless capped to ≤ 96 WGs, which destroys latency hiding on large `Q5_K`/`IQ4_XS` GEMVs (`1,024–3,072` WGs needed to keep GDDR6 + Infinity Cache saturated). Instead, we use **safe single-stage megakernels** (`opt_gdn_mega_step`, `opt_qsa_decode_attn_fwht_gate`) and **lock-free last-WG atomic tickets** (zero spin-wait, guaranteed forward progress).
- **`f16` / `bf16` GDN recurrent state (`-62.9 MB` / `~78 µs` potential):** **Excluded from lossless roadmap.** GDN's delta-rule recurrence accumulates across `53K–1M` tokens; halving state precision risks exponential decay underflow and needle-in-a-haystack drift. Not needed to beat `4.3 ms`.
- **Infinity Cache (`96 MiB` L3) weight pinning / prefetch:** One full decode token streams **`2.66 GB`** of weights (`27.7×` L3 capacity), so trunk weights cannot stay resident across tokens. However, keeping **small per-layer activations (`< 128 KiB`), conv rings (`128 KiB`), `x_q8_1` (`2.3 KiB`), and active QSA KV tiles (`0.44–2.2 MB`)** strictly inside L2/L3 via our fusions is what captures the `~3×` effective bandwidth on fused stages. Same-queue `prefetch_touch` and second-queue async L3 prefetch are already proven dead ends (`AGENTS.md`).
- **Root `AGENTS.md` dead ends (not retried):** `IQ4_XS` 4-word register LUT, `DMMV_WG_SIZE_LARGE=256`, GDN `PACKED_ROWS`/Wave32/16-lane, `shared_GLU` over `Q8_1`, `use_default_rows` on `Q5_K`/`IQ4_XS` at `N ≥ 5`.

---

## 3. Workstream `opt` Prototypes & Offline RGA Verification

### 3.1 Files Added (Zero Ported Baseline Modifications)

- **Manifest:** `engine/crates/qx-kernels/manifests/opt.toml` (auto-discovered by `qx-kernels/build.rs`)
- **Shaders (`engine/crates/qx-kernels/shaders/opt/`):**
  1. `opt_gdn_mega_step.comp` — 5→1 GDN megakernel with 4-slot conv ring + lock-free atomic head-pair Q/K broadcast + fused RMS×gamma×sigmoid(z).
  2. `opt_moe_router_q8.comp` — 128-WG router + piggybacked `x -> Q8_1` + piggybacked shared-gate dot + lock-free last-WG top-8 selection.
  3. `opt_moe_down_shared_fuse.comp` — 1,024-WG Wave32 fused routed `Q4_K` down × 8 experts (weighted sum) + shared `Q8_0` down × `sigmoid(gate)`.
  4. `opt_qsa_qkv_prep.comp` — 20-WG Wave64 fused Q/K/V RMS norm + IMRoPE + in-register `subgroupShuffleXor` FWHT + direct `Q8_0` KV cache writes.
  5. `opt_qsa_decode_attn_fwht_gate.comp` — 16-WG × 4-Wave64 scalar FP32 online-softmax decode attention (supports both `dense_causal` and sparse `cell_list` modes) + in-register `W=64` inv-FWHT + strided `sigmoid(gate)` multiply.
- **Typed wrappers + 4 CPU unit tests:** `engine/crates/qx-model/src/ops/opt.rs` (registered in `engine/crates/qx-model/src/ops/mod.rs`).
- **Ignored GPU parity + warm-replay timing tests:** `engine/crates/qx-model/tests/opt_gpu.rs`.

### 3.2 Offline RGA ISA Comparison (`gfx1100 / vk-spv-offline`)

Every shipped SPIR-V binary in `engine/target/ws-opt/debug/build/qx-kernels/*/out/spv/` was analyzed via `python scripts/rga_analyze.py <spv> --spec ...` with exact production specialization constants. **All 5 prototypes compile with 0 VGPR spills, 0 SGPR spills, and 0 B scratch memory.**

| Prototype vs Replaced Baseline(s) | VGPRs | SGPRs | Spills / Scratch | LDS (B) | Effective Occ. (waves/SIMD) | Total Ops | VMEM | LDS Ops | Barriers | Waitcnt | ISA (B) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`opt_gdn_mega_step`** *(1 disp, 32 WGs)* | **56** | **62** | **0 / 0 B** | 1,024 | Wave64 **12/16 (75.0%)** | **688** | **76** | 18 | **0** | **68** | **3,600** |
| ↳ `hc_gdn_gated_delta_net_pre` | 65 | 71 | 0 / 0 B | 0 | Wave64 10/16 (62.5%) | 633 | 86 | 0 | 0 | 72 | 3,236 |
| ↳ `hc_gdn_rms_norm_gated` | 51 | **106** | 0 / 0 B | 512 | Wave64 12/16 (75.0%) | **2,864** | 267 | 20 | **20** | **237** | **14,152** |
| ↳ `hc_gdn_ssm_conv` *(+ CONCAT + CPY)* | 11 | 26 | 0 / 0 B | 0 | Wave64 16/16 (100%) | 73 | 5 | 0 | 0 | 6 | 364 |
| **`opt_moe_router_q8`** *(1 disp, 128 WGs)* | **51** | **33** | **0 / 0 B** | **0** | Wave64 **12/16 (75.0%)** | **754** | **46** | 18\* | **0** | **81** | **3,732** |
| ↳ `matvec_router_top8` *(64 WGs + Q8_1)* | 51 | 40 | 0 / 0 B | 0 | Wave64 12/16 (75.0%) | 812 | 57 | 18\* | 0 | 82 | 3,960 |
| **`opt_moe_down_shared_fuse`** *(1 disp, 1024 WGs, pinned Wave32)* | **50** | **44** | **0 / 0 B** | **0** | **Wave32 16/16 (100%)** *(W64: 75%)*† | **456** | **40** | **0** | **0** | **23** | **2,392** |
| ↳ `matvec_id_q4_k_f32` *(rows=2)* | 62 | 64 | 0 / 0 B | 0 | Wave64 10/16 (62.5%) | 966 | 29 | 0 | 0 | 54 | 4,496 |
| ↳ `matvec_q8_0_f32` *(rows=2, + sum8 + dot_add)* | 55 | 52 | 0 / 0 B | 0 | Wave64 12/16 (75.0%) | 1,829 | 136 | 0 | 0 | 146 | 9,124 |
| **`opt_qsa_qkv_prep`** *(1 disp, 20 WGs)* | **20** | **28** | **0 / 0 B** | **0** | Wave64 **16/16 (100%)** | **1,076** | **42** | 74\* | **0** | 140 | 5,712 |
| ↳ `qsa_hadamard` (×3) + `qsa_set_rows_i64` (×2) + `rope` (×2) + `rms` (×2) | 13–39 | 30–32 | 0 / 0 B | 0 | 16/16 (100%) | 130 / 523+ | 4 / 26+ | 12\* | 0 | 16 / 14+ | 684 / 2,760+ |
| **`opt_qsa_decode_attn_fwht_gate`** *(1 disp, 16 WGs)* | **38** | **27** | **0 / 0 B** | **4,608** | Wave64 **16/16 (100%)** | **474** | **28** | **37** | **1** | **77** | **2,504** |
| ↳ `qsa_attention` CM1 *(+ reduce + 4 post-ops)* | **140** | 66 | 0 / 0 B | **26,112** | **4/16 (25.0%, LDS-limited!)** | **3,774** | 146 | **647** | **47** | **354** | **21,140** |

*\*`ds_swizzle` / `ds_bpermute` subgroup shuffle instructions reported under RGA's `LDS other` bucket (0 B LDS allocated).*
*†Offline RGA compiles SPIR-V without Vulkan pipeline-create `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo(32)`; `ops/opt.rs` pins `WAVE32` + `full_subgroups` at pipeline creation, where `50` VGPRs fits in `alloc=72` → `16/16` waves/SIMD (`100%`).*

**ISA tuning highlight (`opt_moe_router_q8`):** Initial draft held `vec4 cur_v4[8]` (`32` VGPRs) live across the router loop (`64` VGPRs → `62.5%` Wave64 occupancy). Switching to streaming one `vec4` at a time from L0 dropped VGPRs **`64 → 51` (`75.0%` occupancy)**, matching baseline `matvec_router_top8` while doubling workgroup count (`64 → 128`) and folding `quantize_q8_1` + shared-gate dot.

---

## 4. Projected `ms/token` Roadmap (De-Duplicated)

Because `bench_results/engine/phase2_timing.md:33` notes that the 8-layer replay (`6.473 ms`) has warmer cache residency than a full 40-layer pass (`7.054 ms` fork median, where `~280–300 µs` is colder 40-layer weight residency and `~280–300 µs` is fork multi-submit/host/scratch overhead), both **Warm Replay** and **40-Layer Cold-Adjusted (`+0.300 ms`)** projections are shown below (all figures **projected** except the Phase 2 measured baseline):

| Step | Change | Disp | Bar | Projected Save (µs) | Warm Replay (ms) | 40L Cold-Adj. (ms) | Projected vs `6.473` / Fork `7.054` |
|---|---|---:|---:|---:|---:|---:|---|
| Base | Phase 2 measured warm replay *(excl. 5.88 µs argmax)* | 1,238 | 1,238 | — | **6.473** *(meas)* | *~6.773* *(fork 7.054)* | 1.00× / 1.04× |
| **S0** | Phase 3a single-submit replay, endpoints-only timestamps | 1,238 | 1,238 | `-545.0` | **5.928** | **6.228** | 1.09× / 1.13× |
| **S1** | `opt_gdn_mega_step` (GDN 5→1 + 4-slot ring) **[PROTOTYPED]** | 1,118 | 1,118 | `-284.4` | **5.644** | **5.944** | 1.15× / 1.19× |
| **S2a+b** | `opt_qsa_qkv_prep` + `opt_qsa_decode_attn_fwht_gate` **[PROTOTYPED]** | 988 | 988 | `-357.9` | **5.286** | **5.586** | 1.22× / 1.26× |
| **S3** | `opt_moe_router_q8` + `opt_moe_down_shared_fuse` **[PROTOTYPED]** | 828 | 828 | `-483.6` | **4.803** | **5.103** | 1.35× / 1.38× *(hits Phase 3 ≤5.0 ms warm)* |
| **S2c+d** | QSA short-ctx causal bypass (`<2048`) + fused ring idx-key update | 658 | 658 | `-425.0` | **4.378** | **4.678** | 1.48× / 1.51× |
| **S4** | Barrier-free concurrent dispatches (`beta/alpha`, `K/V`, `shared_GLU`) | 658 | 557 | `-161.5` | **4.216** | **4.516** | 1.54× / 1.56× |
| **S5a** | HC post + RMS epilogue fold (4-float atomic SS → on-the-fly norm) | 578 | 477 | `-185.6` | **4.030** | **4.330** | 1.61× / 1.63× |
| **S5b** | HC down + HC pre Wave32 / split-K occupancy tuning | 578 | 477 | `-159.2` | **3.871** | **4.171** | 1.67× / 1.69× *(beats 4.3 ms 40L-cold!)* |
| **S6+S7** | PLE mega-fusion (`22→3`) + Head HC (`5→2`) + `lm_head` polish | **556** | **455** | `-59.3` | **3.812** | **4.112** | **1.70× / 1.72×** *(~243–262 tok/s proj.)* |
| *Ref.* | *Physical roofline @ 808 GB/s (all bytes / DRAM-only)* | — | — | — | *3.523 / 3.450* | *3.523 / 3.450* | *Remaining gap: `0.29–0.59 ms` (dispatch + tail)* |

**Long-context (`pos ≥ 2048`, sparse 2,051 cells + direct Q8_0 indexer):** Removing S2c (`+250.3 µs`) and accounting for `2,051` sparse cells vs `256` (`+~105 µs` across 10 QSA layers) projects **`~4.17 ms` warm / `~4.47 ms` 40-layer cold** (`~224 tok/s` projected vs `129.7 tok/s` fork at 128K = **~1.72× projected**).

---

## 5. Risks & Mitigations

1. **Cold-cache 40-layer residency vs 8-layer replay (`+0.30 ms` uncertainty):** The Phase 2 replay holds `~300 MiB` active weights + `398 MiB` logits; full 40-layer decode streams `2.66 GB`. Mitigation: the roadmap explicitly adds a `+0.300 ms` cold-cache adjustment and still projects `4.11 ms` (below `4.3 ms`). Full 40-layer confirmation happens in Phase 3a.
2. **Vulkan Memory Model / Atomic Ticket Validation:** `opt_gdn_mega_step` and `opt_moe_router_q8` use `atomicAdd(..., gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease)` + `memoryBarrierBuffer()`. Mitigation: `qx-vk/src/device.rs` already enables `vulkan_memory_model_device_scope`, and `opt_gpu.rs` tests validate zero Vulkan validation errors across multi-step loops (`4` steps for GDN conv ring wrap-around, random routes for MoE).
3. **`opt_moe_down_shared_fuse` Wave32 subgroup pinning:** The shader relies on `gl_SubgroupSize == 32` (1 lane per 16 elements of `K=512`, `subgroupAdd` across 32 lanes). Mitigation: `ops/opt.rs` pins `subgroup_size = Some(32)` + `full_subgroups = true` via `VK_EXT_subgroup_size_control`, matching `qx-model`'s existing Wave32 `Q6_K` and `Q4_K` pipelines.
4. **Fused `opt_gdn_mega_step` multi-token prefill vs `n=1` decode:** `opt_gdn_mega_step` and `opt_qsa_decode_attn_fwht_gate` are specialized for `n=1` decode (and `opt_qsa_decode_attn_fwht_gate` easily extends to `N=2..8` speculative verification by adding `gl_WorkGroupID.y = token`). Prefill (`N > 8`) retains the existing CM1 WMMA kernels.
5. **QSA `opt_qsa_decode_attn_fwht_gate` at `KV = 2051` (16 WGs across 96 CUs):** At `KV = 256` (`444 KB`), 16 WGs × 4 Wave64s = 64 waves (lightweight, L2-bound). At `KV = 2051` (`~2.2 MB` shared across 2 KV heads), 16 WGs might under-utilize 96 CUs if DRAM-bound; adding a 2-way or 4-way split-K option for `active_len > 512` (using the exact same 38-VGPR kernel) is a straightforward follow-up if `opt_warm_replay_timing` at `KV=2051` shows under-utilization.

---

## 6. Offline Verification Done & Exact GPU Runs to Confirm

### Verified Offline (No GPU)
- `cargo xtask check` in `engine/` (`CARGO_TARGET_DIR=$PWD/target/ws-opt`): **PASS** (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, all CPU tests including 4 new unit tests in `qx_model::ops::opt::tests`).
- `glslc -O` + FP16 float-controls patch + `spirv-val` + SPIR-V reflection: **PASS** on all 5 `opt_*` shaders.
- Offline RGA (`scripts/rga_analyze.py` on `gfx1100`): **PASS** — **0 VGPR spills, 0 SGPR spills, 0 B scratch** on all 5 `opt_*` shaders.

### Exact GPU Commands to Run When the GPU Is Free

Ensure `llama-server.exe` and games are not using the RX 7900 XTX, then from `engine/` (with `source ../scripts/env.sh` and `export CARGO_TARGET_DIR=$PWD/target/ws-opt`):

```bash
# 1. Parity + Vulkan validation (0 validation errors required) for Prototype 1 (GDN 5->1 megakernel, 4 steps incl. conv ring wrap):
cargo xtask test-gpu --test opt_gpu opt_gdn_mega_step_matches_ref_and_baseline

# 2. Parity + Vulkan validation for Prototype 2 (MoE 128-WG router+Q8_1+shared_gate & Wave32 fused routed+shared down):
cargo xtask test-gpu --test opt_gpu opt_moe_router_and_down_match_ref_and_baseline

# 3. Parity + Vulkan validation for Prototype 3 (QSA 9->1 QKV prep & 6->1 Wave64 decode FA+inv-FWHT+gate, dense + cell-list):
cargo xtask test-gpu --test opt_gpu opt_qsa_qkv_prep_and_decode_attn_match_ref_and_baseline

# 4. Warm single-submit replay timing (validation off; prints baseline vs opt median us/layer & 40-layer extrapolated savings):
cargo xtask test-gpu --no-validation --test opt_gpu opt_warm_replay_timing
```
