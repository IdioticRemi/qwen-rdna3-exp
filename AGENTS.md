# qwen-rdna3-exp — Agent Guide

Project workspace for profiling, optimizing, and serving **Qwen4-35B-A3B (`UD-IQ4_XS` + `Q8_0` Engram PLE)** at **128K–1M native context** with custom **AMD RDNA 3 (`gfx1100`) Vulkan compute shaders** in `llama.cpp` on Windows 11.

---

## Project Objective & Real-World User Context (Read First!)

Future agents cannot guess these constraints from the scripts alone — treat them as hard requirements:

1. **Primary Use Case:** Local **agentic coding at 128K–1M context** (OpenCode routed via CPA proxy over Tailscale/Headscale + T3 Code), running on the user's **live daily-driver Windows desktop**, NOT a dedicated headless server.
2. **Real Desktop VRAM Reality (RX 7900 XTX 24 GiB on Windows WDDM):**
   - Physical GDDR6 is `24 GiB`, but Windows WDDM usable dedicated VRAM ceiling is **`~23.1 GiB` (`~23,600 MiB`)**.
   - While coding locally, the user normally keeps **Windows DWM (`~1.5–1.8 GiB`)**, **T3 Code (`~185 MiB`)**, **Discord (`~180 MiB`)**, **terminal/explorer (`~350 MiB`)**, and often a **browser / video player like Helium (`~0.5–0.8 GiB`)** open at the same time.
   - Normal desktop GPU baseline is **`~2.4–3.2 GiB`**, leaving **`~20.0–20.7 GiB`** for `llama-server`.
   - **The WDDM Spill Cliff:** Crossing `~23.1 GiB` total dedicated VRAM causes silent Windows eviction to shared system RAM over PCIe, collapsing decode from **`~130–164 tok/s` down to `~25–35 tok/s`**. Launching multiple `llama-*` processes at once can freeze DWM completely — always run GPU processes strictly one at a time via hardened `scripts/vram_bench.py`.
   - Launcher profiles in `scripts/start_qwen4_tailnet.ps1` encode this reality (all use `--load-mode none -fit off` + auto `Q8_0` PLE):
     - **`safe`** (`128K`, `q4/q4`, `ncmoe=0`, MTP=0): `~19.7 GiB` VRAM, `~34 GB` RAM — daily driver with IDE + Discord + video (`~3.4 GiB` headroom).
     - **`balanced`** (`128K`, `q4/q4`, `ncmoe=0`, **Fixed MTP-2** `#33778`, auto if `>= 21,600 MiB` free): `~20.5 GiB` VRAM, `~34 GB` RAM — fastest daily coding (`~164 t/s` code, `~144 t/s` think).
     - **`max` / `256k`** (`256K`, `q4/q4`, `ncmoe=0`, MTP=0, auto if `>= 22,300 MiB` free): `~20.9 GiB` VRAM, `~34 GB` RAM — 100% GPU 256K (`2,780 pp` / `115–131 tg`).
     - **`256k-q8`** (`256K`, `q8/q8`, `ncmoe=8`, `1024 MiB` cache): `~20.1 GiB` VRAM, `~38 GB` RAM — zero KV quant loss even on a busy desktop (`1,832 pp` / `90–102 tg`).
     - **`512k`** (`512K`, `q4/q4`, `ncmoe=8`, `1536 MiB` cache): `~20.9 GiB` VRAM, `~38 GB` RAM (`1,649 pp` / `83–96 tg`).
     - **`1m`** (`1,048,576`, `q4/q4`, `ncmoe=17`, `2048 MiB` cache): `~21.6 GiB` VRAM, `~42 GB` RAM (`1,381 pp` / `68–77 tg`).
     - **`agents`** (`256K` unified KV, `-np 4`, `ncmoe=6`, `1024 MiB` cache, `-b 512`): `~20.6 GiB` VRAM, `~37 GB` RAM — 4 parallel agents (`~450 MiB`/extra slot GDN checkpoints; plain `T=1` beats MTP-2 at `>=2` streams).
     - **`agents-512k`** (`512K` unified KV, `-np 4`, `ncmoe=11`, `1536 MiB` cache, `-b 512`): `~21.0 GiB` VRAM, `~40 GB` RAM — heavy 4-agent workflows (`~128K` avg/agent, prevents `--kv-unified` overflow aborts).
3. **System RAM & Q8_0 Engram PLE Offload:**
   - The `64 GB DDR5-6000` host RAM holds the **20.5B `Q8_0` Engram PLE table (`21.76 GB`, `models/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`)** via `-ot per_layer_token_embd=CPU --ple ...` (**0 extra VRAM**, 14× lower RMSE than default `IQ4_NL` shard 2: `0.0053` vs `0.0758`), plus prompt cache (`8–12 GiB`) and any `-ncmoe` layers (`416 MiB/layer`) -> **`~34–42 GB` total RAM**.
   - Both server launchers auto-detect this `Q8_0` PLE file when present (disable with `-NoQ8Ple`).
4. **Live `llama-server.exe` Courtesy & Single-Process Rule:**
   - The user frequently leaves `llama-server.exe` running in the background while coding in OpenCode.
   - **Always check `Get-Process llama-* -ErrorAction SilentlyContinue` before launching GPU benchmarks or another server.** Never silently kill the user's running server, and NEVER run multiple `llama-*` processes concurrently (`scripts/vram_bench.py` enforces this and reaps children in `try/finally`).
5. **Networking, Client Integration & Speculative Notes:**
   - `scripts/start_qwen4_tailnet.cmd` binds strictly to this PC's Tailscale/Headscale IPv4 (never `0.0.0.0`), uses a persistent gitignored `.api-key.txt`, and aliases the model as `qwen4-35b-a3b`.
   - OpenCode is configured in `%USERPROFILE%\.config\opencode\opencode.jsonc` (`cpa/qwen4-35b-a3b`, `128K` context, `32K` output, tools + reasoning enabled).
   - **MTP-2 vs DFlash-2 on `UD-IQ4_XS`:** With upstream `#33778` + `#33702` backported (`0008`), built-in **Fixed MTP-2 (`164.4 tok/s` code, `144.2 tok/s` think)** beats external `dflash2-Qwen4-35B-A3B-Q8_0.gguf` (`146.4 tok/s` code, `131.2 tok/s` think) while using slightly less VRAM (`~25 MiB` less) and zero external file. Optional `-DFlash2` switch is available in the launchers for higher-bpw models (`Q4_K_M`/`Q8_0`).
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
  - **Buffers:** `maxBufferSize` and `maxMemoryAllocationSize` are **2 GiB**. Larger single allocations fail with `ErrorOutOfDeviceMemory`, so split them.
  - **`MAX_PARAMETER_COUNT = 12`** (defined in `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan-types.h:235`, asserted in `ggml-vulkan-push-constants.h` and `ggml-vulkan.cpp`): a pipeline with more bindings crashes `llama-server`, so pack or split them.
- **No ROCm/HIP SDK and no MSVC on this PC.** Only the Vulkan backend builds, using the portable `llvm-mingw` toolchain in `tools/`. Don't try `ggml-hip` or an MSVC configure.
- **CPU / RAM:** AMD Ryzen 7 7800X3D, 64 GB DDR5-6000
- Never guess Vulkan capabilities — run `python scripts/vk_hw_caps.py` to query live driver limits.

---

## Current Optimization State & Verified Baseline

The active custom fork lives in `llama.cpp/` on branch **`rdna3-qwen4-opt`** (forked from upstream `ggml-org/llama.cpp` `0570c97`), mirrored as 34 patches in `patches/`:

| Patch / Commit | Key Changes |
|---|---|
| `0001` (`bf53730`) | Sparse QSA prefill (`N > 8`, top-2051 cells), skip full-cache F16 KV dequant, direct `q8_0` pooled-key read in `lightning_indexer.comp`, single-dispatch radix `TOP_K` |
| `0002` (`a9b5cbb`) | Wave32 short-K `Q6_K` (`K=256`) half-wave matvec, single-dispatch batched MTP `MUL_MAT_ID` with token-aware router fusion, 2-col `Q8_0` fix |
| `0003` (`96473d3`) | Kernel fusions (`HC_POST_SIGMOID` `-160`, `MUL_MAT_SCALE` `-80`, `Q6_K+SiLU` `-80`, `RMS_NORM_MUL_SIGMOID_MUL` `-60`), GDN in-place state write (`-30` 4MB CPYs), Win32 `max_nodes_per_submit = 400` (`-21%` dispatches/tok: `1,974 -> 1,556`) |
| `0004` (`aff21f8`) | Wave32 indexed `Q4_K x Q8_1` (`K=512`, `Waitcnt 270 -> 119`, `+75` VOPD pairs), `subgroup_require_full_support` guard on short `Q6_K`, output-flag & live-input overlap safety guards on GDN state elision |
| `0005` (`e4b0f37`) | Zero-stall Vulkan MoE cache: pinned `Vulkan_Host` slot maps/scales, idle ReBAR mapped readback (`<= 64 KiB`), batched disjoint transfer writes, `VK_KHR_maintenance9` / concurrent queue sharing, `GGML_VK_PERF_LOGGER=1` sync fix (`+19–25%` decode at 256K–1M) |
| `0006` (`e14284e`) | `GGML_OP_TOP_K_CELLS` (`top_k_cells.comp`, `17` VGPRs, `100%` occ): eliminates dense `[n_kv, n_tok]` f16 QSA mask (`-256/-512/-939 MiB` VRAM at 256K/512K/1M) & compaction double-scan |
| `0007` (`7e734bd`) | Key-stationary Wave64 CM1 WMMA `lightning_indexer_cm1.comp` (`18.84 -> 4.00 ms` at 128K, `4.7×` faster, `0` spills) + tuned `3×/4×` sparse QSA crossover (`+16.8%` on 53K prefill at 256K) |
| `0008` (`556a3c1`) | Backport upstream Qwen4 MTP `#33778` (full `hc*n_embd` `nextn.hnorm`) + `#33702` (2D `mtp_eh_proj`) -> **`164.4 tok/s`** MTP-2 code (`150.5 tok/s` MTP-3) |
| `0009` (`252e45b`) | Opt-in Looped-Qwen4 `v4` recurrent depth (`--qwen4-loop`, `--qwen4-loop-cd`, `--qwen4-loop-cd-ref`): `T=2`/`T=3` middle-16 recurrence (`97.0 / 77.1 tok/s`, **`121.5 tok/s`** `T=3 + MTP-2`, `+415 / +805 MiB` at `128K`, 0 CPU splits, bit-exact when off) |
| `0010` (`0563c21`) | `--qsa-kv-host` (`Vulkan0_SysMem` non-`DEVICE_LOCAL` DDR5 sparse QSA KV): moves `5.6–10.6 GiB` QSA K/V off VRAM while keeping all 40 MoE layers (`ncmoe=0`), indexer, GDN & rotations in VRAM (`779 µs` total 10-layer PCIe FA @ `1M`, `0.0000%` PPL delta, byte-exact!) |
| `0011` (`1c21453`) | Unified `kpool` reserve fix (`-515 MiB` @ `1M`, `-2.7 GiB` @ `256K -np 4`) + `--idx-type`: unlocks **`1M q4_0` (`2,626 pp` / `108.4 tg`, `20.9 GiB`)**, **`1M Q8_0/Q8_0` (`2,313 pp` / `100.9 tg`, `20.9 GiB`)**, **`512K Looped T=3` (`62.9 tg`, `20.5 GiB`)**, and **`256K/512K/1M -np 4` (`322/318/300 tok/s` agg, `19.3–21.0 GiB`)** all at **`ncmoe=0`**! |
| `0012` (`2336431`) | Fused Wave32 `Q6_K` `hc_up` + `DSV4_HC_PRE` (`-80` dispatches, `684 -> 407 µs`, `53` VGPRs, 100% occ) + Fused `GDN` pre-ops (`q/k` L2-norm + `beta` sigmoid + `gate` softplus-mul inside scan, `-210` dispatches, `775 -> 244 µs`, `65` VGPRs): cuts 1M dispatches **`1,828 -> 1,538` (`-15.9%`)** & GPU time **`10,171 -> 9,098 µs` (`-10.6%`)**, lifting `0K` to **`139.8 tok/s`** and `128K` to **`119.1 tok/s`** (`+25.4%` vs stock), `0.0000%` PPL, byte-exact! |
| `0013` (`0703d64`) | Fused routed MoE `MUL_MAT_ID_VEC_GLU` (`IQ4_XS × Q8_1`, `124 -> 40` VGPRs, `31.2% -> 100%` Wave64 occ, `-80` dispatches) + shared-expert `SIGMOID_MUL_ADD` (`5` VGPRs, `249 -> 81 µs`, `-40` dispatches): cuts 1M dispatches to **`1,427`** (`-401` vs `0011`, `-22%`), pushing decode to **`143.2 tok/s`** (`0K`), **`121.5 tok/s`** (`128K`), **`113.5 tok/s`** (`256K Q8_0`), **`117.3 tok/s`** (`512K q4_0`), **`113.9 / 105.8 tok/s`** (`1M q4_0 / Q8_0`), `0.0000%` PPL, byte-exact! |
| `0014` (`6ca54c9`) | Dual-output `HC_POST_SIGMOID_RMS_NORM` (`13` VGPRs, `100%` occ, `-78` disp, `658 -> 288 µs`) + F32 `Q8_0` shared-expert `MUL_MAT_VEC_F32_GLU` (0 `Q8_1` barrier, `-80` disp) + `SIGMOID_DOT_MUL_ADD` (`14` VGPRs, `-40` disp): cuts 1M dispatches **`1,427 -> 1,238`** (`-590` vs `0011`) & GPU time **`8,251 -> 7,474 µs` (`-9.4%`)**, lifting decode to **`145.4 tok/s`** (`0K`, `+17.4%` vs stock), **`122.3 tok/s`** (`128K`, `+28.7%` vs stock), and **`114.2 tok/s`** (`1M q4_0`), `0.0000%` PPL, byte-exact! |
| `0015` (`521b88f`) | Ramp-up command submission (`32 -> 160 -> 400` dispatches) + Dual-Tile Load-Overlapped Routed MoE `IQ4_XS` GLU (`rows=2`, `47` VGPRs, `100%` Wave64 occ, Waitcnt `238 -> 123`, `790 -> 701 µs`) + 2×-Wave `Q6_K_HC_PRE` (`57` VGPRs, `100%` Wave32 occ, Waitcnt `49 -> 25`, `407 -> 386 µs`): smashes **`151.1 tok/s`** (`0K`, **`+22.0%`** vs stock), **`127.8 tok/s`** (`128K`, **`+34.5%`** vs stock), and **`117.8 tok/s`** (`1M q4_0`, **`2.38×`** pre-0005), `0.0000%` PPL, byte-exact! |
| `0016` (`830b33f`) | Fused MoE Router + TopK (`MUL_MAT_TOPK_MOE`, `51` VGPRs, `0` spills, `0 B` LDS, `-40` dispatches, `482.6 -> 337.1 µs`) + fast stateless CPU `record`/`elide` (empty-view fast-skip, integer-range hazard tracking, single-pass elision candidate collection): cuts `1M` dispatches to **`1,198`** (`-630` vs `0011`) and lifts decode to **`154.7 tok/s`** (`0K`, **`+24.9%`** vs stock) and **`129.7 tok/s`** (`128K`, **`+36.5%`** vs stock), `0.0000%` PPL, byte-exact! |
| `0017` (`2e73741`) | Fixed-shape `0`-spill RDNA 3 GEMVs (`Q5_K K=2048` `43` VGPRs / Waitcnt `23`, `Q4_K K=512` Wave32 `53` VGPRs / Waitcnt `31`, routed `IQ4_XS` GLU `K=2048` `30` VGPRs / Waitcnt `87`) + hoisted QSA `FILL`s (`-18` disp) + final-head `Q6_K_HC_PRE` (`il >= -1`, `-7` disp) + single-token WDDM submit ramp: cuts `1M` dispatches to **`1,168`** (`-660` vs `0011`), lifts **`1M` prefill to `2,781 tok/s` (`2.42×`)**, **`1M` decode to `119.4 tok/s` (`2.41×`)**, and `draft-mtp` to `160.8` fresh / **`198.5–201.3 tok/s`** edit, `0.0000%` PPL, byte-exact! |
| `0018` (`db8e4d6`) | Generation-tagged VRAM QSA Row Mirror for `--qsa-kv-host` (`qsa_mirror_plan` `8` VGPRs, `qsa_mirror_update` `10` VGPRs, `flash_attn_cm1_mirror` `131–132` VGPRs, `0` spills, lazy `23.1 / 43.1 MiB` VRAM, exact `SET_ROWS` slot invalidation & bulk generation bumps): cuts `1M Q8_0` `FLASH_ATTN_EXT` `1,098 -> 801 µs` (`1.37×`), lifting **`1M Q8_0` steady decode to `118.4 tok/s`** (`2,491 pp`) and **`1M q4_0` to `120.2 tok/s`** (`2,802 pp`), `0.0000%` PPL, byte-exact (`GGML_VK_QSA_MIRROR=0` to disable)! |
| `0019` (`bef99cc`) | One-Sync Fused MTP-1 (`blk.40` inside target KV, zero `ctx_dft`, zero catch-up decode, `build_post_sampling()`) + wide-vocab `argmax_wide.comp` (`22 / 11` VGPRs, `0` spills, `100%` Wave64 occ, replaces serial `argmax.comp` for `ne0 >= 16384`): lifts `draft-mtp (n=1)` from `157.8 -> 172.8` (host embd) and **`181.1 tok/s` fresh / `191.0 tok/s` edit** with `-ot ^token_embd\.weight$=Vulkan0` (`+23.4 tok/s` vs legacy `n=1`, `+20.2 tok/s` vs legacy `MTP-2`), `0.0000%` PPL (`LLAMA_MTP_FUSED=0` to toggle)! |
| `0020` (`7e9ca54`) | Loop4-HC v3.0 (`Depth-AttnRes` + Prompt-Split, `--qwen4-loop-prompt-passes` / `--qwen4-loop-decode-only`): auto-detects `depth_attnres_v3` sidecars (`51` T2 / `66` T3 tensors, preserving v4), mirrors Pass-0 K/V/indexer/conv/GDN into virtual slots on multi-token prefill -> **`81.0 tok/s`** short decode, **`2,451 tok/s`** 53K prefill (`1.50×` v4), exact 53K needle @ `19.5 GiB` VRAM! |
| `0021` (`6bb2473`) | D-MTP block-diffusion draft (`--spec-type draft-dmtp`): 111-tensor `dmtp-Qwen4-35B-A3B-BF16.gguf` loader & forward graph, `post_next_hc_mix` target taps `[0, 10, 20, 30, 39]`, fused `(T1, h_MTP)` 7-token drafting (`3.5 ms` 1-split Vulkan draft) -> **`372.9 tok/s` edit** (`260/267 = 97.4%` acc, byte-exact!), `335.7` (`n=5`), `172.5` fresh (`n=3`)! |
| `0022` (`92ac73c`) | Lossless session hot-vocab shortlist (`SPEC 2`, `mul_mat_vec_q6_k_shortlist.comp`, `52/71/87/105` VGPRs `n=1/2/6/8`, `0` spills, `LLAMA_MTP_SHORTLIST=0\|1`, `8,192` fixed shortlist on fused `blk.40` draft `lm_head`, full `248K` target verify -> **`185.0 fresh / 200.8–201.2 edit tok/s`**!) + targeted RDNA 3 `Q8_0`-only `use_default_rows` (`N>=5`, `GGML_VK_RDNA3_Q8_DEFAULT_ROWS=0\|1`, fixes `464 B` scratch spills -> D-MTP `n=7` `115.0 -> 136.4` fresh & `309.7 -> 372.9` edit, `+20%`!) |
| `0023` (`fb1b90c`) | D-MTP lossless session hot-vocab shortlist (`16,384` default = `12K` static + `4K` session, `LLAMA_DMTP_SHORTLIST=0\|1`, `LLAMA_DMTP_SHORTLIST_SIZE`): wires `GGML_OP_MUL_MAT_ROWS` (`87` VGPRs @ `n=6`, `0` spills, `splits=1`) into D-MTP's 6-slot draft `lm_head`, cutting draft `lm_head` `743.7 -> 23.9 µs` (`31.1×`) & `TOP_K` `391.2 -> 12.4 µs` (`31.7×`) -> **`182.9 fresh / 351.2 edit tok/s` (`n=5`, `100%` acc)** and **`166.8 fresh (+22%) / 381.9 edit tok/s` (`n=7`, `97.4%` acc, byte-exact, `20.62 GiB`)**! |
| `0024` (`ff65108`) | Stochastic GPU `top-k/top-p/min-p/temp` sampling inside One-Sync Fused MTP-1 (`sample_top_k.comp`, `15` VGPRs, `0` spills, `24,248/24,248` CPU test matches, `LLAMA_MTP_GPU_SAMPLE=0\|1`): eliminates ~64% non-argmax misses at `temp=1.0` -> lifts `temp=1.0, top_p=0.95, top_k=20` OpenCode decode **`115.9 -> 189.8 tok/s` (`+63.8%`!)** and `t=1` edit `202.6 -> 218.3 tok/s` (byte-exact, `0.0000%` PPL)! |
| `0025` (`d1cc705`) | Multi-token `N=2..8` RDNA 3 fusions (`mul_mat_vec_q6_k_hc_pre_n28.comp` + `dsv4_hc_post_rms_norm_n28.comp`, `49` RGA cases + `7` Wave32 checks = `0` spills, `GGML_VK_N28_FUSIONS=0\|1`, `HC_PRE` & `HC_POST` default-ON; `ROUTED_GLU`/`ROUTER`/`SHARED_GLU`/`SHARED_DOT` opt-in after per-family ablation): lifts Dual-Stream `T=1` **`203.8 -> 210.8 tok/s`** (`+3.5%`), Dual-Stream `Loop v3.0 T=3` **`113.0 -> 117.0 tok/s`** (`+3.5%`), Dec 7* `MTP-3` to **`198.5 t=1 / 256.3 edit tok/s`**, and D-MTP `n=7` edit **`371.9 -> 395.5 tok/s`** (`+23.5 tok/s`, byte-exact; `N=4` PPL `1.7434 -> 1.7447`, `2.11×` pass speedup)! |
| `0026` (`be2a669`) | Fast GPU-resident built-in MTP-2..4 (`ctx_dft` GPU hidden rows, catch-up skips FFN/`lm_head`, 1-token readback, `32K` lossless session shortlist default-ON, `LLAMA_MTP_FUSED=0\|LLAMA_MTP_SHORTLIST=0` opt-out) + Patch `0024` GPU sampling on `ngram-mod,draft-mtp` + multi-stream `--qwen4-loop-decode-only` fix (`ubatch.n_seq_tokens > 1`): lifts Dec 7* `MTP-3` **`210.2–215.1` fresh / `286.2–288.6` edit / `219.8` `t=1.0` / `224.7` @ 53K needle** (`0` extra VRAM!), `ngram+MTP3*` **`213.5 / 546.6–568.1 edit / 219.3 t=1`**, `Loop v3.0 T=3 -np 2` Prompt-Split `116.2` agg (`0.0000%` PPL)! |
| `0027` (`e40e7bd`) | RDNA 3 Wave32 INT8 CM1 prefill specializations for `ne11 ∈ [512, 1024]` (`Q8_0 M=260, K=8192` `32×64` + `split_k>=2` `-19.6%` GPU time `89.9→72.3 ms`; `Q5_K M=12288, K=2048` `64×64` `-7.0%` GPU time `161.6→150.3 ms`; `0` spills, `GGML_VK_PREFILL_OPT=0\|1`): interleaved `A/B/A/B` **`+1.30–1.53%`** `pp2048` (`3,599 / 3,956`) & real 53K sparse prefill **`2,865.1` (`ub=512`, `+1.46%`) / `3,271.5 tok/s` (`ub=1024`, `+1.65%`, `1.74×` stock)**, `0.0000%` PPL, byte-exact! |
| `0028` (`901320e`) | Split raw indexer keys to `Vulkan0_SysMem` + compact device `kpool` (`[128, n_cells/4+pad]`, `2,448 → 306 MiB` at `512K` `Loop4-HC v3.0 T=3`, `-2.09 GiB` VRAM, `-18` `CONCAT`s/step, `LLAMA_QSA_COMPACT_IDX=0\|1`) + lean MTP `ctx_dft` (`n_ubatch=64`, `q4_0` draft idx, `-550 MiB` VRAM): supercharges `start_qwen4_work.cmd` (`512K` `Q8_0/Q8_0` + `Q8_0` idx + `2× Loop v3.0 T=3` + `Fast MTP-3*`, `ncmoe=0`) to **`117.2` 1s `t=1` (`+51.7%`) / `158.7` 1s edit (`+111.1%`) / `159.1` 2s `t=1` (`+44.9%`) / `164.6` 2s mix (`+63.1%`) / `116.6` @ 53K needle (`+74.8%`)** at **`20.74 GiB` VRAM** (`0.0000%` PPL, byte-exact)! |
| `0029` (`e1fd0b0`) | Tooling only (no inference change): `llama-dump-tensors` writes `qx-oracle-v1` reference tensor dumps (teacher-forced `--schedule pN,dN,bN`, `--filter`, FNV-1a per payload) used as the parity oracle for the Rust engine in `engine/` (format: `engine/crates/qx-oracle/FORMAT.md`). |
| `0030` (`682e8b5`) | Tooling only: `llama-dump-tensors` records optional `src` / `view_src` graph links per dumped tensor (ties unnamed nodes to their inputs). |
| `0031` (`9bb02e5`) | 3 RDNA 3 decode megakernels (`moe_down_shared_fuse.comp` Wave32 50 VGPRs 0 B LDS 100% occ, `gdn_mega_step.comp` Wave64 77 VGPRs 1 KiB LDS `queuefamilycoherent`, `qsa_qkv_prep.comp` Wave64 19–20 VGPRs 0 B LDS 100% occ; all `0` spills / `0 B` scratch; env toggles `GGML_VK_RDNA3_{MOE_DOWN_FUSE,GDN_MEGA,QSA_QKV_PREP}=0\|1`): eliminates `~740` dispatches/token (`~1,168 -> ~428`) -> lifts `0K T=1 tg128` **`150.7 -> 166.9 tok/s`** (`+10.7%` peak / `+10.1%` avg; `+34.7%` vs stock), `4.8e-8..2.4e-7` L0–L5 max_abs, 100% byte-exact 128-tok greedy! |
| `0032` (`45b6fb7`) | True One-Sync `MTP-2..4` with folded accepted-only KV-only catch-up (`LLAMA_MTP_ONESYNC=0\|1`, default ON, `0.00 GiB` extra VRAM): folds `C` accepted-only `build_layer_attn_kv_only` catch-up tokens + `K=2..4` unrolled GPU-chained `blk.40` draft steps into ONE `ctx_dft` graph compute & ONE Vulkan sync (eliminating 3/4 WDDM syncs + `gf_res_prev` realloc ping-pong) -> stacked with `0031`, lifts **Base `128K MTP-3*`** to **`212.3` fresh / `249.1` `t=1` / `290.7` edit / `216.1` @ 53K**, **Base `512K Loop T=3` Work** to **`126.1` 1s `t=1` (`+7.3%`) / `167.1` 1s edit (`+8.5%`) / `160.7` 2s mix (`+7.4%`) / `129.2` @ 53K (`+7.9%`)**, and **Swift `512K Q8` Work** to **`212.8` 1s `t=1` (`+21.5%`!) / `270.0` 1s edit (`+18.5%`!) / `202.2` @ 53K (`+17.6%`!)** (byte-exact edit/needle, 62/62 `test-batch-alloc` pass)! |
| `0033` (`b59a1d6`) | RDNA 3 Prefill Stack (7 hardware-verified kernels, all `0` spills / `<= 32 KiB` LDS): `BF16→F16` CM1 WMMA (`ple_key` `12.1×`, `index_wq` `7.3×`, `ple_value` `10.5×`), `mul_mmq_cm1` `BK_STEP=2` (`Q5_K`) + extended `Q8_LOW_M`, Wave32 `F16` CM1 Chunked GDN (`gated_delta_net_f16_cm1.comp`, `C=16, V=32, 110 VGPRs, 21.25 KiB LDS`, `1.91×`), all-`N` `HC_POST_RMS_NORM`, fused `Q4_K` `MUL_MAT_ID+MUL` (`30.5→6.8 ms`), fused `IQ4_XS` `gate+up+SwiGLU` CM1 (`117 VGPRs, 16.8 KiB LDS`, `-20 ms`), & fused PLE dilated 1D dwconv+SiLU (`ple_dwconv_silu.comp`, `7 VGPRs`, `37.4×`) -> `pp2048` **`3,994` (`ub=512`, `+16.4%`) / `4,573` (`ub=1024`) / `4,862 tok/s` (`ub=2048`, `+41.7%`)** & **53K sparse prefill `3,479.0 tok/s` (`15.3s`, `1.85×` stock, `+40.5%` vs `0032`)** (`-0.09%` PPL, exact needle)! |
| `0034` (`f38434e`) | `N=1..4` RDNA 3 Decode Megakernels + `v_dot4_i32_i8` (`dotPacked4x8EXT`) MoE Down (`NUM_ROWS=4`, `55` VGPRs, `100%` Wave32 occ, `0` spills) + split `N=1` (`244 µs`) / `N=2..4` (`74` VGPRs, `490 µs`) `gdn_mega_step` + `N=1..4` `qsa_qkv_prep` (`20` VGPRs) + `N=2..4`-scoped routed & shared `GLU` (`GGML_VK_N24_{ROUTED,SHARED}_GLU`, leaving `N=5..8` D-MTP untouched) -> `pp64 ub=4` **`472.8 tok/s` (`+3.9%`)**, **Base `512K Loop T=3` Work** **`133.4` 1s `t=1` (`+5.8%`) / `175.6` edit (`+5.1%`) / `206.2` 2s mix (`+28.3%`!) / `136.9` @ 53K (`+6.0%`)**, **Base `128K MTP-3*`** **`293.6` edit / `217.3` @ 53K**, **Swift `512K Q8` Work** **`211.1` @ 53K (`+4.4%`)** (byte-exact 128-tok greedy, `+0.22%` `ub=4` PPL, 3/3 exact needle)! |

**Current Verified Numbers (`0001–0034`, ALL `ncmoe = 0` via `--qsa-kv-host`; `*` = Dec 7 official Qwen4 `blk.40` MTP weights `e45bb95` grafted via Unsloth `MTP/graft_mtp.py`, `3.07` mean acc):**
- **Prefill:** `pp2048 (0033, ub=512 / 1024 / 2048)` **`3,994 / 4,573 / 4,862 tok/s`** (`+16.4%` to `+41.7%` vs `0032`), `53K sparse (0033, ub=2048)` **`3,479.0 tok/s` (`15.3s`, `1.85×` stock `1,880`; `3,106` w/ MTP-3)**, `128K` **`2,544 tok/s`** (**`3.26×`** stock `781`), `200K` **`2,242 tok/s`** (**`3.61×`** stock `622`), `512K` **`2,621 tok/s`**, `1M q4_0` **`2,802 tok/s`** (**`2.44×`** pre-0005), `1M Q8_0` **`2,491 tok/s`**, `Loop4-HC v3.0 T=3 Prompt-Split (53K)` **`2,451 tok/s`** (`1.50×` v4).
- **Decode:** `0K Base (0031)` **`166.9 tok/s`** (`+34.7%` vs stock `123.9`, `~428` dispatches/tok!), `128K Base` **`129.7+ tok/s`** (`+36.5%` vs stock `95.0`), `256K Q8 KV` **`113.5+ tok/s`** (`19.5 GiB`), `512K q4` **`117.3+ tok/s`** (`19.9 GiB`), `1M q4 / Q8 KV` **`120.2 / 118.4 tok/s`** (`20.9 GiB`, **`2.42×`** pre-0005, **`Q8 ≈ 98.5%` of `q4` speed!**), **Zero-Draft Fused MTP-1 + GPU `t=1`** **`184.0–189.8 tok/s` (`t=1`)** / **`186.6` f0** / **`210.8–218.3` edit**, **Built-in One-Sync `MTP-3*` (`0031–0034`, `0` extra VRAM)** **`249.1 tok/s` (`t=1`)** / **`212.3` f0** / **`293.6` edit** / **`217.3` @ 53K needle**, **Base `512K Loop T=3` Work (`0031–0034`)** **`133.4` 1s `t=1` / `175.6` edit / `206.2` 2s mix / `136.9` @ 53K**, **Swift `512K Q8` Work (`0031–0034`)** **`212.8` 1s `t=1` / `270.0` edit / `232.4` 2s mix / `211.1` @ 53K**, **`ngram-mod,draft-mtp* (n=3)`** **`213.5` f0 / `546.6–568.1` edit / `219.3` `t=1`**, **D-MTP + 16K SL + `N=8` (`n=7/5`)** **`395.5 / 355.2 tok/s`** edit & **`183.5` (`n=5`)** fresh (`20.62 GiB`), **Dual-Stream `-np 2` (`T=1` / `Loop v3.0 T=3`)** **`210.8 / 116.2–117.0 tok/s` agg**, **Multi-Agent `4×` (`256K`/`512K`/`1M`)** **`322.2 / 317.9 / 300.2 tok/s` agg** (`19.3–21.0 GiB`).
- **Parity & ISA:** PPL `2.039 vs 2.039` (`0.0000%` delta; `0033` prefill `-0.09%`; `0034` `ub=4` `+0.22%`), byte-exact 128-tok Base/MTP-3/D-MTP greedy decode, 53K needle `0x7900XTX_A3B_42` recalled across all profiles (`Base 128K`, `Swift 512K Q8`, `Base 512K Loop T=3`, `1M`), `VGPR_SPILLS=0`, `SCRATCH_MEM=0`.

### Known Dead Ends / Reverted Experiments (Do NOT Retry)

- **Patch `0033`/`0034` Reverted Experiments:** `gated_delta_net_f16_cm1` `C=32` (`21.7→61.2 ms`, 2 WG/CU + 4× serial invert), `mul_mmq_cm1_id_iq4_xs_glu` `WN=32` (`65.4→80.3 ms`, 214 VGPRs / 3 waves), `Q4_K MUL` `BK_STEP=4` (`44.4→51.0 ms`, 2 WG/CU), `HC_PRE_ROWS=4` (`368→470 µs`), `DMMV_WG_SIZE_LARGE` small-M `Q8_0` (`165.1→164.3`), and `GGML_VK_RDNA3_MMVQ_R2` `NUM_ROWS=2` on `Q5_K/Q8_0/Q6_K` (`439→433` `pp64 ub=4`) — all regressed and reverted.

- **RDNA 3 Prefill Wave32 CM1 `MOE_TILE` (`BN=32/64/128`), `Q6_TILE` (`64×128`), & `Q8_TILE` (`M=2048, K=4096, 64×64`):** Interleaved `A/B/A` + `GGML_VK_PERF_LOGGER=1` hardware timers proved `MOE_TILE` (`+7.2 ms`, `-0.9%..-2.1%` wall), `Q6_TILE` (`+5.3 ms`, `-0.9%`), and `Q8_TILE` (`+5.8 ms`, `-0.8%`) all regressed vs stock CM1 prefill — dropped from Patch `0027` (kept only hardware-proven `Q5_TILE` `-7.0%` and `Q8_LOW_M` `-19.6%` for `ne11 ∈ [512, 1024]`).

- **Second-Queue Vulkan Async Compute L3 Prefetch (`Q5_K` only, RDNA 3 Windows WDDM):** Although RX 7900 XTX exposes 8 graphics-free compute queues (`Family 1`) + `VK_KHR_timeline_semaphore` and `async_l3_touch.comp` compiles to 23 VGPRs / 0 spills, exact GGUF tensor sizing (`16.5 MiB` per `Q5_K` vs 5–10 µs idle windows; routed MoE IDs unknown pre-router) + WDDM submit-record cost caps net speedup at **`+0.83%` at 0K** and **`-0.18%` at 128K / `np=2`** — shelved as sub-gate ROI.
- **`N=2..8` `ROUTED_GLU` (`NUM_COLS=1`), `ROUTER` (`N`-way reload), `SHARED_GLU`, & `SHARED_DOT`:** Per-family live ablation on `N=8` D-MTP proved `ROUTED_GLU` (`-8.4 edit`, loses cross-token weight reuse), `ROUTER` (`-23.6 fresh` + broke edit parity, 8× reload of 2 MiB weights), `SHARED_GLU` (`-13.9 fresh`), and `SHARED_DOT` (`-1.1 edit`) all regressed vs keeping ONLY `HC_PRE` + `HC_POST` default-ON in Patch `0025` (kept opt-in via env vars for future experiments).

- **Same-Queue Infinity Cache `prefetch_touch` / `prefetch_touch_id` (RDNA 3 Vulkan):** Live Gate B (`GGML_VK_PREFETCH_GATE=1`) proved L3 residency is real (`Q5_K` cold `24.25 µs ->` L3-warm `9.13 µs`, `2.65×` / `5,509 GFLOPS/s`), **however** emitting `prefetch_touch` on the same compute queue regressed all 13 tested configs (`141.3–153.6` vs `154.45 tok/s`) because same-queue `vkCmdPipelineBarrier` drains in-flight prefetch waves and extra CP/descriptor dispatches exceed `5–10 µs` trigger windows. True L3 prefetch overlap requires a separate Vulkan async compute queue or fused kernel epilogue.
- **RDNA 3 `use_default_rows` (`rows=2` vs `rows=4`) for `Q5_K`/`IQ4_XS` at `N=5..8`:** Eliminated offline scratch spills, but regressed live multi-token `ngram-mod,draft-mtp` refactor decode (`193.8 -> 153.7 tok/s`) because `rows=4` amortizes `Q8_1` activation loads across 4 output rows. *(Note: applying `use_default_rows` ONLY to `Q8_0` in Patch `0022` IS a huge `+19–20%` win on D-MTP `N=8` verify!)*
- **AMD `DMMV_WG_SIZE_LARGE` (`256` threads) on small-M/large-K (`m <= 512 && k >= 2048`):** Regressed `143.2 -> 142.2` (`0K`) and `121.5 -> 118.9` (`128K`) due to hybrid LDS reduction `barrier()` overhead on AMD Wave64.

- **Shared-expert `Q8_0` `MUL_MAT_VEC_GLU` over `Q8_1`:** In `build_layer_ffn`, `ffn_down_exps` runs between routed MoE and shared-expert projections and overwrites `prealloc_y`; forcing `Q8_0` shared-expert onto `Q8_1` triggers 40 extra `quantize_q8_1` dispatches + pipeline barriers, costing `-3.0 tok/s` vs keeping shared-expert `Q8_0` on F32.

- **Packed 4-word `IQ4_XS` register LUT:** Removed 736 `ds_load`s but blew up `Waitcnt` (`560 -> 1,325`) and dropped `tg128` (`136.02 -> 130.48`).
- **Narrower CM1 prefill tiles (`BN=16/32`):** Regressed `pp512` at both 0K and 128K.
- **GDN `PACKED_ROWS`, GDN Wave32, GDN 16-lane reduction:** Regressed throughput or drifted PPL (`2.039 -> 2.049`).
- **`lightning_indexer` Wave32 & plain (non-WMMA) key-stationary:** Wave32 regressed (`1,881 vs 1,233 us`), and plain scalar key-stationary regressed `~19%` (compute-bound — CM1 WMMA Wave64 won `4.7×`).
- **Direct ReBAR mapped writes for MoE cache uploads:** Slowed 256K vs pinned `Vulkan_Host` transfer queue; keep pinned transfers for uploads and ReBAR mapped reads only for small idle readbacks (`<= 64 KiB`).
- **Per-subgroup LDS histogram in `topk_radix_select.comp`:** Flat/regressed (`137 -> 141 us`); time is in the 4 row re-reads, not atomic contention.
- **GDN in-place state elision:** Must preserve the `GGML_TENSOR_FLAG_OUTPUT` and live-input overlap checks added in `0004` (`aff21f8`).

---

## Directory Layout & Git Safety Rules

| Path | Purpose | Policy |
|---|---|---|
| `llama.cpp/` | Separate git repo (`rdna3-qwen4-opt` off `0570c97`) | **NEVER push to `ggml-org/llama.cpp`** — export commits to `patches/` instead |
| `llama.cpp/build/` | Ninja/CMake build dir (`bin/`, `vulkan-shaders.spv/`) | Rebuild via `cmd /c "scripts\env.cmd && cmake --build llama.cpp\build --parallel"` (`llvm-mingw` needs `-D_WIN32_WINNT=0x0A00 -DNTDDI_VERSION=0x0A000000`) |
| `engine/` | Rust + Vulkan dedicated Qwen4 engine (Cargo workspace, see `engine/AGENTS.md` + `engine/PLAN.md`) | Run `cargo xtask check` before hand-off; GPU work only via `cargo xtask` (GPU lock + `llama-*` guard) |
| `patches/` | Exported `git format-patch` series (`0001..0032`) from `llama.cpp/` | Keep synced whenever `llama.cpp/` commits change; push only via outer repo (`IdioticRemi/qwen-rdna3-exp`) |
| `bin-stock/` | Untouched stock reference binaries (`0570c97`) | **READ-ONLY — NEVER overwrite or modify** |
| `models/` | Local GGUF weights + `Q8_0` Engram PLE + `dflash2` Q8_0 (gitignored) | Read-only |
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
| `scripts/start_qwen4_tailnet.{cmd,ps1}` | Tailnet `llama-server` with `-Profile auto\|safe\|balanced\|max\|256k\|256k-q8\|512k\|1m\|agents\|agents-512k`, `-Parallel`, `-Dmtp` (`-DmtpDraftMax 5\|7`), `-LoopV3`, `-LoopDecodeOnly`, `-Loop` (`-LoopDepth 2\|3`, `-LoopCd`), live WDDM check, `.api-key.txt`, auto `Q8_0` PLE | `.\scripts\start_qwen4_tailnet.cmd [-Dmtp] [-LoopV3 -LoopDecodeOnly] [-Profile agents]` |
| `scripts/start_qwen4_server.{cmd,ps1}` | Localhost (`127.0.0.1`) `llama-server` with identical profile, `-Parallel`, `-Loop`, & WDDM logic | `.\scripts\start_qwen4_server.cmd [-Profile agents] [-Parallel N] [-Loop]` |
| `scripts/bench_multi_agent.py` | Multi-stream (`-np 2`/`-np 4`) SSE throughput, ITL stall-spike, RAM-cache restore, and unified KV-overflow benchmark | `python scripts/bench_multi_agent.py --configs A,B,F,C,D` |
| `scripts/convert_qwen4_loop_gguf.py` | Pure-Python stdlib converter from `Looped-Qwen4-35B-A3B` `mlx/default_t{2,3}` safetensors to GGUF v3 sidecars | `python scripts/convert_qwen4_loop_gguf.py --in-dir ... --out ...` |
| `scripts/vk_hw_caps.py` | Live RX 7900 XTX Vulkan spec card + WMMA shapes | `python scripts/vk_hw_caps.py [--json]` |
| `scripts/rga_analyze.py` | Compile `.comp` or inspect `.spv` via `glslc` + `rga` (`gfx1100`): VGPRs, SGPRs, LDS, spills, Wave32/64 occupancy, ISA mix, `--diff`, `--livereg`, `--dump-isa` | `python scripts/rga_analyze.py lightning_indexer_f32_cm1 --spec 0=8 --spec 1=34 --spec 2=256` |
| `scripts/shader_gate.py` | Single-command AutoKernel/AKO gate: incremental build -> RGA check -> parity -> `llama-bench` + `GGML_VK_PERF_LOGGER=1` -> `bench_results/shader_experiments.jsonl` | `python scripts/shader_gate.py --name exp1 --hypothesis "..." --shaders <spv>` |
| `scripts/verify_parity.py` | Perplexity (`<=0.5%` delta), greedy decode, optional `--mtp` & `--sparse-check` vs `bin-stock/` | `python scripts/verify_parity.py --opt llama.cpp/build/bin --sparse-check` |
| `scripts/parse_vk_perf.py` | Ranks `GGML_VK_PERF_LOGGER=1` GPU kernel timings by category and exact op (auto-decodes UTF-16LE PS logs) | `python scripts/parse_vk_perf.py <logfile> [top_n]` |
| `scripts/vram_bench.py` | Hardened WDDM Dedicated/Shared VRAM sampler (UTF-8 stdio, `try/finally` child reaping, refuses concurrent `llama-*` runs) | `python scripts/vram_bench.py --perf-log -- llama.cpp/build/bin/llama-bench.exe ...` |
| `scripts/env.ps1` / `env.cmd` | Adds local `cmake`, `ninja`, `llvm-mingw`, `VulkanSDK/Bin` to PATH & disables overlays | `cmd /c "scripts\env.cmd && cmake --build llama.cpp\build --parallel"` |

---

## Mandatory Kernel Optimization Rule

**Never keep a shader change without passing all three gates:**
1. **Profile first:** Identify the hottest kernel via `GGML_VK_PERF_LOGGER=1` + `scripts/parse_vk_perf.py` before editing code (strictly one GPU process at a time, making sure no `llama-*` process is occupying VRAM first).
2. **Inspect RDNA 3 ISA & occupancy:** Run `scripts/rga_analyze.py` with realistic `--spec` constants (check `--list-spec` first so `local_size_x_id=0` is not left at `1`), verifying zero register spills (`SCRATCH_MEM=0`), VGPR cliff impact, and ISA mix diff (`--diff baseline.json`).
3. **Verify parity & speedup:** Run `scripts/shader_gate.py` (or `scripts/verify_parity.py --sparse-check` + `llama-bench` against `bin-stock/`). Revert immediately on parity failure, register spill regression without net gain, or flat/regressed tok/s.

---

## Project-Local Skills

Load these skills when working on Vulkan shaders in this repo (mirrored identically in `.agents/skills/` and `.claude/skills/`):
- **`rdna3-vulkan-kernel`**: RDNA 3 (`gfx1100`) microarchitecture & Vulkan compute optimization playbook (Wave32 vs Wave64, VGPR cliffs, 32 KiB WG / 64 KiB CU LDS banking, Infinity Cache coalescing, CM1 WMMA, dequant/LUT pitfalls, `rga_analyze.py` recipes).
- **`kernel-opt-loop`**: Closed-loop `AutoKernel`/`AKO`-style experiment loop using `shader_gate.py`, `GGML_VK_PERF_LOGGER=1`, `parse_vk_perf.py`, and `verify_parity.py`.
