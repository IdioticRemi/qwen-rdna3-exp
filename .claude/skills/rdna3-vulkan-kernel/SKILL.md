---
name: rdna3-vulkan-kernel
description: AMD RDNA 3 (gfx1100 / RX 7900 XTX) Vulkan compute shader optimization playbook covering Wave32 vs Wave64, VGPR occupancy cliffs, 32 KiB/64 KiB LDS banking, 96 MiB Infinity Cache coalescing, VK_KHR_cooperative_matrix WMMA, dequant/LUT pitfalls, and rga_analyze.py / vk_hw_caps.py usage.
---

# RDNA 3 (`gfx1100`) Vulkan Compute Kernel Playbook

Use this playbook whenever reading, writing, or optimizing GLSL `.comp`/`.glsl` compute shaders in `llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/` for the **AMD Radeon RX 7900 XTX (`gfx1100`)**.

## 1. Ground Truth First (Never Hallucinate Limits)

Run the live hardware spec card before designing tiles, shared memory layouts, or subgroup algorithms:

```powershell
python scripts/vk_hw_caps.py
```

Verified RX 7900 XTX (`gfx1100`, AMD Windows proprietary LLPC driver) facts:
- **Compute units:** 96 CUs (48 WGPs, 192 SIMD32).
- **VGPRs:** 1,536 per SIMD32, max 256 per thread, 106 SGPRs/wave, max 16 waves/SIMD32.
- **Shared Memory (LDS):** Vulkan `maxComputeSharedMemorySize` is **32,768 B (32 KiB) per workgroup** on AMD Windows LLPC. Hardware LDS is **64 KiB per CU** (128 KiB per WGP), 32 banks x 4 B. Never exceed 32 KiB per workgroup; target <= 16 KiB or <= 21 KiB if you need 3-4 workgroups/CU.
- **Subgroups:** Default `subgroupSize = 64`, supported `32..64` (`VK_EXT_subgroup_size_control` supported in compute).
- **Cooperative Matrix (WMMA):** Only **`VK_KHR_cooperative_matrix` (CM1)** is supported (`VK_NV_cooperative_matrix2` / CM2 is **absent**). Supported shapes are strictly **`16x16x16` Subgroup scope**: `f16*f16->f32`, `f16*f16->f16`, and `{s8,u8}*{s8,u8}->s32`.
- **Int8 Dot Product:** 4x8-bit packed `sdot`/`udot`/`sudot` is hardware-accelerated (`v_dot4_i32_i8`, etc.); 16-bit int dot is not.
- **Push Constants:** 256 B max.
- **Memory Hierarchy:** 24 GiB GDDR6 (~960 GB/s, 384-bit, ReBAR enabled), **96 MiB Infinity Cache (L3)**, 6 MiB L2, 32 KiB L0/CU.

## 2. Wave32 vs Wave64 & VGPR Occupancy Cliffs

On `gfx1100`, VGPRs are allocated in discrete granules from the 1,536-VGPR/SIMD32 file (hard cap: 16 waves/SIMD):

| Wave32 VGPRs/thread | Allocated (granule 24) | Waves / SIMD32 | Occupancy |
|---:|---:|---:|---:|
| `1..96` | `24..96` | **16** | **100.0%** |
| `97..120` | `120` | **12** | **75.0%** |
| `121..144` | `144` | **10** | **62.5%** |
| `145..168` | `168` | **9** | **56.3%** |
| `169..192` | `192` | **8** | **50.0%** |
| `193..216` | `216` | **7** | **43.8%** |
| `217..240` | `240` | **6** | **37.5%** |

- **Wave64** consumes 2x physical 32-lane register slots (granule 12 -> 24 physical VGPRs): `<=48` VGPRs = 16w, `49..60` = 12w, `61..72` = 10w, `73..84` = 9w, `85..96` = 8w.
- **Wave32 advantages:** Enables **VOPD dual-issue** (`v_dual_fmac_f32 :: v_dual_fmac_f32` — 2x FP32 VALU throughput per cycle), half the VGPR footprint for register-heavy tiles, lower intra-wave divergence, and lower subgroup reduction latency.
- **Wave64 advantages:** Half the wave-management/SALU overhead and sometimes lower VGPR count on simple memory-bound loops when a 64-thread workgroup avoids cross-wave LDS reductions (`subgroupAdd` spans all 64 threads with zero `barrier()`).
- **Zero-spill rule:** `SCRATCH_MEM > 0` or `scratch_load`/`scratch_store` in ISA is almost always catastrophic on RDNA 3. Check `rga_analyze.py --livereg` to find the exact ISA line causing peak live VGPRs.

## 3. LDS Banking & Synchronization

- RDNA 3 LDS has **32 banks x 4 bytes** (128-byte stride wraps to the same bank).
- Pad 2D shared-memory rows (e.g., `BK + 4` or `+ 8` `f16` elements / `+ 1` `vec4`) when threads read strided columns to prevent 32-way bank conflicts.
- Prefer **wave-level `subgroupAdd` / `subgroupShuffle` / `ds_bpermute`** over LDS tree reductions whenever the reduction fits in one subgroup (saves `ds_store`, `ds_load`, and `s_barrier`).
- Minimize `s_barrier` inside inner `K` loops; double-buffer or fuse independent loads before a single barrier.

## 4. Memory Coalescing & 96 MiB Infinity Cache

- Decode (`tg`, `mul_mat_vec*`) is **memory-bandwidth bound** (~960 GB/s GDDR6, or higher when hot weights/KV fit in 96 MiB L3).
- Ensure adjacent lanes in a wave read contiguous addresses (`global_load_b128` / `buffer_load_b128` via `vec4` / `uvec4` / `packed32` views). Strided scalar byte/short loads waste memory transactions and issue slots.
- Hoist uniform loads into SGPRs (`s_load_*`) by keeping loop invariants and block pointers uniform across the wave.
- In MoE (`mul_mat_vec_id` / `matmul_id`), active expert weights (~3B params in IQ4_XS ≈ 1.8 GB) exceed the 96 MiB L3, while activations and KV heads can reside in L3 — keep activation vectors `B` reused across multiple output rows (`NUM_ROWS=2..4`) and columns (`NUM_COLS` in MTP/prefill) so weights are streamed once per dispatch.

## 5. `VK_KHR_cooperative_matrix` (WMMA) Guidelines

- RDNA 3 WMMA executes `v_wmma_f32_16x16x16_f16` (or `f16`/`i32` variants) at Subgroup scope.
- In Wave32, each `16x16` `f32` accumulator holds 8 VGPRs/lane (`256 / 32`). Watch total VGPR count against the `96` and `120` cliffs when choosing `WMITER` / `WM` / `WN`.
- Only use CM1 paths for prefill / larger `N` (or batched MTP) where arithmetic intensity justifies staging dequantized tiles through LDS; small-`N` decode stays faster on direct `mul_mat_vec` / `mul_mmq` unless `N >= 16`.

## 6. Avoiding Dequant & LUT Bottlenecks

- Quant formats like `IQ4_XS` / `IQ4_NL` use a 16-entry lookup table (`kvalues_iq4nl`). If stored in shared memory, every nibble lookup emits an `ds_load` (often 100+ `ds_load` ops per superblock), stalling on `s_waitcnt lgkmcnt(0)` and competing with LDS bandwidth.
- Prefer register-resident LUTs, bit-manipulation / polynomial / `v_perm_b32` style unpacks when shorter, or vectorize `unpack8` + hoist per-subblock scale `d * scale` outside the inner `l` loop so inner loops are pure `fma` chains.
- **Empirical `gfx1100` caution:** A packed 4-word register LUT for `IQ4_XS` removed 736 `ds_load`s on paper but raised `Waitcnt` from `560 -> 1,325` and regressed `tg128` (`136.0 -> 130.5`) — always verify LUT changes with `rga_analyze.py` + `shader_gate.py`.
- Avoid per-lane divergent branches inside dequant loops; use branchless bitmasks/selects (`mix`, `bitfieldExtract`).

## 7. Exact Analysis Commands (`scripts/rga_analyze.py`)

**CRITICAL:** Most `llama.cpp` Vulkan shaders use `layout(local_size_x_id = 0) in;` and other specialization constants. If you run RGA without `--spec`, `local_size_x` defaults to `1` and LLPC dead-code-eliminates the inner loop! Always inspect `--list-spec` first and pass realistic `--spec` values.

```powershell
# 1. Inspect specialization constants on a built SPV variant
python scripts/rga_analyze.py mul_mat_vec_iq4_xs_f16_f32 --list-spec

# 2. Analyze Wave32 (SpecId 0=32) + live VGPR peak and save baseline JSON
python scripts/rga_analyze.py mul_mat_vec_iq4_xs_f16_f32 --spec 0=32 --spec 1=2 --spec 2=1 --livereg --json-out bench_results/rga_base.json

# 3. Compare Wave64 (or an edited shader) against baseline JSON
python scripts/rga_analyze.py mul_mat_vec_iq4_xs_f16_f32 --spec 0=64 --spec 1=2 --spec 2=1 --diff bench_results/rga_base.json

# 4. Compile & analyze a .comp directly with glslc defines + spirv-val
python scripts/rga_analyze.py llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq4_xs.comp `
  -D DATA_A_IQ4_XS=1 -D A_TYPE=block_iq4_xs -D A_TYPE_PACKED32=block_iq4_xs_packed32 `
  -D B_TYPE=float -D B_TYPEV4=vec4 -D D_TYPE=float -D FLOAT_TYPE=float -D FLOAT_TYPE_VEC2=vec2 `
  -D ACC_TYPE=float -D LOAD_VEC_A=1 -D LOAD_VEC_B=4 --spec 0=32 --spec 1=2 --spec 2=1 --validate

# 5. Analyze a CM1 cooperative-matrix matmul shader (named spec constants supported!)
python scripts/rga_analyze.py matmul_id_subgroup_iq4_xs_f16_cm1 `
  --spec BLOCK_SIZE=128 --spec BM=64 --spec BN=64 --spec BK=32 `
  --spec WM=32 --spec WN=32 --spec WMITER=2 --spec TM=16 --spec TN=16 --spec TK=16 `
  --spec WARP=32 --spec ALIGNED=1 --spec SHMEM_STRIDE_PAD=0 --spec APPLY_SLM_A_RESHAPE=0

# 6. Inspect actual gfx1100 assembly lines
python scripts/rga_analyze.py mul_mat_vec_iq4_xs_f16_f32 --spec 0=32 --spec 1=2 --spec 2=1 --dump-isa 120
```
