# Phase 3a recorded 40-layer Vulkan decode

**Faithful replay hit STOP. The CM1 and scalar fused modes landed in REVIEW.** All three miss the end-to-end numerical thresholds despite 8/8 top-1 agreement.

## Decode and test setup

The library reuses the Phase 2 layer chains in trunk order, with the layer-1 Engram before that layer's attention normalization. It keeps all 40 blocks, the token embedding, the output head, and the N=1 runtime state on the RX 7900 XTX. It maps the Q8_0 Engram table on the host and hashes and dequantizes its 16 rows into coherent ReBAR storage for each token. The GPU head runs argmax and returns one 32-bit token ID through mapped memory. [Token plan](C:/Users/exor/.t3/projects/qwen-rdna3-exp/engine/crates/qx-model/src/decode/token.rs)

The fixed 256-cell sequence covers exactly the fork's padded dense QSA extent through position 255. Its 64 pool slots can represent all 64 possible four-cell groups, and the attention mask excludes inactive groups and cells. K/V and raw/pooled index keys use Q8_0, with raw and pooled halves in the fork's paired row layout. Dispatch counts stay fixed. Coherent ReBAR buffer fields carry position, token ID, live length, cache row IDs, pool mask and tail. The scalar mode uses the same contiguous live cells and loads their count from storage. This phase has one contiguous sequence and no wraparound or sparse crossover.

The oracle supplies the 32-token prefill checkpoint. GDN state and GDN/PLE convolution history come from the inputs to step 1. QSA K/V and raw keys come from step 0, with the completed pooled keys interleaved into the corresponding rows. The optimized GDN ring is populated from the three linear history taps. This preserves the fork's batched prefill numerics while testing only n=1 decode. Oracle tokens 32 to 39 are replayed consecutively after one restore per mode, with no injection of oracle activations between decode steps. [GPU test](C:/Users/exor/.t3/projects/qwen-rdna3-exp/engine/crates/qx-model/tests/token_replay_gpu.rs)

## Correctness

Each row reports the minimum cosine over all 40 `l_last` outputs, the layer where it occurs, both ordered and set matches for the top-8 IDs, `KL(oracle || engine)` in nats, and the GPU argmax. The oracle argmax equals the listed ID in every row. The validated run emitted zero validation errors. [Raw per-layer and per-step metrics](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/phase3a.log:3581)

| Mode | Step | Min. cosine | Layer | Ordered IDs | ID sets | KL | Top-1 ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faithful | 1 | 0.99995593825 | 39 | 39/40 | 40/40 | 1.741e-07 | 921 |
| Faithful | 2 | 0.99973844767 | 39 | 34/40 | 39/40 | 9.589e-05 | 834 |
| Faithful | 3 | 0.99995252064 | 38 | 39/40 | 40/40 | 1.424e-09 | 1 |
| Faithful | 4 | 0.98428445297 | 23 | 11/40 | 21/40 | 5.691e-03 | 845 |
| Faithful | 5 | 0.99991100155 | 22 | 38/40 | 40/40 | 3.028e-04 | 636 |
| Faithful | 6 | 0.99990425030 | 39 | 36/40 | 40/40 | 5.329e-04 | 361 |
| Faithful | 7 | 0.99990082823 | 39 | 38/40 | 40/40 | 1.225e-03 | 19086 |
| Faithful | 8 | 0.99943154538 | 39 | 34/40 | 38/40 | 6.261e-08 | 29 |
| Fused + CM1 | 1 | 0.99996023157 | 39 | 38/40 | 40/40 | 6.188e-08 | 921 |
| Fused + CM1 | 2 | 0.99996545178 | 39 | 39/40 | 40/40 | 1.857e-05 | 834 |
| Fused + CM1 | 3 | 0.99996602014 | 39 | 35/40 | 40/40 | 4.241e-09 | 1 |
| Fused + CM1 | 4 | 0.99682153791 | 21 | 25/40 | 33/40 | 2.298e-03 | 845 |
| Fused + CM1 | 5 | 0.99995697348 | 22 | 39/40 | 40/40 | 2.348e-04 | 636 |
| Fused + CM1 | 6 | 0.99735130979 | 39 | 30/40 | 34/40 | 2.188e-03 | 361 |
| Fused + CM1 | 7 | 0.99973379029 | 39 | 39/40 | 40/40 | 1.397e-03 | 19086 |
| Fused + CM1 | 8 | 0.99713728160 | 39 | 31/40 | 35/40 | 2.779e-07 | 29 |
| Fused + scalar | 1 | 0.99754960890 | 39 | 20/40 | 33/40 | 8.601e-07 | 921 |
| Fused + scalar | 2 | 0.99858001399 | 39 | 29/40 | 36/40 | 3.671e-04 | 834 |
| Fused + scalar | 3 | 0.99845875990 | 36 | 28/40 | 33/40 | 6.221e-08 | 1 |
| Fused + scalar | 4 | 0.98817229353 | 22 | 12/40 | 25/40 | 6.764e-03 | 845 |
| Fused + scalar | 5 | 0.99988693763 | 22 | 38/40 | 40/40 | 3.544e-04 | 636 |
| Fused + scalar | 6 | 0.99821168668 | 39 | 34/40 | 36/40 | 3.071e-03 | 361 |
| Fused + scalar | 7 | 0.99979547170 | 39 | 38/40 | 40/40 | 1.233e-03 | 19086 |
| Fused + scalar | 8 | 0.99941786501 | 39 | 33/40 | 38/40 | 5.972e-08 | 29 |

Mean KL was **9.809e-04** faithful, **7.671e-04** fused with CM1, and **1.474e-03** fused with scalar attention against a target of **1.0e-5**. All three also missed the **0.99999** layer-cosine and exact router-ID requirements.

The faithful diagnosis found a normalized max error of **9.05e-8** at step 1 layer 0. On that step the layer-output error reached **2.18e-4** at layer 7 and **7.92e-4** at layer 9. At step 4, layer 6 was the first router set mismatch and 19 of 40 layers eventually selected a different set. This is consistent with small differences in the ported fused kernels propagating through activation quantization and router cutoffs. The exact arithmetic divergence remains open. Phase 2 found bitwise parity for individual unfused operations and small differences for the GDN pre-scan and the MoE fused router/down on oracle inputs. The scalar attention's different arithmetic adds another source of drift. [Replay diagnostic](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/phase3a.log:1122) | [Phase 2 GDN comparison](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/hc_gdn_oracle.log:278) | [Phase 2 MoE comparison](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/matvec_oracle.log:420)

## Timing and memory

Each mode had 24 warm-up steps and 200 measured replays at positions 56 to 255. All modes ran the same teacher-forced continuation generated once with the faithful mode, which also warmed the host Engram rows. Two GPU timestamps bracket the replay including argmax. Wall throughput uses the sum of step times including CPU Engram gather, mapped input writes, submit/wait, timestamp retrieval and mapped argmax readback. Oracle captures and validation were disabled during timing. The gate uses the GPU median.

| Mode | GPU median ms/tok | GPU mean | p10 to p90 | Wall tok/s | Phase 2 projected GPU ms/tok | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Faithful | 6.498 | 6.498 | 6.472 to 6.529 | 151.08 | 6.44 | **STOP** |
| Fused + CM1 | 5.780 | 5.779 | 5.732 to 5.808 | 169.47 | 5.72 | **REVIEW** |
| Fused + scalar | 5.684 | 5.669 | 5.555 to 5.742 | 172.60 | 5.52 | **REVIEW** |

The fork's recorded short-context reference is **154.7 tok/s**, or **6.46 ms/token wall**. Faithful replay was 2.3% below that wall throughput. Fused CM1 and fused scalar were 9.6% and 11.6% above it, respectively. Their GPU medians were 0.72 ms and 0.81 ms below faithful replay. The 56 to 127 position slice measured 6.489, 5.760 and 5.603 ms for the three modes. At positions 128 to 255, the medians were 6.502, 5.790 and 5.713 ms. CM1's p90 is above the 5.8 ms review ceiling. The earlier run's 124.26 tok/s first-pass faithful result preceded the common Engram warm-up and was excluded from the final comparison. [Final timing raw samples](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/phase3a.log:4668) | [Phase 2 projections](C:/Users/exor/.t3/projects/qwen-rdna3-exp/engine/docs/opt-verdict.md)

The preflight estimated **19,245 MiB** and required **1,024 MiB** of additional headroom against the lower of the live Vulkan budget and the WDDM ceiling less desktop usage. Initial Vulkan budget was **23,748 MiB**, with **1,219 MiB** of desktop usage on the final runs. The process-local dedicated heap peaked at **19,200.88 MiB (18.75 GiB)** across validated parity and timing. The highest system-wide dedicated sample taken after a timing arm was **20,450.79 MiB (19.97 GiB)**. Vulkan heap usage was sampled across replay steps, and the system figure is a sampled reading. [VRAM samples](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/phase3a.log:5270)

## Runtime changes and verification

- `qx-vk` adds `Gpu::record`, `Recorded`, and `Gpu::replay`. Each recording owns a command pool and reuses its timestamp queries, and borrows bound buffers and pipelines until dropped. It shares queue, fence, and result retrieval with `Gpu::run`. Submission errors during fence wait drain the queue before returning resource borrows. Timestamp reset is recorded when the first timestamp is requested. [Recording and submission](C:/Users/exor/.t3/projects/qwen-rdna3-exp/engine/crates/qx-vk/src/gpu.rs)
- `qx-vk` enables mapped `Buffer::write(&self)` between synchronous replays with thread-confined resources, and adds a shader/transfer-to-host readback barrier. Staged `Gpu::download` orders the transfer after GPU producers and makes it visible before the CPU read. [Mapped buffer](C:/Users/exor/.t3/projects/qwen-rdna3-exp/engine/crates/qx-vk/src/buffer.rs) | [Readback](C:/Users/exor/.t3/projects/qwen-rdna3-exp/engine/crates/qx-vk/src/gpu.rs)
- `qx-vk` exposes the aggregate preflight with a minimum caller-specified margin and fails large reservations when the WDDM dedicated-memory counter is unavailable. [WDDM budget check](C:/Users/exor/.t3/projects/qwen-rdna3-exp/engine/crates/qx-vk/src/device.rs)
- The new Q5_K embedding lookup is a specialization of the ported GET_ROWS source. The opt GDN step reads position from storage and opt scalar attention reads the live length from storage. RGA on the shipped SPIR-V measured 58, 38 and 25 VGPRs for opt GDN, opt scalar and Q5_K lookup respectively, with zero spills and zero scratch. GDN grew from 56 to 58 VGPRs in the same Wave64 occupancy band. Scalar stayed at 38. The three production fusions enabled in the CM1 arm are the GDN step, MoE router plus fused down, and QKV prep.
- `cargo xtask check` passed. The opt kernel suite passed 8/8 and the lifted matched layer replay suite passed 2/2 under Vulkan validation. The full-model parity test deliberately reports a failure at the Phase 3 thresholds. [Raw output](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/phase3a.log)

## Orchestrator decision

The CM1 arm still needs **0.78 ms/token** of GPU savings to reach GO and a demonstrated route to the end-to-end parity targets. A bounded Phase 3b investigation would start by tracing rounding boundaries through the first failing token-layers, then measuring improvements with a CM1-compatible attention path. Phase 2 measured a roughly 1.15 ms/token scalar attention penalty across ten layers at the sparse needle working set, so its short-context result cannot establish a long-context path. Decide whether that Phase 3b investigation is justified or apply the plan's STOP branch and preserve the engine as a kernel lab. [Phase 3 gate](C:/Users/exor/.t3/projects/qwen-rdna3-exp/engine/PLAN.md:104) | [Long-context attention measurements](C:/Users/exor/.t3/projects/qwen-rdna3-exp/engine/docs/opt-verdict.md)
