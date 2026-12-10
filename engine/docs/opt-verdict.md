# Experimental decode fusions on RX 7900 XTX

The short-context replay projects **5.52 ms/token with layer endpoints only**, down from **6.44 ms** in the paired faithful run. All five prototypes meet the layer cosine criterion on the captured cases and repeated bitwise across 20 runs. The scalar attention path takes **142.45 µs per QSA layer at 2,051 sparse slots**, versus **27.05 µs** for CM1 plus its epilogue. Retain the scalar path for the measured short workload and use CM1 at long context.

## Correctness

Normalized error is relative L2, `||output − oracle||₂ / ||oracle||₂`. The table takes the largest error and smallest cosine independently over each set. “1.000000000000” is the precision printed in the raw log.

| Shader or output | Oracle cases | Faithful max error | Fused max error | Fused min cosine |
| --- | --- | ---: | ---: | ---: |
| `opt_gdn_mega_step` gated output | Short layers 0, 10, 38, steps 1–8 | 1.197e-7 | 8.344e-8 | 1.000000000000 |
| `opt_gdn_mega_step` recurrent state | Same three independent sequences | 5.640e-8 | 5.103e-8 | 1.000000000000 |
| `opt_moe_router_q8` routing weights | Short layers 0, 3, 21, 39, steps 1–8 | 2.660e-7 | 2.660e-7 | 1.000000000000 |
| `opt_moe_router_q8` shared gate | Same 32 cases, dumped sigmoid | — | 0 | 1.000000000000 |
| `opt_moe_down_shared_fuse` FFN output | Same 32 cases, fed dumped GLUs, routing and shared gate | 0 | 3.308e-7 | 1.000000000000 |
| `opt_qsa_qkv_prep` rotated Q | Short layers 3, 19, 39, steps 1–8 | 0 | 1.175e-7 | 1.000000000000 |
| `opt_qsa_decode_attn_fwht_gate` gated output | Same 24 short cases, fed faithful Q and cache | 0 | 9.396e-4 | 0.999999559405 |
| `opt_qsa_decode_attn_fwht_gate` output projection | Needle layers 3 and 39, steps 1–4 | 0 | 7.707e-4 | 0.999999718265 |

- GDN carried live state and conv history from one step to the next, initialized once from step 1. At step 8, state error was `4.656e-8`, `5.103e-8`, and `3.920e-8` for layers 0, 10, and 38. The worst observed drift was `5.103e-8` over all 24 outputs. The determinism runs restored the same pre-step state and ring before each dispatch.
- MoE ordered top-8 IDs matched the dump in all 32 cases. The router’s Q8_1 payload matched faithful quantization byte for byte. Its scratch ticket returned to zero after each of 32 stress submits. Every dispatch in the 2,048-dispatch test produced the expected IDs for alternating oracle inputs.
- The QSA prep K/V cache snapshots matched byte for byte at every short step, including the rows outside the write. The needle gives post-sigmoid gate values. I reconstructed the input gate for the fused shader and used the captured sigmoid directly on the faithful path. Faithful sparse CM1 reproduced the raw attention and projected outputs byte for byte.
- Sparse gated output differed from CM1 by up to `6.058e-4` with cosine at least `0.999999828807`. In two 2,048-cell dense cases made from the needle cache, it differed from faithful dense CM1 by up to `9.769e-4` with cosine at least `0.999999540462`. Against the independent f64 path, the fused outputs were within `3.705e-7` sparse and `8.462e-7` dense. The CM1 differences track its half-precision rounding.
- Every fused output checked for repeatability was bitwise identical on 20/20 replays. The oracle fixtures use the first decode step for each sampled layer, plus both dense and sparse needle selections. Validation passed.

[Oracle and ISA log](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/opt_verify.log) · [Oracle test code](C:/Users/exor/.t3/projects/qwen-rdna3-exp/engine/crates/qx-model/tests/opt/oracle.rs)

## Measured timing

The final validation-off run uses the same Phase 2 layer chains, four GDN layers (2, 4, 5, 8), four QSA layers (3, 7, 11, 15), separately initialized residuals, real GGUF weights, one submit per replay, at least 200 ms GPU warm-up, four discarded replays and 64 recorded replays per variant. Variants alternate order. Per-node mode uses `ALL_COMMANDS` timestamps in the fork order. Endpoints mode retains the same barriers and marks the layer boundaries. The short QSA selector machinery remains in both variants. The scalar kernel loops over the live causal cells where the faithful CM1 consumes the dense mask over 256 reserved cells.

Layer groups are the median over repeats of the mean of the four sampled layers. The token projection is the median of each repeat’s `30 × GDN + 10 × QSA + PLE + head`. It includes about 5–6 µs for argmax, which the archived 6.473 ms Phase 2 figure excludes. The projected 5.48–5.52 ms is above the 5.0 ms Phase 3 gate.

| Replay | GDN µs/layer | QSA µs/layer | Projected ms/token |
| --- | ---: | ---: | ---: |
| Faithful per-node | 125.90 | 211.76 | 6.49 |
| All five per-node | 108.19 | 163.17 | 5.48 |
| Faithful endpoints | 125.81 | 207.08 | 6.44 |
| All five endpoints | 109.75 | 162.32 | 5.52 |
| Fusions with CM1 retained, endpoints | 109.96 | 182.19 | 5.72 |

| Replayed layer | Faithful node µs | Fused node µs | Faithful endpoints µs | Fused endpoints µs |
| --- | ---: | ---: | ---: | ---: |
| GDN 2 | 132.64 | 112.04 | 131.90 | 112.70 |
| GDN 4 | 125.66 | 108.50 | 126.08 | 110.20 |
| GDN 5 | 119.78 | 103.66 | 120.18 | 106.10 |
| GDN 8 | 124.06 | 108.36 | 124.24 | 109.90 |
| QSA 3 | 213.22 | 165.20 | 209.40 | 165.82 |
| QSA 7 | 218.66 | 168.40 | 215.04 | 166.66 |
| QSA 11 | 213.86 | 163.00 | 206.28 | 162.24 |
| QSA 15 | 200.78 | 156.70 | 198.48 | 154.56 |


The earlier validation-off run projected 6.46 → 5.50 ms at endpoints. The final paired median benefit is 0.93 ms/token for the 40 decode layers, with a 0.90–0.96 ms interquartile range. The matched estimates use eight sampled layers and leave full-model residency and end-to-end logits, PPL and greedy parity open.

| Kernel | Median paired endpoint saving per layer | Saving per token | Verdict |
| --- | ---: | ---: | --- |
| `opt_gdn_mega_step` | 8.25 µs warm, 8.54 µs swept | 0.248–0.256 ms over 30 | **Keep.** The state-cycle gain survives the sweep. |
| `opt_moe_router_q8` | 0.05 µs weighted, IQR −0.73 to +1.04 µs | 0.002 ms over 40, within noise | **Keep with fused down.** Standalone speedup is unresolved. |
| `opt_moe_down_shared_fuse` | 7.79 µs weighted, incremental after enabling the router | 0.311 ms over 40 | **Keep.** |
| `opt_qsa_qkv_prep` | 16.12 µs | 0.161 ms over 10 | **Keep.** Cache writes matched at the tested positions. |
| `opt_qsa_decode_attn_fwht_gate` | 20.95 µs short alone, 20.05 µs on top of the other fusions | 0.200–0.209 ms over 10 | **Keep for measured short decode. Drop from the long-context path.** |

Each row uses a full-layer endpoint A/B with a single fusion toggled. The down ablation enables the router in both arms because the fused down reads its shared-gate scalar. The savings have different comparison arms. The all-five replay measures the combined effect directly.

The per-node stage totals explain the direction. GDN went 18.06 → 6.56 µs. QKV prep went 20.68 → 3.48 µs. Short attention plus its gate/FWHT went 26.60 → 4.72 µs. Routed and shared down plus mix went about 17.4–17.9 → 9.4–9.7 µs. The router alone took about 0.8–1.0 µs more in the node intervals and also consumed the separate Q8_1 dispatch and produced the shared-gate scalar. The layer endpoint ablation includes that quantization saving and finds the standalone replacement effectively flat.

Each GDN layer has its own 2 MiB state per implementation. The sweep control streams 96 MiB of inputs plus 48 MiB of output before each measured GDN layer and puts the timestamp after the sweep. Full-layer endpoints went 136.39 → 128.22 µs in this control. The sweep also evicts weights, and an exact cache miss rate was outside this test. The original 3.84 µs single-state figure is below the 5.19 µs needed to stream 4 MiB at the measured 808 GB/s, while the matched 6.56 µs stage is above that bound.

[Timing raw log, final run](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/opt_timing.log:43409) · [Validated timing replay](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/opt_timing.validation.log) · [Phase 2 reference](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/phase2_timing.md)

## 128K implications

| Attention plus gate/FWHT at the needle’s 2,051 sparse slots | Faithful CM1 µs/layer | Scalar fused µs/layer |
| --- | ---: | ---: |
| Per-node `ALL_COMMANDS` | 27.51 | 140.39 |
| Endpoints only | 27.05 | 142.45 |

The sparse stage replays four cache instances in a single submit, using two real layers and two decode steps per layer. It is a 53K, device-local working-set measurement. The cell-list width carries to 128K, so the scalar kernel still serializes about 512 cells per wave across just 16 workgroups. CM1 can split the cell list across more workgroups and reuse K/V across grouped heads. Substituting the scalar path would cost **about 1.15 ms/token** across ten QSA layers at the measured sparse working set. Retaining CM1 gives the **5.72 ms/token short-replay starting point** for the long-context configuration. A 128K total also needs the larger indexer and top-k, actual cache placement and full-model working set. Those costs were outside this replay. The 2,048-cell dense test establishes accuracy at that length. It supplies no measured crossover cutoff. [Sparse samples](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/opt_timing.log:87451)

## Fixes and reproducibility

- QKV prep checks both words of the i64 row ID and skips invalid K/V writes while producing Q. Regressions cover an ID equal to capacity and an ID whose high word previously aliased a valid low word.
- Scalar attention rejects sparse cell IDs outside cache capacity, including negative sentinels. Regression cases replace sentinel entries with an out-of-range positive ID and require bitwise-identical output.
- Fused MoE down checks IDs against `n_experts`. The test requires the same result for a positive out-of-range ID and a skipped slot.
- Offline gfx1100 RGA on the shipped, float-controls-patched SPIR-V found zero spills and 0 B scratch in its compiled variants. It reported Wave64 for the MoE down binary, whose runtime test pins Wave32, so the offline occupancy number does not describe that live pipeline.

`cargo xtask test-gpu --test opt_gpu` passed 8/8 with validation. `cargo xtask test-gpu --test layer_timing_gpu opt_matched` passed 2/2 with zero validation errors, followed by two validation-off timing runs. `cargo xtask check` passed. Only selected tensors were uploaded. The shader changes and tests are in the working tree. [Workspace check](C:/Users/exor/.t3/projects/qwen-rdna3-exp/bench_results/engine/opt_check.log)

