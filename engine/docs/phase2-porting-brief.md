# Phase 2 GPU half: shared brief for the kernel-porting workstreams

Repo root: `C:\Users\exor\.t3\projects\qwen-rdna3-exp` (Windows 11, Git Bash). Run `source scripts/env.sh` first, and run cargo from `engine/`.

Read before starting:
- `engine/AGENTS.md`, especially the **numerics rules**.
- `engine/PLAN.md`: §4 Phase 2 and §5.
- `engine/docs/qwen4exp-graph.md`.
- The oracle tests for your area in `engine/crates/qx-oracle/tests/*_vs_dump.rs`. They tell you which kernel path and rounding the fork uses for each op.

## Goal

Port the **llama.cpp fork's own Vulkan kernels** (`llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/*.comp` on branch `rdna3-qwen4-opt`) into the engine.

Use the **exact defines, specialization constants, workgroup and subgroup sizes the fork selects on RDNA 3 for this model's shapes**. Read the pipeline creation and selection logic in `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` to find them. Do not guess them.

The aim is a faithful port: the same kernel on the same inputs should give the same bits as llama.cpp. Optimisation comes later.

## Files you own (do not edit anything else)

| What | Where |
|---|---|
| Shaders | `engine/crates/qx-kernels/shaders/<ws>/`. Copy the fork's shaders here **verbatim**, plus every `#include`d `.glsl` they need (copies are fine; quoted includes resolve relative to the including file). Start each file with `// Ported verbatim from llama.cpp (MIT) rdna3-qwen4-opt: ggml/src/ggml-vulkan/vulkan-shaders/<file>`. |
| Kernel manifest | `engine/crates/qx-kernels/manifests/<ws>.toml`. Use the `[[kernel]] name/src/defines` format of `kernels.toml`. Prefix every kernel name with `<ws>_`. |
| Typed GPU ops | `engine/crates/qx-model/src/ops/<ws>.rs` (already a stub, registered in `ops/mod.rs`). |
| Tests | `engine/crates/qx-model/tests/<ws>_*.rs` |

Do **not** edit `qx-vk`, `qx-spirv`, `qx-kernels/build.rs`, `qx-ref`, `qx-oracle`, any `Cargo.toml` except `qx-model`'s (and only via `cargo add -p qx-model`), or other workstreams' files.

If you need a runtime feature `qx-vk` lacks, ask the orchestrator through a question. Examples: specialization of more than 32-bit values, a descriptor type other than storage/uniform buffer, indirect dispatch.

## Runtime you have

- **`qx_vk`:**
  - `Gpu::new(GpuOptions::default())`
  - `Buffer::new(&gpu, size, MemoryKind::{Device, DeviceMapped, HostUpload, HostReadback})`
  - `Buffer::from_slice`, `buffer.slice(offset, size) -> BufRef`
  - `gpu.upload_at` and `gpu.download`
  - `Kernel::new(&gpu, &qx_kernels::<name>::META, &KernelOptions { spec: vec![(id, SpecValue::U32(..))], subgroup_size: Some(32|64), full_subgroups })`
  - `gpu.run(|r| { r.dispatch / dispatch_ranges(&kernel, &[BufRef], &push, [x, y, z])?; r.barrier(); r.timestamp("label")?; Ok(()) }) -> RunReport { span_ns(a, b) }`
  - Push structs, spec ids and binding ids are generated in `qx_kernels::<name>::{Push, spec, binding}`. Never hand-write them.
- **`qx_model::weights::GpuTensor::upload(&mut gpu, &mapped_model, "blk.N.x.weight")`** gives `.all()` and `.matrix(expert)`.
- **Oracle dumps** (CPU readable): `bench_results/engine/oracle/short` (52 tokens; steps: 0 = n=32 prefill, 1–8 = n=1, 9 = n=4, 10 = n=8). They now carry `src` links (`FORMAT.md`, "Optional fields") that tie every node to its inputs.
- **The fork's production per-op GPU timings** at n=1 decode: `bench_results/engine/baseline_tg_vkperf.log`. Parse with `python scripts/parse_vk_perf.py <log> 60`. Divide totals by 65 (the run covers 65 graphs, ~1 token each) or use the per-call averages.

## GPU rules

- Run GPU work **only** through `cargo xtask test-gpu <filter>`. It enables Vulkan validation, queues on the engine GPU lock (other agents are testing too), and refuses while `llama-*` runs.
- **Never** run any `llama-*` binary or load the whole model; upload individual layer tensors only. **Never kill any process.**
- Use your own cargo target dir to avoid build-lock contention: `export CARGO_TARGET_DIR=$PWD/target/ws-<ws>` (from `engine/`).

## Per-op requirements

1. **Wrapper.** A typed Rust wrapper in `ops/<ws>.rs` that creates the pipeline(s) with the fork's spec constants and subgroup size, and validates shapes. It takes `BufRef`s and dims.
2. **`qx-ref` GPU test.** Random inputs, seconds, no model. Compare against `qx_ref` within the numerics model (bit-exact where the math is exact).
3. **Oracle GPU test.** Upload the real layer weights and feed the **dumped inputs** (via `src` links).
   - The unfused oracle kernels should reproduce the dumped outputs **bit-exactly**, unless a kernel has scheduling-dependent reduction order (atomics); document any such kernel with measured numbers.
   - The oracle was produced **unfused** (one node per dispatch), so port both:
     - the unfused kernels, to prove bit-exactness;
     - the fork's **fused production kernels** listed for your workstream, checked against the unfused result or `qx_ref`.
4. **Timing.** Median GPU µs over ≥ 50 warm runs (timestamps) per production kernel at n = 1 on real weights, next to the fork's perf-log average for the same op and shape. **Phase 2 gate: within ±5 %.**
5. **RGA.** Run `python scripts/rga_analyze.py <SPV_PATH> --spec ...` with the real spec constants. Report VGPRs, spills and LDS, and confirm 0 spills, matching the fork's shader.

## Done criteria

- `cargo xtask check` is green.
- `cargo xtask test-gpu <ws>` passes with validation on and 0 validation errors.
- Final report table: op | variant | oracle result (bit-exact or max normalised error) | `qx-ref` error | our µs vs fork µs | VGPR/spills.
- Also report deviations, open problems, and anything the orchestrator must do.
- Do not commit.
