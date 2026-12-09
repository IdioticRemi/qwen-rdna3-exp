# Oracle dump format `qx-oracle-v1`

The llama.cpp fork's `llama-dump-tensors` writes these dumps. `qx-oracle` reads them. One dump is
one **case**: a fixed schedule of forward passes over a fixed token sequence.

The dump is a directory, normally `bench_results/engine/oracle/<case>/` (gitignored), with two files:

```
manifest.json
tensors.bin
```

## `tensors.bin`

- Concatenated raw tensor payloads.
- Every payload starts at a 64-byte-aligned offset. Zero padding goes between payloads.
- Payloads are **contiguous**, in ggml order (`ne[0]` fastest), with no view strides. Non-contiguous source tensors are gathered into contiguous order.
- Element bytes are native little-endian, in the tensor's ggml type, with no conversion. Quantized types (for example KV cache writes in `q8_0`) are stored as raw ggml blocks.

## `manifest.json`

```jsonc
{
  "format": "qx-oracle-v1",
  "case": "short",                      // case name (directory name)
  "created_utc": "2026-12-09T21:00:00Z",
  "llama_commit": "abc1234",            // `git rev-parse --short HEAD` of llama.cpp/, "+dirty" suffix if dirty
  "model": "C:/.../Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
  "args": ["-m", "...", "-ctk", "q8_0", "..."],   // full argv after the program name
  "n_ctx": 4096,
  "kv_type": { "k": "q8_0", "v": "q8_0" },
  "tokens": [151644, 872, 198],         // the full token sequence the schedule consumes
  "steps": [
    {
      "step": 0,
      "kind": "prefill",               // "prefill" | "decode" (n_tokens == 1) | "batch" (n_tokens > 1 after prefill)
      "pos0": 0,                       // position of the first token in this step
      "n_tokens": 32,
      "token_range": [0, 32],          // half-open slice of `tokens` fed in this step
      "argmax": [1234],                // argmax of the logits of the last token (all tokens if outputs > 1)
      "n_outputs": 1                   // rows of logits produced
    }
  ],
  "tensors": [
    {
      "step": 0,                       // which step produced it
      "seq": 0,                        // evaluation order within the step (0, 1, 2, ...)
      "name": "attn_norm-0",           // ggml tensor name (may repeat; (step, seq) is unique)
      "op": "RMS_NORM",                // ggml_op_desc
      "type": "f32",                   // ggml_type_name
      "ne": [2048, 32, 1, 1],          // ggml ne[0..4]
      "offset": 0,                     // byte offset in tensors.bin (64-byte aligned)
      "nbytes": 262144,                // payload bytes (contiguous)
      "fnv1a64": "cbf29ce484222325"    // 16 lowercase hex digits, FNV-1a 64 over the payload bytes
    }
  ]
}
```

## Optional fields

- `src` is an array of source descriptors in ggml source-slot order, omitting null slots. A tensor with no sources has an empty array.
- `view_src` holds a descriptor for the backing tensor when ggml sets `view_src`. A view may also list the same tensor in `src`.
- Each descriptor contains `name`, `op` (`ggml_op_desc`), `ne` (four ggml dimensions), and `dumped`. The latter is `[step, seq]` for the latest earlier dump of that exact tensor object in the current graph evaluation, or `null` when no such record exists. Views have their own identities. Common reasons for `null` include weights, graph inputs, scheduler copies, and nodes omitted by a filter.
- Both fields are additive. Older `qx-oracle-v1` manifests may omit them.
- Reader: `TensorEntry::{src, view_src}` (`SrcRef`); `Dump::{entry, resolve, srcs}` follow `dumped` links. `Dump::open` rejects links that point at a missing, later, or name/`ne`-mismatched entry.

## Rules

- **Logits.** The model output tensor (`result_output`) is always dumped for every step, even when a name filter is active.
- **Reproducibility.** Two runs of the same case with the same build must produce identical `fnv1a64` for every tensor, except unordered ops (below), which must hold identical per-row sets. That is the Phase 1 gate. Fields that may differ between runs: `created_utc`, `args` paths.
- **Unordered ops.** `TOP_K` outputs are sets: the Vulkan radix shader assigns output slots with `atomicAdd`, so the element order inside a row varies between runs. Their consumers (for example `TOP_K_CELLS`) canonicalise the order and are bit-reproducible. `qx-oracle` compares `TOP_K` payloads as sorted rows (`is_unordered_op`).
- **Multiple graph evaluations per step.** A step with more tokens than `n_ubatch` evaluates the graph several times. Each evaluation emits its own `result_output`, possibly with 0 rows. The rows summed over a step equal `n_outputs`.
- **Teacher forcing.** No sampling. Every step feeds the next slice of `tokens`; `argmax` is recorded only for inspection.
- **Reference semantics.** Observing every node splits the scheduler graph at each node, so backend kernel fusions do **not** apply. The dump therefore reflects the unfused graph semantics, which is exactly what the engine must reproduce within the tolerances in `PLAN.md` §5.
