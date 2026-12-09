#!/usr/bin/env bash
# Regenerate the qx-oracle reference dumps (full model on the GPU, one process at a time).
# Usage (repo root, Git Bash):  scripts/oracle_dumps.sh short|needle [out-suffix]
# Refuses to run while any llama-* process is alive (vram_bench.py also enforces this and honours
# the engine GPU lock). Never kills anything.
set -euo pipefail
cd "$(dirname "$0")/.."
case_name="${1:?usage: oracle_dumps.sh short|needle [suffix]}"
suffix="${2:-}"
root=bench_results/engine/oracle
mkdir -p "$root"
model=models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
ple=models/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file
model_args=(-m "$model" -ngl 999 -fit off --load-mode none -ot per_layer_token_embd=CPU --ple "$ple" -ctk q8_0 -ctv q8_0)

case "$case_name" in
  short)
    case_args=(--case short --tokens-from bench_data/coding_ppl.txt --max-tokens 64 --schedule p32,d8,b4,b8 -c 4096 -ub 512 -b 512)
    ;;
  needle)
    # Layers 0/3/39 essentials + everything needed to recompute QSA attention of layers 3 and 39
    # (post-RoPE Q, K/V, gate, cache views, selection, attention output).
    filter='^(indexer_.*-(3|39)|(linear_attn_out|beta_sigmoid|gate)-0|(attn_output|Qcur|Kcur|Vcur|kqv_out|gate_sigmoid)-(3|39)|ffn_moe_(topk|weights_norm)-(0|3|39)|cache_[kv]_l(3|39) \(view\)( \(permuted\))?)$'
    case_args=(--case needle --tokens-from bench_data/coding_sparse_40k.txt --schedule p53325,d4,b4 -c 65536 -ub 512 -b 2048 --filter "$filter")
    ;;
  *) echo "unknown case $case_name" >&2; exit 2 ;;
esac

out="$root/${case_name}${suffix}"
python scripts/vram_bench.py --json-out "$out.run.json" -- \
  llama.cpp/build/bin/llama-dump-tensors.exe "${model_args[@]}" "${case_args[@]}" --out "$out"
