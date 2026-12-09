#!/usr/bin/env bash
set -euo pipefail

harness_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$harness_dir/../../.." && pwd)
source "$repo_root/scripts/env.sh"

ggml_dir="$repo_root/llama.cpp/ggml"
ggml_base="$repo_root/llama.cpp/build/ggml/src/ggml-base.a"
if [[ ! -f "$ggml_base" ]]; then
    printf 'Missing the fork CPU archive: %s\n' "$ggml_base" >&2
    exit 1
fi

clang -std=c11 -O2 -Wall -Wextra -Werror -I "$ggml_dir/include" \
    "$harness_dir/main.c" "$ggml_base" -lc++ -lunwind -lomp \
    -o "$harness_dir/ggml-dequant-ref.exe"
printf 'Built %s\n' "$harness_dir/ggml-dequant-ref.exe"
