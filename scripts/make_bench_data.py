#!/usr/bin/env python3
"""Create deterministic local coding prompts and perplexity corpus."""
import os

os.makedirs("bench_data", exist_ok=True)

# 1. Short deterministic coding prompt for parity & 0K MTP benchmarks
short_prompt = """You are an expert C++20 and Vulkan GPU systems engineer.
Write a concise, lock-free ring buffer in C++20 suitable for passing GPU command submission records from a producer thread to a Vulkan queue worker thread. Include memory ordering annotations (acquire/release) and explain why each ordering is sufficient without seq_cst.

```cpp
"""
with open("bench_data/coding_prompt_short.txt", "w", encoding="utf-8") as f:
    f.write(short_prompt)

# 2. Perplexity corpus (~10 KB of real C++ source from llama.cpp/src/models/qwen4exp.cpp)
with open("llama.cpp/src/models/qwen4exp.cpp", "r", encoding="utf-8") as f:
    src = f.read()
# Take first ~8500 chars (~2200 tokens) for fast, deterministic perplexity checks
with open("bench_data/coding_ppl.txt", "w", encoding="utf-8") as f:
    f.write(src[:8500])

# 3. Medium-long context coding prompt (~40K tokens ~ 160 KB) with embedded needle to verify sparse QSA parity
# Gather real source files from llama.cpp/src/models/
sources = []
for fn in sorted(os.listdir("llama.cpp/src/models")):
    if fn.endswith(".cpp"):
        p = os.path.join("llama.cpp/src/models", fn)
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            sources.append(f"// ===== FILE: {fn} =====\n" + f.read() + "\n")
corpus = "\n".join(sources)

needle = "\n// CRITICAL_AGENTIC_CONFIG_TOKEN: RDNA3_GFX1100_WAVE32_MAGIC_KEY = 0x7900XTX_A3B_42\n"
# Build ~165KB (~40K tokens, well past the 32,816 sparse-attention threshold!)
haystack_40k = (
    "Below is a large codebase snapshot. Near the beginning there is a comment starting with CRITICAL_AGENTIC_CONFIG_TOKEN.\n"
    + corpus[:12000]
    + needle
    + corpus[12000:168000]
    + "\nQuestion: What is the exact value of RDNA3_GFX1100_WAVE32_MAGIC_KEY in the CRITICAL_AGENTIC_CONFIG_TOKEN comment above? Answer with only the exact hex token.\nAnswer: "
)
with open("bench_data/coding_sparse_40k.txt", "w", encoding="utf-8") as f:
    f.write(haystack_40k)

print("Generated bench_data files:")
for fn in sorted(os.listdir("bench_data")):
    sz = os.path.getsize(os.path.join("bench_data", fn))
    print(f"  bench_data/{fn}: {sz:,} bytes")
