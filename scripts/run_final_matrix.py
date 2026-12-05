#!/usr/bin/env python3
"""Run final head-to-head Stock vs Optimized benchmark & parity matrix on RX 7900 XTX."""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
STOCK_BIN = os.path.join(ROOT, "bin-stock")
OPT_BIN = os.path.join(ROOT, "llama.cpp/build/bin")
VRAM_BENCH = os.path.join(ROOT, "scripts/vram_bench.py")

ENV = os.environ.copy()
ENV["DISABLE_VK_LAYER_VALVE_steam_overlay_1"] = "1"
ENV["DISABLE_VK_LAYER_VALVE_steam_fossilize_1"] = "1"
ENV["EOS_OVERLAY_DISABLE"] = "1"
ENV["PYTHONIOENCODING"] = "utf-8"


def run_vram_bench(cmd, json_out):
    full = [sys.executable, VRAM_BENCH, "--json-out", json_out, "--"] + cmd
    p = subprocess.run(full, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=ENV)
    data = json.load(open(json_out, encoding="utf-8")) if os.path.exists(json_out) else {"summary": {}, "output": p.stdout}
    return p.returncode, data["summary"], data["output"]


def parse_llama_bench(out):
    res = {}
    for line in out.splitlines():
        if not line.startswith("|") or "t/s" in line or "---" in line:
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) >= 2:
            test = cols[-2]
            val = cols[-1].split("±")[0].split("+/-")[0].strip()
            try:
                res[test] = float(val)
            except ValueError:
                pass
    return res


def parse_cli_perf(out):
    # [ Prompt: 478.5 t/s | Generation: 129.1 t/s ]
    m = re.findall(r"\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]", out)
    if m:
        return {"prompt_tps": float(m[-1][0]), "gen_tps": float(m[-1][1])}
    return {}


def strip_cli_body(out):
    # Extract generated text between banner and [ Prompt: ... ]
    lines = out.splitlines()
    start = 0
    for i, l in enumerate(lines):
        if l.strip().startswith("modalities") or l.strip().startswith("available commands") or l.strip().startswith("ftype"):
            start = i + 1
    end = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        if "[ Prompt:" in lines[i]:
            end = i
            break
    body = []
    for l in lines[start:end]:
        ls = l.strip()
        if ls.startswith(("build", "model", "modalities", "ftype", "available commands", "/exit", "/regen", "/clear", "/read", ">", "Loading model")):
            continue
        body.append(l)
    return "\n".join(body).strip()


def main():
    os.makedirs(os.path.join(ROOT, "bench_results/final"), exist_ok=True)
    results = {"bench": {}, "cli": {}, "parity": {}, "server_vram_200k_mtp2": {}}

    # 1. llama-bench across 0K, 128K, 200K (Stock vs Opt)
    depths = [
        ("0k", 0, 128, 3),
        ("128k", 131072, 64, 1),
        ("200k", 204800, 64, 1),
    ]
    for label, depth, n_gen, reps in depths:
        results["bench"][label] = {}
        for tag, bdir in [("stock", STOCK_BIN), ("opt", OPT_BIN)]:
            print(f"\n>>> llama-bench {label} [{tag}] (d={depth}, p=512, n={n_gen}, r={reps})...", flush=True)
            cmd = [
                os.path.join(bdir, "llama-bench.exe"),
                "-m", MODEL,
                "-ngl", "999", "-fa", "1", "-lzm", "off",
                "-ot", "per_layer_token_embd=CPU",
                "-ctk", "q8_0", "-ctv", "q4_0", "-ub", "512",
                "-p", "512", "-n", str(n_gen), "-r", str(reps),
            ]
            if depth > 0:
                cmd += ["-d", str(depth)]
            jout = os.path.join(ROOT, f"bench_results/final/bench_{label}_{tag}.json")
            rc, summ, out = run_vram_bench(cmd, jout)
            parsed = parse_llama_bench(out)
            pp = next((v for k, v in parsed.items() if "pp512" in k), None)
            tg = next((v for k, v in parsed.items() if f"tg{n_gen}" in k), None)
            results["bench"][label][tag] = {
                "rc": rc, "pp512": pp, "tg": tg, "raw": parsed, "vram": summ
            }
            print(f"    [{tag}] pp512={pp} tok/s | tg{n_gen}={tg} tok/s | ded={summ.get('proc_ded_peak_mib')} MiB | shr={summ.get('proc_shr_peak_mib')} MiB", flush=True)

    # 2. llama-cli 0K Base / MTP2 / MTP3 (Stock vs Opt + exact text parity)
    for mode, extra in [
        ("base", []),
        ("mtp2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "-ctkd", "q8_0", "-ctvd", "q4_0"]),
        ("mtp3", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "-ctkd", "q8_0", "-ctvd", "q4_0"]),
    ]:
        results["cli"][mode] = {}
        bodies = {}
        for tag, bdir in [("stock", STOCK_BIN), ("opt", OPT_BIN)]:
            print(f"\n>>> llama-cli 0K {mode} [{tag}] (256 tok)...", flush=True)
            cmd = [
                os.path.join(bdir, "llama-cli.exe"),
                "-m", MODEL, "-ngl", "999", "-fa", "on", "-lzm", "off",
                "-ot", "per_layer_token_embd=CPU", "-c", "4096",
                "-ctk", "q8_0", "-ctv", "q4_0",
                "--temp", "0", "--seed", "42", "-n", "256",
                "-f", os.path.join(ROOT, "bench_data/coding_prompt_short.txt"),
                "--single-turn", "--simple-io", "--no-display-prompt",
            ] + extra
            jout = os.path.join(ROOT, f"bench_results/final/cli_0k_{mode}_{tag}.json")
            rc, summ, out = run_vram_bench(cmd, jout)
            perf = parse_cli_perf(out)
            bodies[tag] = strip_cli_body(out)
            results["cli"][mode][tag] = {"rc": rc, **perf, "vram": summ}
            print(f"    [{tag}] prompt={perf.get('prompt_tps')} t/s | gen={perf.get('gen_tps')} t/s | ded={summ.get('proc_ded_peak_mib')} MiB", flush=True)
        exact = (bodies["stock"] == bodies["opt"] and len(bodies["opt"]) > 100)
        results["parity"][f"cli_0k_{mode}_exact"] = exact
        print(f"    PARITY {mode}: byte-identical={exact} (len={len(bodies['opt'])})", flush=True)

    # 3. 53K Real-Code Context Base & MTP2 (Stock vs Opt + needle check)
    for mode, extra in [
        ("53k_base", []),
        ("53k_mtp2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "-ctkd", "q8_0", "-ctvd", "q4_0"]),
    ]:
        results["cli"][mode] = {}
        for tag, bdir in [("stock", STOCK_BIN), ("opt", OPT_BIN)]:
            print(f"\n>>> llama-cli {mode} [{tag}] (53K prompt, 64 tok)...", flush=True)
            cmd = [
                os.path.join(bdir, "llama-cli.exe"),
                "-m", MODEL, "-ngl", "999", "-fa", "on", "-lzm", "off",
                "-ot", "per_layer_token_embd=CPU", "-c", "65536",
                "-ctk", "q8_0", "-ctv", "q4_0", "-ub", "512",
                "--temp", "0", "--seed", "42", "-n", "64",
                "-f", os.path.join(ROOT, "bench_data/coding_sparse_40k.txt"),
                "--single-turn", "--simple-io", "--no-display-prompt",
            ] + extra
            jout = os.path.join(ROOT, f"bench_results/final/cli_{mode}_{tag}.json")
            rc, summ, out = run_vram_bench(cmd, jout)
            perf = parse_cli_perf(out)
            needle = "0x7900XTX_A3B_42" in out
            results["cli"][mode][tag] = {"rc": rc, **perf, "needle": needle, "vram": summ}
            print(f"    [{tag}] prompt={perf.get('prompt_tps')} t/s | gen={perf.get('gen_tps')} t/s | needle={needle} | ded={summ.get('proc_ded_peak_mib')} MiB", flush=True)

    # 4. 200K + MTP2 VRAM Fit Check (Opt) — confirms server config fits cleanly inside VRAM!
    print("\n>>> 200K (-c 204800) + MTP2 VRAM & Decode Check [opt]...", flush=True)
    cmd = [
        os.path.join(OPT_BIN, "llama-cli.exe"),
        "-m", MODEL, "-ngl", "999", "-fa", "on", "-lzm", "off",
        "-ot", "per_layer_token_embd=CPU", "-c", "204800",
        "-ctk", "q8_0", "-ctv", "q4_0", "-ctkd", "q8_0", "-ctvd", "q4_0", "-ub", "512",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
        "--temp", "0", "--seed", "42", "-n", "128",
        "-f", os.path.join(ROOT, "bench_data/coding_prompt_short.txt"),
        "--single-turn", "--simple-io", "--no-display-prompt",
    ]
    jout = os.path.join(ROOT, "bench_results/final/cli_200k_ctx_mtp2_opt.json")
    rc, summ, out = run_vram_bench(cmd, jout)
    perf = parse_cli_perf(out)
    results["server_vram_200k_mtp2"] = {"rc": rc, **perf, "vram": summ}
    print(f"    [200K+MTP2] gen={perf.get('gen_tps')} t/s | ded={summ.get('proc_ded_peak_mib')} MiB | shr={summ.get('proc_shr_peak_mib')} MiB | adap_ded={summ.get('adap_ded_peak_mib')} MiB", flush=True)

    # 5. Perplexity Parity (Stock vs Opt)
    print("\n>>> Perplexity parity (coding_ppl.txt, 3 chunks)...", flush=True)
    for tag, bdir in [("stock", STOCK_BIN), ("opt", OPT_BIN)]:
        cmd = [
            os.path.join(bdir, "llama-perplexity.exe"),
            "-m", MODEL, "-ngl", "999", "-fa", "on", "-lzm", "off",
            "-ot", "per_layer_token_embd=CPU", "-c", "1024",
            "-ctk", "q8_0", "-ctv", "q4_0", "--chunks", "3",
            "-f", os.path.join(ROOT, "bench_data/coding_ppl.txt"),
        ]
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=ENV)
        m = re.findall(r"Final estimate:\s+PPL\s*=\s*([0-9.]+)", p.stdout)
        results["parity"][f"ppl_{tag}"] = float(m[-1]) if m else None
    print(f"    PPL stock={results['parity'].get('ppl_stock')} vs opt={results['parity'].get('ppl_opt')}", flush=True)

    out_path = os.path.join(ROOT, "bench_results/final_matrix.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL DONE -> {out_path}")


if __name__ == "__main__":
    main()
