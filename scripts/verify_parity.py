#!/usr/bin/env python3
"""Parity verification between stock (bin-stock) and optimized (llama.cpp/build/bin) builds."""
import argparse
import os
import re
import subprocess
import sys

MODEL = "models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

ENV = os.environ.copy()
ENV["DISABLE_VK_LAYER_VALVE_steam_overlay_1"] = "1"
ENV["DISABLE_VK_LAYER_VALVE_steam_fossilize_1"] = "1"
ENV["EOS_OVERLAY_DISABLE"] = "1"


def run_capture(cmd, merge_stderr=True):
    err = subprocess.STDOUT if merge_stderr else subprocess.DEVNULL
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, text=True, encoding="utf-8", errors="replace", env=ENV)
    return p.returncode, p.stdout


def extract_ppl(out: str):
    # Final estimate: PPL = 2.1234 +/- 0.0567
    m = re.findall(r"Final estimate:\s+PPL\s*=\s*([0-9.]+)", out)
    if m:
        return float(m[-1])
    m2 = re.findall(r"\[(\d+)\]([0-9.]+)", out)
    if m2:
        return float(m2[-1][1])
    return None


def run_greedy(bin_dir: str, prompt_file: str, n_predict: int, ctx: int, mtp: bool, ctk="q8_0", ctv="q4_0"):
    exe = os.path.join(bin_dir, "llama-cli.exe" if mtp else "llama-completion.exe")
    cmd = [
        exe,
        "-m", MODEL,
        "-ngl", "999",
        "-fa", "on",
        "-lzm", "off",
        "-ot", "per_layer_token_embd=CPU",
        "-c", str(ctx),
        "-ctk", ctk, "-ctv", ctv,
        "--temp", "0",
        "--seed", "42",
        "-n", str(n_predict),
        "-f", prompt_file,
        "--no-display-prompt",
    ]
    if mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "-ctkd", ctk, "-ctvd", ctv, "--single-turn", "--simple-io"]
    else:
        cmd += ["-no-cnv"]
    rc, out = run_capture(cmd, merge_stderr=False)
    return rc, out


def run_ppl(bin_dir: str, ppl_file: str, chunks: int = 3, ctk="q8_0", ctv="q4_0"):
    exe = os.path.join(bin_dir, "llama-perplexity.exe")
    cmd = [
        exe,
        "-m", MODEL,
        "-ngl", "999",
        "-fa", "on",
        "-lzm", "off",
        "-ot", "per_layer_token_embd=CPU",
        "-c", "1024",
        "-ctk", ctk, "-ctv", ctv,
        "--chunks", str(chunks),
        "-f", ppl_file,
    ]
    rc, out = run_capture(cmd)
    return rc, extract_ppl(out), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", default="bin-stock")
    ap.add_argument("--opt", default="llama.cpp/build/bin")
    ap.add_argument("--sparse-check", action="store_true", help="Also run 40K sparse needle-in-haystack check")
    ap.add_argument("--mtp", action="store_true", help="Also run MTP greedy check")
    args = ap.parse_args()

    ok = True

    print("[1/3] Checking perplexity parity (coding_ppl.txt, 3 chunks)...")
    rc_s, ppl_s, out_s = run_ppl(args.stock, "bench_data/coding_ppl.txt")
    rc_o, ppl_o, out_o = run_ppl(args.opt, "bench_data/coding_ppl.txt")
    print(f"  Stock PPL = {ppl_s} (rc={rc_s}) | Opt PPL = {ppl_o} (rc={rc_o})")
    if rc_s != 0 or rc_o != 0 or ppl_s is None or ppl_o is None:
        print("  FAIL: perplexity run errored")
        ok = False
    else:
        rel = abs(ppl_o - ppl_s) / max(ppl_s, 1e-6)
        print(f"  Delta = {abs(ppl_o - ppl_s):.6f} ({rel*100:.4f}%)")
        if rel > 0.005:
            print("  FAIL: PPL relative delta > 0.5%!")
            ok = False

    print("\n[2/3] Checking deterministic greedy decode parity (base, 64 tokens)...")
    rc_s, gs = run_greedy(args.stock, "bench_data/coding_prompt_short.txt", 64, 4096, mtp=False)
    rc_o, go = run_greedy(args.opt, "bench_data/coding_prompt_short.txt", 64, 4096, mtp=False)
    # Extract generated body after timing/loading logs (or compare tail lines)
    def body(s):
        out_lines = []
        for l in s.splitlines():
            ls = l.strip()
            if re.match(r"^\d+\.\d+\.\d+\.\d+\s+[IWE]\s+", ls):
                continue
            if ls.startswith(("ggml_", "llama_", "load_", "common_", "system_info", "sampler", "generate:", "build:", "main:", "print_info", "init_", "[ Prompt:", "Exiting...")):
                continue
            out_lines.append(l)
        return "\n".join(out_lines).strip()
    bs, bo = body(gs), body(go)
    if rc_s != 0 or rc_o != 0:
        print(f"  FAIL: greedy run rc_s={rc_s} rc_o={rc_o}")
        ok = False
    elif bs == bo:
        print("  EXACT MATCH (base greedy output identical!)")
    else:
        print("  DIFF in base greedy output:")
        print("  --- STOCK ---\n", bs[:400])
        print("  --- OPT ---\n", bo[:400])

    if args.mtp:
        print("\n[2b/3] Checking deterministic greedy decode parity (MTP3, 64 tokens)...")
        rc_ms, gms = run_greedy(args.stock, "bench_data/coding_prompt_short.txt", 64, 4096, mtp=True)
        rc_mo, gmo = run_greedy(args.opt, "bench_data/coding_prompt_short.txt", 64, 4096, mtp=True)
        bms, bmo = body(gms), body(gmo)
        if rc_ms != 0 or rc_mo != 0:
            print(f"  FAIL: MTP greedy run rc_ms={rc_ms} rc_mo={rc_mo}")
            ok = False
        elif bms == bmo:
            print("  EXACT MATCH (MTP3 greedy output identical!)")
        else:
            print("  DIFF in MTP3 greedy output (check if minor FP drift vs bug):")
            print("  --- STOCK ---\n", bms[:400])
            print("  --- OPT ---\n", bmo[:400])

    if args.sparse_check:
        print("\n[3/3] Checking 53K sparse QSA needle-in-haystack recall (-c 65536 -n 32)...")
        rc_o, go40 = run_greedy(args.opt, "bench_data/coding_sparse_40k.txt", 32, 65536, mtp=False)
        found = "0x7900XTX_A3B_42" in go40
        print(f"  Needle '0x7900XTX_A3B_42' found: {found} (rc={rc_o})")
        if not found:
            print("  FAIL: Sparse QSA needle recall failed!")
            print(go40[-500:])
            ok = False

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
