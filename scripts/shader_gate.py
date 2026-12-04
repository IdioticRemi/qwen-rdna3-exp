#!/usr/bin/env python3
"""Single-command AutoKernel/AKO-style Vulkan shader optimization gate for qwen-rdna3-exp.

Chains:
  1. Incremental rebuild of Vulkan shaders / llama.cpp binaries in --build-dir (NEVER touches bin-stock/)
  2. RGA gfx1100 ISA / VGPR / LDS / occupancy check on changed shader(s) via scripts/rga_analyze.py
  3. Correctness & parity check vs bin-stock/ via existing scripts/verify_parity.py
  4. Micro-benchmark (llama-bench JSON) + GGML_VK_PERF_LOGGER=1 parse via existing scripts/parse_vk_perf.py
  5. Appends a structured experiment record + KEEP/REVERT/INVESTIGATE recommendation to
     bench_results/shader_experiments.jsonl.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
TOOLS_DIR = REPO_ROOT / "tools"
DEFAULT_BUILD_DIR = REPO_ROOT / "llama.cpp" / "build"
DEFAULT_STOCK_BIN = REPO_ROOT / "bin-stock"
DEFAULT_MODEL = "models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DEFAULT_LOG_FILE = REPO_ROOT / "bench_results" / "shader_experiments.jsonl"


def build_tool_env() -> dict[str, str]:
    env = os.environ.copy()
    vk_sdk = TOOLS_DIR / "VulkanSDK"
    env["VULKAN_SDK"] = str(vk_sdk)
    prepend = [
        TOOLS_DIR / "cmake-4.5.1-windows-x86_64" / "bin",
        TOOLS_DIR / "ninja",
        TOOLS_DIR / "llvm-mingw-20261202-ucrt-x86_64" / "bin",
        vk_sdk / "Bin",
        TOOLS_DIR / "rga",
    ]
    extra = [str(p) for p in prepend if p.exists()]
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    env["DISABLE_VK_LAYER_VALVE_steam_overlay_1"] = "1"
    env["DISABLE_VK_LAYER_VALVE_steam_fossilize_1"] = "1"
    env["EOS_OVERLAY_DISABLE"] = "1"
    return env


def run_capture(
    cmd: list[str],
    env: dict[str, str],
    cwd: Path | None = None,
    stream: bool = False,
) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    if stream:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        chunks: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            chunks.append(line)
        rc = proc.wait()
        return rc, "".join(chunks), round(time.perf_counter() - t0, 3)

    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    return proc.returncode, proc.stdout, round(time.perf_counter() - t0, 3)


def get_llama_git_info(env: dict[str, str]) -> dict[str, Any]:
    llama_dir = REPO_ROOT / "llama.cpp"
    if not (llama_dir / ".git").exists():
        return {"commit": None, "dirty_files": [], "dirty_shaders": []}
    _, sha_out, _ = run_capture(["git", "rev-parse", "--short", "HEAD"], env, cwd=llama_dir)
    _, diff_out, _ = run_capture(["git", "status", "--porcelain"], env, cwd=llama_dir)
    dirty_files = [line[3:].strip() for line in diff_out.splitlines() if len(line) > 3]
    dirty_shaders = [
        f for f in dirty_files if f.endswith((".comp", ".glsl")) and "vulkan-shaders" in f.replace("\\", "/")
    ]
    return {
        "commit": sha_out.strip() or None,
        "dirty_files": dirty_files,
        "dirty_shaders": dirty_shaders,
    }


def discover_spvs_for_shaders(
    dirty_shaders: list[str],
    build_dir: Path,
    max_shaders: int,
) -> list[Path]:
    """Map changed .comp/.glsl sources to built .spv files in build_dir."""
    spv_dir = build_dir / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders.spv"
    if not spv_dir.exists():
        return []
    all_spvs = sorted(spv_dir.glob("*.spv"))
    matched: list[Path] = []
    for sh in dirty_shaders:
        stem = Path(sh).stem
        # Exact or prefix match (e.g. mul_mat_vec_iq4_xs -> mul_mat_vec_iq4_xs_f16_f32.spv)
        cands = [p for p in all_spvs if p.stem == stem or p.stem.startswith(stem + "_")]
        # Special mapping: mul_mm.comp -> matmul_*.spv
        if not cands and stem == "mul_mm":
            cands = [p for p in all_spvs if p.stem.startswith("matmul_iq4_xs") or p.stem.startswith("matmul_f16")]
        for c in cands:
            if c not in matched:
                matched.append(c)
            if len(matched) >= max_shaders:
                return matched
    return matched


def load_last_keep_baseline(log_file: Path) -> dict[str, Any] | None:
    if not log_file.exists():
        return None
    last_keep = None
    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(rec.get("recommendation", "")).startswith("KEEP") and rec.get("bench", {}).get("ok"):
            last_keep = rec
    return last_keep


def parse_llama_bench_json(out: str) -> dict[str, Any]:
    """Extract pp and tg tok/s from llama-bench -o json stdout (ignoring ggml log preamble)."""
    start = out.find("[")
    end = out.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return {"ok": False, "error": "No JSON array in llama-bench output", "raw_tail": out[-600:]}
    try:
        items = json.loads(out[start : end + 1])
    except json.JSONDecodeError as e:
        return {"ok": False, "error": f"JSON parse error: {e}", "raw_tail": out[-600:]}

    pp_ts = None
    pp_std = None
    tg_ts = None
    tg_std = None
    rows = []
    for it in items:
        np_ = int(it.get("n_prompt", 0))
        ng_ = int(it.get("n_gen", 0))
        avg = float(it.get("avg_ts", 0.0))
        std = float(it.get("stddev_ts", 0.0))
        label = f"pp{np_}" if np_ > 0 and ng_ == 0 else (f"tg{ng_}" if ng_ > 0 and np_ == 0 else f"pg{np_},{ng_}")
        rows.append({"test": label, "avg_ts": round(avg, 2), "stddev_ts": round(std, 2)})
        if np_ > 0 and ng_ == 0:
            pp_ts, pp_std = round(avg, 2), round(std, 2)
        elif ng_ > 0 and np_ == 0:
            tg_ts, tg_std = round(avg, 2), round(std, 2)

    return {
        "ok": bool(rows),
        "pp_ts": pp_ts,
        "pp_stddev": pp_std,
        "tg_ts": tg_ts,
        "tg_stddev": tg_std,
        "rows": rows,
    }


def parse_perf_logger_summary(parsed_text: str) -> dict[str, Any]:
    total_ms = None
    m = re.search(r"Aggregated Vulkan GPU Time:\s*([0-9.]+)\s*ms", parsed_text)
    if m:
        total_ms = float(m.group(1))
    categories = []
    top_ops = []
    section = None
    for line in parsed_text.splitlines():
        if "--- By Category ---" in line:
            section = "cat"
            continue
        if "--- Top " in line:
            section = "op"
            continue
        if not line.strip() or line.startswith(("Category", "Op / Shape", "===")):
            continue
        m_row = re.match(r"^(.+?)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)%$", line.strip())
        if not m_row:
            continue
        entry = {
            "name": m_row.group(1).strip(),
            "calls": int(m_row.group(2)),
            "total_ms": float(m_row.group(3)),
            "avg_us": float(m_row.group(4)),
            "share_pct": float(m_row.group(5)),
        }
        if section == "cat" and len(categories) < 8:
            categories.append(entry)
        elif section == "op" and len(top_ops) < 10:
            top_ops.append(entry)
    return {"total_gpu_ms": total_ms, "top_categories": categories, "top_ops": top_ops}


def decide_recommendation(
    record: dict[str, Any],
    base_tg: float | None,
    base_pp: float | None,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if not record["build"].get("skipped") and not record["build"].get("ok"):
        return "REVERT", ["Incremental build failed"]

    if not record["parity"].get("skipped") and not record["parity"].get("ok"):
        return "REVERT", ["Parity check failed against bin-stock/"]

    # Check RGA register spills
    spill_shaders = []
    for sh in record.get("rga", []):
        if sh.get("ok"):
            st = sh["summary"]["stats"]
            mix = sh["summary"]["isa_mix"]
            if st.get("vgpr_spills", 0) > 0 or st.get("scratch_bytes", 0) > 0 or mix.get("scratch", 0) > 0:
                spill_shaders.append(Path(sh["shader"]).name)
    if spill_shaders:
        reasons.append(f"RGA detected register spills in: {', '.join(spill_shaders)}")

    bench = record.get("bench", {})
    if bench.get("skipped") or not bench.get("ok"):
        if not bench.get("skipped"):
            return "INVESTIGATE", reasons + ["Benchmark failed to produce valid metrics"]
        return "INVESTIGATE", reasons + ["Benchmark skipped; verify performance before keeping"]

    tg = bench.get("tg_ts")
    pp = bench.get("pp_ts")
    tg_delta = ((tg - base_tg) / base_tg * 100.0) if (tg and base_tg) else None
    pp_delta = ((pp - base_pp) / base_pp * 100.0) if (pp and base_pp) else None
    bench["baseline_tg_ts"] = base_tg
    bench["baseline_pp_ts"] = base_pp
    bench["tg_delta_pct"] = round(tg_delta, 2) if tg_delta is not None else None
    bench["pp_delta_pct"] = round(pp_delta, 2) if pp_delta is not None else None

    if tg_delta is None and pp_delta is None:
        reasons.append("No prior KEEP baseline; recording as baseline")
        return "KEEP (baseline)", reasons

    deltas = [d for d in (tg_delta, pp_delta) if d is not None]
    best = max(deltas)
    worst = min(deltas)
    if best >= 0.5 and worst >= -1.5:
        reasons.append(f"Parity passed with speedup (tg={tg_delta}%, pp={pp_delta}%)")
        return "KEEP", reasons
    if best >= 0.5 and worst < -1.5:
        reasons.append(f"Mixed result (tg={tg_delta}%, pp={pp_delta}%); inspect tradeoff")
        return "INVESTIGATE", reasons
    reasons.append(f"No meaningful speedup over baseline (tg={tg_delta}%, pp={pp_delta}%)")
    return "REVERT", reasons


def main() -> int:
    ap = argparse.ArgumentParser(
        description="AutoKernel/AKO-style shader optimization gate: build -> RGA -> parity -> bench + perf log -> jsonl."
    )
    ap.add_argument("--name", default="exp", help="Short experiment tag (e.g. mmv_iq4xs_unroll)")
    ap.add_argument("--hypothesis", default="", help="One-line optimization hypothesis")
    ap.add_argument("--build-dir", default=str(DEFAULT_BUILD_DIR), help="CMake build dir (never bin-stock/)")
    ap.add_argument(
        "--targets",
        nargs="+",
        default=["llama-bench", "llama-completion", "llama-perplexity"],
        help="CMake build targets for incremental rebuild",
    )
    ap.add_argument("--skip-build", action="store_true", help="Skip incremental rebuild step")
    ap.add_argument(
        "--shaders",
        nargs="*",
        default=[],
        help="Explicit shader(s) (.comp, .spv, or variant name) for RGA analysis (default: auto-detect git diff)",
    )
    ap.add_argument("--max-shaders", type=int, default=5, help="Max auto-detected SPVs to analyze with RGA")
    ap.add_argument("--rga-spec", action="append", default=[], help="Spec constant forwarded to rga_analyze.py")
    ap.add_argument("--rga-baseline", default=None, help="Optional baseline JSON for RGA diff (single shader)")
    ap.add_argument("--skip-rga", action="store_true", help="Skip RGA ISA/occupancy check")
    ap.add_argument("--stock-bin", default=str(DEFAULT_STOCK_BIN), help="Read-only stock binary dir for parity check")
    ap.add_argument("--parity-mtp", action="store_true", help="Pass --mtp to scripts/verify_parity.py")
    ap.add_argument("--parity-sparse", action="store_true", help="Pass --sparse-check to scripts/verify_parity.py")
    ap.add_argument("--skip-parity", action="store_true", help="Skip verify_parity.py (not recommended)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="GGUF model path relative to repo root")
    ap.add_argument("--bench-p", type=int, default=512, help="llama-bench prompt tokens (-p)")
    ap.add_argument("--bench-n", type=int, default=128, help="llama-bench generation tokens (-n)")
    ap.add_argument("--bench-r", type=int, default=2, help="llama-bench repetitions (-r)")
    ap.add_argument("--skip-bench", action="store_true", help="Skip llama-bench micro-benchmark")
    ap.add_argument("--skip-perf-log", action="store_true", help="Skip GGML_VK_PERF_LOGGER=1 kernel breakdown")
    ap.add_argument("--baseline-tg", type=float, default=None, help="Override baseline tg tok/s")
    ap.add_argument("--baseline-pp", type=float, default=None, help="Override baseline pp tok/s")
    ap.add_argument("--log-file", default=str(DEFAULT_LOG_FILE), help="Output JSONL log path")
    ap.add_argument("--dry-run", action="store_true", help="Print planned pipeline steps and exit without running")
    args = ap.parse_args()

    build_dir = Path(args.build_dir).resolve()
    stock_bin = Path(args.stock_bin).resolve()
    if build_dir == stock_bin or stock_bin in build_dir.parents:
        print(f"ERROR: Refusing to build inside stock reference directory: {stock_bin}", file=sys.stderr)
        return 2

    opt_bin = build_dir / "bin"
    env = build_tool_env()
    git_info = get_llama_git_info(env)
    log_file = Path(args.log_file)
    if not log_file.is_absolute():
        log_file = (REPO_ROOT / log_file).resolve()

    if args.dry_run:
        print("=== shader_gate.py DRY RUN ===")
        print(f"  Name:       {args.name}")
        print(f"  Build dir:  {build_dir} -> bin: {opt_bin}")
        print(f"  Targets:    {args.targets} (skip={args.skip_build})")
        print(f"  Shaders:    {args.shaders or '(auto-detect from llama.cpp git diff)'}")
        print(f"  Stock bin:  {stock_bin} (read-only)")
        print(f"  Parity:     skip={args.skip_parity} (mtp={args.parity_mtp}, sparse={args.parity_sparse})")
        print(f"  Bench:      p={args.bench_p}, n={args.bench_n}, r={args.bench_r} (skip={args.skip_bench})")
        print(f"  Perf log:   skip={args.skip_perf_log}")
        print(f"  Log file:   {log_file}")
        print(f"  llama.cpp:  commit={git_info['commit']}, dirty_shaders={git_info['dirty_shaders']}")
        return 0

    record: dict[str, Any] = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "name": args.name,
        "hypothesis": args.hypothesis,
        "build_dir": str(build_dir),
        "git": git_info,
        "build": {"skipped": args.skip_build},
        "rga": [],
        "parity": {"skipped": args.skip_parity},
        "bench": {"skipped": args.skip_bench},
        "vk_perf": {"skipped": args.skip_perf_log},
    }

    # --- Step 1: Incremental Build ---
    if not args.skip_build:
        print(f"\n[1/5] Incremental rebuild in {build_dir} (targets: {', '.join(args.targets)})...")
        cmake = shutil.which("cmake", path=env["PATH"]) or "cmake"
        cmd = [cmake, "--build", str(build_dir), "--target", *args.targets]
        rc, out, dt = run_capture(cmd, env, cwd=REPO_ROOT, stream=True)
        record["build"] = {"skipped": False, "ok": rc == 0, "returncode": rc, "elapsed_s": dt}
        if rc != 0:
            print(f"  BUILD FAILED (rc={rc}) in {dt}s")
            record["recommendation"], record["reasons"] = decide_recommendation(record, None, None)
            _append_log(log_file, record)
            return 1
        print(f"  Build succeeded in {dt}s.")

    # --- Step 2: RGA ISA / Occupancy Check ---
    if not args.skip_rga:
        print("\n[2/5] Running RGA gfx1100 ISA / occupancy check...")
        shader_targets: list[str] = list(args.shaders)
        if not shader_targets and git_info["dirty_shaders"]:
            spvs = discover_spvs_for_shaders(git_info["dirty_shaders"], build_dir, args.max_shaders)
            shader_targets = [str(p) for p in spvs]
        if not shader_targets:
            print("  No explicit --shaders provided and no modified shaders in llama.cpp git diff; skipping RGA.")
        else:
            rga_script = str(SCRIPTS_DIR / "rga_analyze.py")
            for idx, sh in enumerate(shader_targets):
                cmd = [sys.executable, rga_script, sh, "--build-dir", str(build_dir), "--json"]
                for sp in args.rga_spec:
                    cmd.extend(["--spec", sp])
                if args.rga_baseline and idx == 0:
                    cmd.extend(["--diff", args.rga_baseline])
                rc, out, dt = run_capture(cmd, env, cwd=REPO_ROOT)
                if rc == 0:
                    try:
                        parsed = json.loads(out)
                        cur = parsed.get("current", parsed)
                        st = cur["stats"]
                        occ = cur["occupancy"]
                        mix = cur["isa_mix"]
                        print(
                            f"  {Path(cur['input']).name}: VGPR={st['vgprs']} SGPR={st['sgprs']} "
                            f"LDS={st['lds_bytes']}B spills={st['vgpr_spills']} scratch={st['scratch_bytes']}B "
                            f"Wave{occ['compiled_wave_size']} W32-occ={occ['wave32_waves_per_simd']}/16 ({occ['wave32_occupancy_pct']}%) "
                            f"insts={mix['total_insts']} wmma={mix['wmma']} vmem={mix['vmem_total']} lds={mix['lds_total']}"
                        )
                        record["rga"].append({"shader": sh, "ok": True, "elapsed_s": dt, "summary": cur})
                    except json.JSONDecodeError:
                        print(f"  WARN: Could not parse rga_analyze.py JSON for {sh}")
                        record["rga"].append({"shader": sh, "ok": False, "error": out[-400:]})
                else:
                    print(f"  WARN: rga_analyze.py failed for {sh} (rc={rc}): {out.strip()[:300]}")
                    record["rga"].append({"shader": sh, "ok": False, "returncode": rc, "error": out[-400:]})

    # --- Step 3: Parity Gate ---
    if not args.skip_parity:
        print("\n[3/5] Running correctness parity gate (scripts/verify_parity.py)...")
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "verify_parity.py"),
            "--stock",
            str(stock_bin),
            "--opt",
            str(opt_bin),
        ]
        if args.parity_mtp:
            cmd.append("--mtp")
        if args.parity_sparse:
            cmd.append("--sparse-check")
        rc, out, dt = run_capture(cmd, env, cwd=REPO_ROOT, stream=True)
        ppl_m = re.search(r"Stock PPL\s*=\s*([0-9.]+).*Opt PPL\s*=\s*([0-9.]+)", out)
        exact_greedy = "EXACT MATCH (base greedy output identical!)" in out
        record["parity"] = {
            "skipped": False,
            "ok": rc == 0,
            "returncode": rc,
            "elapsed_s": dt,
            "stock_ppl": float(ppl_m.group(1)) if ppl_m else None,
            "opt_ppl": float(ppl_m.group(2)) if ppl_m else None,
            "exact_greedy_match": exact_greedy,
        }
        if rc != 0:
            print(f"  PARITY FAILED (rc={rc}) in {dt}s — aborting benchmark.")
            record["recommendation"], record["reasons"] = decide_recommendation(record, None, None)
            _append_log(log_file, record)
            return 1

    # --- Step 4a: Micro-Benchmark ---
    if not args.skip_bench:
        print(f"\n[4/5] Running llama-bench micro-benchmark (-p {args.bench_p} -n {args.bench_n} -r {args.bench_r})...")
        bench_exe = opt_bin / "llama-bench.exe"
        if not bench_exe.exists():
            print(f"  ERROR: {bench_exe} not found.", file=sys.stderr)
            record["bench"] = {"skipped": False, "ok": False, "error": f"Missing {bench_exe}"}
        else:
            cmd = [
                str(bench_exe),
                "-m",
                args.model,
                "-ngl",
                "999",
                "-fa",
                "1",
                "-lzm",
                "off",
                "-ot",
                "per_layer_token_embd=CPU",
                "-ctk",
                "q8_0",
                "-ctv",
                "q4_0",
                "-ub",
                "512",
                "-p",
                str(args.bench_p),
                "-n",
                str(args.bench_n),
                "-r",
                str(args.bench_r),
                "-o",
                "json",
            ]
            rc, out, dt = run_capture(cmd, env, cwd=REPO_ROOT)
            parsed = parse_llama_bench_json(out) if rc == 0 else {"ok": False, "returncode": rc, "raw_tail": out[-500:]}
            parsed["skipped"] = False
            parsed["elapsed_s"] = dt
            record["bench"] = parsed
            if parsed.get("ok"):
                print(
                    f"  Bench result ({dt}s): pp{args.bench_p}={parsed.get('pp_ts')} +/- {parsed.get('pp_stddev')} tok/s | "
                    f"tg{args.bench_n}={parsed.get('tg_ts')} +/- {parsed.get('tg_stddev')} tok/s"
                )
            else:
                print(f"  Bench failed: {parsed.get('error') or parsed.get('returncode')}")

    # --- Step 4b: GGML_VK_PERF_LOGGER=1 + parse_vk_perf.py ---
    if not args.skip_perf_log:
        print("\n[4b/5] Capturing GGML_VK_PERF_LOGGER=1 breakdown via scripts/parse_vk_perf.py...")
        bench_exe = opt_bin / "llama-bench.exe"
        if bench_exe.exists():
            perf_env = dict(env)
            perf_env["GGML_VK_PERF_LOGGER"] = "1"
            cmd = [
                str(bench_exe),
                "-m",
                args.model,
                "-ngl",
                "999",
                "-fa",
                "1",
                "-lzm",
                "off",
                "-ot",
                "per_layer_token_embd=CPU",
                "-ctk",
                "q8_0",
                "-ctv",
                "q4_0",
                "-ub",
                "512",
                "-p",
                str(args.bench_p),
                "-n",
                "32",
                "-r",
                "1",
            ]
            rc, out, dt = run_capture(cmd, perf_env, cwd=REPO_ROOT)
            with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8") as tf:
                tf.write(out)
                tmp_log = Path(tf.name)
            try:
                prc, pout, _ = run_capture(
                    [sys.executable, str(SCRIPTS_DIR / "parse_vk_perf.py"), str(tmp_log), "15"],
                    env,
                    cwd=REPO_ROOT,
                )
                print(pout)
                perf_summary = parse_perf_logger_summary(pout)
                perf_summary["ok"] = rc == 0 and prc == 0
                perf_summary["skipped"] = False
                perf_summary["elapsed_s"] = dt
                record["vk_perf"] = perf_summary
            finally:
                tmp_log.unlink(missing_ok=True)
        else:
            record["vk_perf"] = {"skipped": False, "ok": False, "error": f"Missing {bench_exe}"}

    # --- Step 5: Recommendation & Log ---
    prev = load_last_keep_baseline(log_file)
    base_tg = args.baseline_tg if args.baseline_tg is not None else (prev["bench"].get("tg_ts") if prev else None)
    base_pp = args.baseline_pp if args.baseline_pp is not None else (prev["bench"].get("pp_ts") if prev else None)

    rec_str, reasons = decide_recommendation(record, base_tg, base_pp)
    record["recommendation"] = rec_str
    record["reasons"] = reasons
    _append_log(log_file, record)

    print("\n[5/5] === SHADER GATE VERDICT ===")
    print(f"  Experiment:     {record['name']}")
    print(f"  Recommendation: {rec_str}")
    for r in reasons:
        print(f"  - {r}")
    print(f"  Logged to:      {log_file}")
    return 0 if rec_str.startswith("KEEP") else 1


def _append_log(log_file: Path, record: dict[str, Any]) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    sys.exit(main())
