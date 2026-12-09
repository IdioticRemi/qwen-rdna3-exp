#!/usr/bin/env python3
"""Run a llama.cpp command while sampling Windows WDDM Dedicated & Shared GPU memory."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time


def configure_stdio():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def qx_engine_gpu_lock_held() -> bool:
    """True while a Rust `engine/` (qx-vk) process holds the GPU.

    qx-vk opens %TEMP%/qx-rdna3-gpu.lock with share mode 0 for its whole lifetime, so any other
    open fails with a sharing violation (PermissionError) exactly while the engine uses the GPU.
    """
    lock = os.path.join(tempfile.gettempdir(), "qx-rdna3-gpu.lock")
    if not os.path.exists(lock):
        return False
    try:
        with open(lock, "rb"):
            return False
    except PermissionError:
        return True
    except OSError:
        return False


def find_running_llama_procs() -> list[str]:
    if qx_engine_gpu_lock_held():
        return ["qx engine (GPU lock %TEMP%\\qx-rdna3-gpu.lock held)"]
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-Process -Name 'llama-*' -ErrorAction SilentlyContinue | ForEach-Object { \"$($_.ProcessName) (PID $($_.Id))\" }",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    except Exception:
        return []


def sample_gpu_mem(pid: int, stop_evt: threading.Event, stats: dict):
    ps_cmd = (
        "$p = Get-Counter "
        "'\\GPU Adapter Memory(*)\\Dedicated Usage',"
        "'\\GPU Adapter Memory(*)\\Shared Usage',"
        "'\\GPU Process Memory(pid_" + str(pid) + "_*)\\Dedicated Usage',"
        "'\\GPU Process Memory(pid_" + str(pid) + "_*)\\Shared Usage' "
        "-ErrorAction SilentlyContinue; "
        "if ($p) { $p.CounterSamples | ForEach-Object { \"$($_.Path)=$($_.CookedValue)\" } }"
    )
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3,
            )
            proc_ded = 0.0
            proc_shr = 0.0
            adap_ded = 0.0
            adap_shr = 0.0
            for line in out.splitlines():
                if "=" not in line:
                    continue
                path, val_s = line.rsplit("=", 1)
                val = float(val_s) / (1024 * 1024)
                pl = path.lower()
                if "gpu process memory" in pl:
                    if "dedicated usage" in pl:
                        proc_ded += val
                    elif "shared usage" in pl:
                        proc_shr += val
                elif "gpu adapter memory" in pl:
                    if "dedicated usage" in pl:
                        adap_ded = max(adap_ded, val)
                    elif "shared usage" in pl:
                        adap_shr = max(adap_shr, val)
            stats["proc_ded_peak_mib"] = max(stats["proc_ded_peak_mib"], proc_ded)
            stats["proc_shr_peak_mib"] = max(stats["proc_shr_peak_mib"], proc_shr)
            stats["adap_ded_peak_mib"] = max(stats["adap_ded_peak_mib"], adap_ded)
            stats["adap_shr_peak_mib"] = max(stats["adap_shr_peak_mib"], adap_shr)
            stats["samples"] += 1
        except Exception:
            pass
        stop_evt.wait(0.5)


def main():
    configure_stdio()

    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", help="Write summary JSON to file")
    parser.add_argument("--perf-log", action="store_true", help="Enable GGML_VK_PERF_LOGGER=1")
    parser.add_argument(
        "--allow-existing",
        action="store_true",
        help="Allow launching even if another llama-* process is already running",
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("No command provided", file=sys.stderr)
        sys.exit(2)

    if not args.allow_existing:
        existing = find_running_llama_procs()
        if existing:
            print(
                "[VRAM_BENCH] Refusing to start while another llama-* process holds GPU VRAM: "
                + ", ".join(existing),
                file=sys.stderr,
            )
            sys.exit(3)

    env = os.environ.copy()
    env["DISABLE_VK_LAYER_VALVE_steam_overlay_1"] = "1"
    env["DISABLE_VK_LAYER_VALVE_steam_fossilize_1"] = "1"
    env["EOS_OVERLAY_DISABLE"] = "1"
    if args.perf_log:
        env["GGML_VK_PERF_LOGGER"] = "1"

    cmd[0] = os.path.abspath(cmd[0]) if os.path.exists(cmd[0]) else cmd[0]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    stats = {
        "proc_ded_peak_mib": 0.0,
        "proc_shr_peak_mib": 0.0,
        "adap_ded_peak_mib": 0.0,
        "adap_shr_peak_mib": 0.0,
        "samples": 0,
    }
    stop_evt = threading.Event()
    t = threading.Thread(target=sample_gpu_mem, args=(proc.pid, stop_evt, stats), daemon=True)
    t.start()

    lines = []
    rc = -1
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                sys.stdout.write(line)
                sys.stdout.flush()
            except UnicodeEncodeError:
                sys.stdout.write(line.encode("ascii", "replace").decode("ascii"))
                sys.stdout.flush()
            lines.append(line)
        rc = proc.wait()
    finally:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
        stop_evt.set()
        t.join(timeout=2)

    elapsed = time.perf_counter() - t0

    summary = {
        "returncode": rc,
        "elapsed_s": round(elapsed, 3),
        **{k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()},
    }
    print(f"\n[VRAM_BENCH] {json.dumps(summary)}")
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"cmd": cmd, "summary": summary, "output": "".join(lines)}, f, indent=2)
    sys.exit(rc)


if __name__ == "__main__":
    main()
