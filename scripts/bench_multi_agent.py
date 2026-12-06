#!/usr/bin/env python3
"""Multi-agent concurrent streaming & KV cache-contention benchmark for llama-server (RDNA 3 Vulkan).

Strictly runs ONE llama-server.exe at a time with try/finally cleanup, continuous WDDM Dedicated/Shared
VRAM sampling, and per-token SSE inter-token latency (ITL) / stall-spike tracking.
"""
import argparse
import concurrent.futures
import http.client
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_EXE = REPO_ROOT / "llama.cpp" / "build" / "bin" / "llama-server.exe"
MODEL_PATH = REPO_ROOT / "models" / "Qwen4-35B-A3B-GGUF" / "UD-IQ4_XS" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE_PATH = REPO_ROOT / "models" / "Qwen4-35B-A3B-GGUF" / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file"
LOOP3_PATH = REPO_ROOT / "models" / "Qwen4-35B-A3B-GGUF" / "loop" / "qwen4-35b-a3b-loop-t3.gguf"
CORPUS_PATH = REPO_ROOT / "bench_data" / "coding_ppl.txt"
PORT = 18091


def check_no_existing_llama():
    ps = "(Get-Process -Name 'llama-*' -ErrorAction SilentlyContinue | Measure-Object).Count"
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True).strip()
    if int(out or "0") > 0:
        raise RuntimeError("Existing llama-* process detected! Stop it before running GPU benchmarks.")


def sample_vram_once(pid: int) -> dict:
    ps = f"""
$a = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
$as = (Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples
$p = (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object {{ $_.InstanceName -like '*pid_{pid}_*' }}
$ps = (Get-Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object {{ $_.InstanceName -like '*pid_{pid}_*' }}
$ad = if ($a) {{ ($a | Measure-Object CookedValue -Maximum).Maximum / 1MB }} else {{ 0 }}
$ash = if ($as) {{ ($as | Measure-Object CookedValue -Maximum).Maximum / 1MB }} else {{ 0 }}
$pd = if ($p) {{ ($p | Measure-Object CookedValue -Sum).Sum / 1MB }} else {{ 0 }}
$psh = if ($ps) {{ ($ps | Measure-Object CookedValue -Sum).Sum / 1MB }} else {{ 0 }}
Write-Output ("{{0:F1}},{{1:F1}},{{2:F1}},{{3:F1}}" -f $pd, $psh, $ad, $ash)
"""
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True, timeout=8).strip()
        vals = [float(x) for x in out.splitlines()[-1].split(",")]
        return {"proc_ded": vals[0], "proc_shr": vals[1], "adap_ded": vals[2], "adap_shr": vals[3]}
    except Exception:
        return {}


class VramMonitor:
    def __init__(self, pid: int, interval_s: float = 1.5):
        self.pid = pid
        self.interval_s = interval_s
        self.stop_evt = threading.Event()
        self.samples: list[dict] = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop_evt.is_set():
            s = sample_vram_once(self.pid)
            if s:
                s["t"] = time.perf_counter()
                self.samples.append(s)
            self.stop_evt.wait(self.interval_s)

    def stop(self) -> dict:
        self.stop_evt.set()
        self.thread.join(timeout=10)
        if not self.samples:
            return {"proc_ded_peak": 0.0, "proc_shr_peak": 0.0, "adap_ded_peak": 0.0, "adap_shr_peak": 0.0}
        return {
            "proc_ded_peak": round(max(s["proc_ded"] for s in self.samples), 1),
            "proc_shr_peak": round(max(s["proc_shr"] for s in self.samples), 1),
            "adap_ded_peak": round(max(s["adap_ded"] for s in self.samples), 1),
            "adap_shr_peak": round(max(s["adap_shr"] for s in self.samples), 1),
        }


def build_unique_code_context(corpus: str, agent_id: str, approx_tokens: int) -> str:
    # ~3.5 chars per token in C++ code. Add unique agent tag at the very start so KV prefixes do not collide.
    target_chars = max(200, int(approx_tokens * 3.4))
    header = (
        f"// === AGENT_SESSION_ID: {agent_id} ===\n"
        f"// Unique repository workspace snapshot for thread {agent_id}.\n"
    )
    chunks = [header]
    i = 0
    total = len(header)
    while total < target_chars:
        block = f"\n// [{agent_id} module_{i}]\n" + corpus
        chunks.append(block)
        total += len(block)
        i += 1
    return "".join(chunks)[:target_chars]


def stream_chat_request(
    req_id: str,
    messages: list[dict],
    max_tokens: int = 256,
    enable_thinking: bool = False,
    start_delay_s: float = 0.0,
    timeout_s: float = 240.0,
) -> dict:
    if start_delay_s > 0:
        time.sleep(start_delay_s)

    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }).encode("utf-8")

    t_send = time.perf_counter()
    t_first = None
    token_times: list[float] = []
    timings = {}
    usage = {}
    status = 0
    err = None
    content_chunks = 0

    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout_s)
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            err = resp.read().decode("utf-8", errors="replace")[:300]
        else:
            buf = b""
            while True:
                line = resp.readline()
                if not line:
                    break
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    obj = json.loads(payload.decode("utf-8", errors="replace"))
                except Exception:
                    continue
                now = time.perf_counter()
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        if t_first is None:
                            t_first = now
                        token_times.append(now)
                        content_chunks += 1
                if "timings" in obj and obj["timings"]:
                    timings = obj["timings"]
                if "usage" in obj and obj["usage"]:
                    usage = obj["usage"]
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        conn.close()

    t_end = time.perf_counter()
    itls_ms = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
    itls_sorted = sorted(itls_ms)

    def pct(arr, p):
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, int(round((p / 100.0) * (len(arr) - 1))))
        return round(arr[idx], 2)

    decode_s = (t_end - t_first) if (t_first is not None and t_end > t_first) else 0.0
    gen_n = timings.get("predicted_n") or usage.get("completion_tokens") or content_chunks
    wall_decode_tps = ((gen_n - 1) / decode_s) if (decode_s > 0 and gen_n > 1) else 0.0

    return {
        "req_id": req_id,
        "status": status,
        "error": err,
        "t_send": round(t_send, 4),
        "t_first": round(t_first, 4) if t_first else None,
        "t_end": round(t_end, 4),
        "ttft_ms": round((t_first - t_send) * 1000.0, 1) if t_first else None,
        "total_ms": round((t_end - t_send) * 1000.0, 1),
        "cache_n": timings.get("cache_n", 0),
        "prompt_n": timings.get("prompt_n", 0),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 1),
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 1),
        "predicted_n": gen_n,
        "server_tg_tps": round(timings.get("predicted_per_second", 0.0), 1),
        "wall_decode_tps": round(wall_decode_tps, 1),
        "draft_n": timings.get("draft_n", 0),
        "draft_acc": timings.get("draft_n_accepted", 0),
        "itl_p50_ms": pct(itls_sorted, 50),
        "itl_p95_ms": pct(itls_sorted, 95),
        "itl_p99_ms": pct(itls_sorted, 99),
        "itl_max_ms": round(max(itls_ms), 1) if itls_ms else 0.0,
        "stalls_gt_100ms": sum(1 for x in itls_ms if x > 100.0),
        "stalls_gt_500ms": sum(1 for x in itls_ms if x > 500.0),
    }


def run_parallel_wave(tasks: list[dict]) -> dict:
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as ex:
        futs = [ex.submit(stream_chat_request, **t) for t in tasks]
        for f in futs:
            results.append(f.result())
    wall_s = time.perf_counter() - t0
    ok = [r for r in results if r["status"] == 200 and r["t_first"] is not None]
    # Overlap decode window across all ok streams
    if ok:
        first_dec = min(r["t_first"] for r in ok)
        last_dec = max(r["t_end"] for r in ok)
        dec_window = max(0.001, last_dec - first_dec)
        total_gen = sum(r["predicted_n"] for r in ok)
        agg_wall_tps = round(total_gen / dec_window, 1)
        agg_srv_tps = round(sum(r["server_tg_tps"] for r in ok), 1)
        avg_per_stream_tps = round(statistics.mean(r["server_tg_tps"] for r in ok), 1)
        max_itl = round(max(r["itl_max_ms"] for r in ok), 1)
        p95_itl = round(max(r["itl_p95_ms"] for r in ok), 1)
        avg_ttft = round(statistics.mean(r["ttft_ms"] for r in ok), 1)
        max_ttft = round(max(r["ttft_ms"] for r in ok), 1)
    else:
        agg_wall_tps = agg_srv_tps = avg_per_stream_tps = max_itl = p95_itl = avg_ttft = max_ttft = 0.0

    return {
        "wall_s": round(wall_s, 2),
        "n_ok": len(ok),
        "n_total": len(tasks),
        "agg_wall_tps": agg_wall_tps,
        "agg_srv_tps": agg_srv_tps,
        "avg_per_stream_tps": avg_per_stream_tps,
        "avg_ttft_ms": avg_ttft,
        "max_ttft_ms": max_ttft,
        "p95_itl_max_ms": p95_itl,
        "itl_max_ms": max_itl,
        "streams": results,
    }


def start_server(args_extra: list[str], log_path: Path):
    check_no_existing_llama()
    env = os.environ.copy()
    env["DISABLE_VK_LAYER_VALVE_steam_overlay_1"] = "1"
    env["DISABLE_VK_LAYER_VALVE_steam_fossilize_1"] = "1"
    env["EOS_OVERLAY_DISABLE"] = "1"

    cmd = [
        str(SERVER_EXE),
        "-m", str(MODEL_PATH),
        "--alias", "qwen4-35b-a3b",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-ngl", "999",
        "-fit", "off",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-lzm", "off",
        "--load-mode", "none",
        "-ot", "per_layer_token_embd=CPU",
        "--ple", str(PLE_PATH),
        "--kv-unified",
        "--cache-ram", "12288",
        "--cache-idle-slots",
        "--jinja",
        "-t", "8", "-tb", "8",
        "-b", "2048", "-ub", "512",
    ] + args_extra

    log_f = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 90:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}), see {log_path}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
            conn.request("GET", "/health")
            r = conn.getresponse()
            r.read()
            conn.close()
            if r.status == 200:
                return proc, log_f
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    proc.wait(timeout=10)
    log_f.close()
    raise RuntimeError(f"Timed out waiting for llama-server health, see {log_path}")


def stop_server(proc, log_f):
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    finally:
        log_f.close()
        time.sleep(1.0)


def short_prompt(idx: int) -> list[dict]:
    topics = [
        "Write a header-only C++20 lock-free SPSC ring buffer with cache-line padding and acquire/release atomics. Output code only.",
        "Write a C++20 thread-safe LRU cache with O(1) get/put using std::list and std::unordered_map plus shared_mutex. Output code only.",
        "Write a C++20 memory arena allocator supporting aligned allocations, reset, and RAII scoped checkpoints. Output code only.",
        "Write a C++20 coroutine-free work-stealing thread pool with Chase-Lev deque skeleton. Output code only.",
        "Write a C++20 intrusive red-black tree node and insertion helper with zero heap allocations. Output code only.",
        "Write a C++20 SIMD-friendly flat open-addressing hash map with linear probing and tombstones. Output code only.",
    ]
    return [{"role": "user", "content": f"[Task #{idx}] " + topics[idx % len(topics)]}]


def long_agent_prompt(corpus: str, agent_id: str, approx_tokens: int, question: str) -> list[dict]:
    ctx = build_unique_code_context(corpus, agent_id, approx_tokens)
    return [
        {"role": "system", "content": f"You are coding subagent {agent_id}. Be concise and output C++ code directly."},
        {"role": "user", "content": f"Codebase context:\n```cpp\n{ctx}\n```\n\nTask: {question}"},
    ]


def print_wave(label: str, w: dict):
    print(
        f"  [{label}] ok={w['n_ok']}/{w['n_total']} | wall={w['wall_s']}s | "
        f"per_stream={w['avg_per_stream_tps']} t/s | agg_srv={w['agg_srv_tps']} t/s (agg_wall={w['agg_wall_tps']} t/s) | "
        f"TTFT avg/max={w['avg_ttft_ms']}/{w['max_ttft_ms']} ms | ITL p95/max={w['p95_itl_max_ms']}/{w['itl_max_ms']} ms"
    )
    for s in w["streams"]:
        extra = f" | acc={s['draft_acc']}/{s['draft_n']}" if s["draft_n"] else ""
        err = f" | ERR={s['error']}" if s["error"] else ""
        print(
            f"     - {s['req_id']:14s}: st={s['status']} pp={s['prompt_n']}(cache={s['cache_n']}) "
            f"gen={s['predicted_n']} tg={s['server_tg_tps']} t/s ttft={s['ttft_ms']}ms "
            f"itl(p50/p95/max)={s['itl_p50_ms']}/{s['itl_p95_ms']}/{s['itl_max_ms']}ms "
            f"stalls(>100/>500)={s['stalls_gt_100ms']}/{s['stalls_gt_500ms']}{extra}{err}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "bench_results" / "multi_agent_bench.json"))
    ap.add_argument("--configs", default="A,B,F,C,D", help="Comma-separated configs to run: A,B,F,C,D")
    args = ap.parse_args()
    wanted = {x.strip().upper() for x in args.configs.split(",") if x.strip()}

    corpus = CORPUS_PATH.read_text(encoding="utf-8")
    out_path = Path(args.out)
    report = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    # ------------------------------------------------------------------
    # Config A: 256K unified, -np 2, T=1, ncmoe=0 (2-slot full GPU)
    # ------------------------------------------------------------------
    if "A" in wanted:
        print("\n=== Config A: 256K Unified, -np 2, T=1 (ncmoe=0, no MTP) ===")
        proc, lf = start_server(["-c", "262144", "-np", "2"], REPO_ROOT / "bench_results" / "ma_cfgA.log")
        mon = VramMonitor(proc.pid)
        mon.start()
        try:
            # Warmup 1 short call
            stream_chat_request("warmup", short_prompt(0), max_tokens=16)

            w_1 = run_parallel_wave([{"req_id": "s1_solo", "messages": short_prompt(1), "max_tokens": 256}])
            print_wave("A1: 1 stream (solo)", w_1)

            w_2 = run_parallel_wave([
                {"req_id": "s1_pair", "messages": short_prompt(2), "max_tokens": 256},
                {"req_id": "s2_pair", "messages": short_prompt(3), "max_tokens": 256},
            ])
            print_wave("A2: 2 simultaneous streams", w_2)

            # Prefill spike: Stream 1 decodes 384 tokens while Stream 2 injects a 16K context 0.6s later
            w_spike = run_parallel_wave([
                {"req_id": "s1_decoder", "messages": short_prompt(4), "max_tokens": 384},
                {"req_id": "s2_prefill16k", "messages": long_agent_prompt(corpus, "SPIKE_16K", 16000, "Summarize the main structs in 4 bullet points."), "max_tokens": 128, "start_delay_s": 0.6},
            ])
            print_wave("A3: 1 decoding + 16K prefill spike", w_spike)
        finally:
            vram = mon.stop()
            stop_server(proc, lf)
        print(f"  VRAM peak: {vram}")
        report["A_256k_np2_t1"] = {"vram": vram, "solo": w_1, "par2": w_2, "prefill16k_spike": w_spike}
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Config B: 256K unified, -np 4, T=1, ncmoe=0 (4-slot full GPU + 6-agent slot/RAM thrash)
    # ------------------------------------------------------------------
    if "B" in wanted:
        print("\n=== Config B: 256K Unified, -np 4, T=1 (ncmoe=0, no MTP) ===")
        proc, lf = start_server(["-c", "262144", "-np", "4"], REPO_ROOT / "bench_results" / "ma_cfgB.log")
        mon = VramMonitor(proc.pid)
        mon.start()
        try:
            stream_chat_request("warmup", short_prompt(0), max_tokens=16)

            w_2 = run_parallel_wave([
                {"req_id": "b_s1", "messages": short_prompt(1), "max_tokens": 256},
                {"req_id": "b_s2", "messages": short_prompt(2), "max_tokens": 256},
            ])
            print_wave("B1: 2 simultaneous streams (on -np 4)", w_2)

            w_4 = run_parallel_wave([
                {"req_id": "b_s1", "messages": short_prompt(0), "max_tokens": 256},
                {"req_id": "b_s2", "messages": short_prompt(1), "max_tokens": 256},
                {"req_id": "b_s3", "messages": short_prompt(2), "max_tokens": 256},
                {"req_id": "b_s4", "messages": short_prompt(3), "max_tokens": 256},
            ])
            print_wave("B2: 4 simultaneous streams", w_4)

            # 3 decoding while 4th injects 16K prefill
            w_spike = run_parallel_wave([
                {"req_id": "b_dec1", "messages": short_prompt(0), "max_tokens": 384},
                {"req_id": "b_dec2", "messages": short_prompt(1), "max_tokens": 384},
                {"req_id": "b_dec3", "messages": short_prompt(2), "max_tokens": 384},
                {"req_id": "b_pf16k", "messages": long_agent_prompt(corpus, "B_SPIKE_16K", 16000, "List 5 key symbols concisely."), "max_tokens": 128, "start_delay_s": 0.6},
            ])
            print_wave("B3: 3 decoding + 16K prefill spike", w_spike)

            # Slot + RAM-cache thrashing: 6 unique 12K-token agents rotating across 4 slots!
            # Wave 1: Agents 1..4 cold prefill into all 4 VRAM slots (48K total)
            a_msgs = {
                i: long_agent_prompt(corpus, f"AGENT_{i}", 12000, f"Write a short 10-line helper for agent {i}.")
                for i in range(1, 7)
            }
            w_thrash1 = run_parallel_wave([
                {"req_id": f"ag{i}_cold", "messages": a_msgs[i], "max_tokens": 64} for i in range(1, 5)
            ])
            print_wave("B4a: 4x12K cold fill (slots 0..3)", w_thrash1)

            # Wave 2: Agents 5 & 6 arrive while Agents 3 & 4 continue (forces eviction of Agents 1 & 2 to RAM cache!)
            a_msgs_turn2 = {
                i: a_msgs[i] + [{"role": "assistant", "content": f"Done step 1 for agent {i}."}, {"role": "user", "content": "Now add unit test assertions in 10 lines."}]
                for i in range(1, 5)
            }
            w_thrash2 = run_parallel_wave([
                {"req_id": "ag3_warm", "messages": a_msgs_turn2[3], "max_tokens": 128},
                {"req_id": "ag4_warm", "messages": a_msgs_turn2[4], "max_tokens": 128},
                {"req_id": "ag5_evict", "messages": a_msgs[5], "max_tokens": 128},
                {"req_id": "ag6_evict", "messages": a_msgs[6], "max_tokens": 128},
            ])
            print_wave("B4b: 2 warm + 2 new 12K agents (evicts ag1/ag2 to RAM)", w_thrash2)

            # Wave 3: Agents 1 & 2 come back -> must restore from --cache-ram while Agents 3 & 4 decode!
            w_thrash3 = run_parallel_wave([
                {"req_id": "ag1_restore", "messages": a_msgs_turn2[1], "max_tokens": 128},
                {"req_id": "ag2_restore", "messages": a_msgs_turn2[2], "max_tokens": 128},
                {"req_id": "ag3_cont", "messages": a_msgs_turn2[3] + [{"role": "assistant", "content": "Added assertions."}, {"role": "user", "content": "Now write a 15-line benchmark harness."}], "max_tokens": 192},
                {"req_id": "ag4_cont", "messages": a_msgs_turn2[4] + [{"role": "assistant", "content": "Added assertions."}, {"role": "user", "content": "Now write a 15-line benchmark harness."}], "max_tokens": 192},
            ])
            print_wave("B4c: ag1/ag2 RAM-cache restore while ag3/ag4 decode", w_thrash3)
        finally:
            vram = mon.stop()
            stop_server(proc, lf)
        print(f"  VRAM peak: {vram}")
        report["B_256k_np4_t1"] = {
            "vram": vram,
            "par2": w_2,
            "par4": w_4,
            "prefill16k_spike": w_spike,
            "thrash_cold": w_thrash1,
            "thrash_evict": w_thrash2,
            "thrash_restore": w_thrash3,
        }
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Config F: Hard KV-Pool Fight! (-c 49152 unified, -np 4, 4 x 18K = 72K > 48K!)
    # Plus Config F_ram: tiny --cache-ram 256 so evicted agents miss RAM cache and must full re-prefill!
    # ------------------------------------------------------------------
    if "F" in wanted:
        print("\n=== Config F: Hard KV-Pool Fight (-c 49152 unified, -np 4, 4x18K=72K > 48K) ===")
        proc, lf = start_server(["-c", "49152", "-np", "4"], REPO_ROOT / "bench_results" / "ma_cfgF.log")
        mon = VramMonitor(proc.pid)
        mon.start()
        try:
            stream_chat_request("warmup", short_prompt(0), max_tokens=16)

            f_msgs = {
                i: long_agent_prompt(corpus, f"FIGHT_{i}", 18000, f"Write a 20-line C++ parser routine for worker {i}.")
                for i in range(1, 5)
            }
            # All 4 fire concurrently, demanding ~72K KV cells inside a 48K unified KV cache!
            w_fight = run_parallel_wave([
                {"req_id": f"fight_{i}", "messages": f_msgs[i], "max_tokens": 192, "start_delay_s": (i - 1) * 0.15}
                for i in range(1, 5)
            ])
            print_wave("F1: 4x18K (72K demand) fighting over 48K unified KV", w_fight)

            # Follow-up turn from all 4 agents (forces repeated cache eviction / re-prefill thrash!)
            w_fight2 = run_parallel_wave([
                {
                    "req_id": f"fight_{i}_t2",
                    "messages": f_msgs[i] + [{"role": "assistant", "content": "Implemented parser."}, {"role": "user", "content": "Add error handling in 20 lines."}],
                    "max_tokens": 192,
                    "start_delay_s": (i - 1) * 0.15,
                }
                for i in range(1, 5)
            ])
            print_wave("F2: Turn-2 fight (4x18K re-contending for 48K KV)", w_fight2)
        finally:
            vram = mon.stop()
            stop_server(proc, lf)
        print(f"  VRAM peak: {vram}")
        report["F_kv_fight_48k_np4"] = {"vram": vram, "fight_turn1": w_fight, "fight_turn2": w_fight2}
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print("\n=== Config F2: RAM-Cache Exhaustion Fight (-c 49152, -np 4, --cache-ram 128) ===")
        proc, lf = start_server(["-c", "49152", "-np", "4", "--cache-ram", "128"], REPO_ROOT / "bench_results" / "ma_cfgF2.log")
        mon = VramMonitor(proc.pid)
        mon.start()
        try:
            stream_chat_request("warmup", short_prompt(0), max_tokens=16)
            w_ram1 = run_parallel_wave([
                {"req_id": f"ramf_{i}_t1", "messages": f_msgs[i], "max_tokens": 96, "start_delay_s": (i - 1) * 0.15}
                for i in range(1, 5)
            ])
            print_wave("F2a: Turn-1 4x18K with tiny 128 MiB RAM cache", w_ram1)
            w_ram2 = run_parallel_wave([
                {
                    "req_id": f"ramf_{i}_t2",
                    "messages": f_msgs[i] + [{"role": "assistant", "content": "Implemented parser."}, {"role": "user", "content": "Add unit tests in 15 lines."}],
                    "max_tokens": 128,
                    "start_delay_s": (i - 1) * 0.15,
                }
                for i in range(1, 5)
            ])
            print_wave("F2b: Turn-2 4x18K after RAM-cache eviction (forced re-prefill!)", w_ram2)
        finally:
            vram2 = mon.stop()
            stop_server(proc, lf)
        print(f"  VRAM peak: {vram2}")
        report["F2_ram_evict_48k_np4"] = {"vram": vram2, "turn1": w_ram1, "turn2": w_ram2}
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Config C: 128K unified, -np 2, T=1, Fixed MTP-2 (ncmoe=0)
    # ------------------------------------------------------------------
    if "C" in wanted:
        print("\n=== Config C: 128K Unified, -np 2, T=1 + Fixed MTP-2 ===")
        proc, lf = start_server(
            ["-c", "131072", "-np", "2", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "-ctkd", "q4_0", "-ctvd", "q4_0"],
            REPO_ROOT / "bench_results" / "ma_cfgC.log",
        )
        mon = VramMonitor(proc.pid)
        mon.start()
        try:
            stream_chat_request("warmup", short_prompt(0), max_tokens=16)

            w_1 = run_parallel_wave([{"req_id": "mtp_solo", "messages": short_prompt(0), "max_tokens": 256}])
            print_wave("C1: 1 stream (MTP-2 solo)", w_1)

            w_2 = run_parallel_wave([
                {"req_id": "mtp_s1", "messages": short_prompt(1), "max_tokens": 256},
                {"req_id": "mtp_s2", "messages": short_prompt(2), "max_tokens": 256},
            ])
            print_wave("C2: 2 simultaneous streams (MTP-2)", w_2)
        finally:
            vram = mon.stop()
            stop_server(proc, lf)
        print(f"  VRAM peak: {vram}")
        report["C_128k_np2_mtp2"] = {"vram": vram, "solo": w_1, "par2": w_2}
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Config D: 128K unified, -np 2, Looped-Qwen4 T=3 (ncmoe=0, no MTP) + -np 4 (-ncmoe 4)
    # ------------------------------------------------------------------
    if "D" in wanted:
        print("\n=== Config D: 128K Unified, -np 2, Looped-Qwen4 T=3 (100% GPU) ===")
        proc, lf = start_server(
            ["-c", "131072", "-np", "2", "--qwen4-loop", str(LOOP3_PATH)],
            REPO_ROOT / "bench_results" / "ma_cfgD.log",
        )
        mon = VramMonitor(proc.pid)
        mon.start()
        try:
            stream_chat_request("warmup", short_prompt(0), max_tokens=16)

            w_2 = run_parallel_wave([
                {"req_id": "loop_s1", "messages": short_prompt(0), "max_tokens": 256},
                {"req_id": "loop_s2", "messages": short_prompt(1), "max_tokens": 256},
            ])
            print_wave("D1: 2 simultaneous streams (Looped T=3, ncmoe=0)", w_2)
        finally:
            vram = mon.stop()
            stop_server(proc, lf)
        print(f"  VRAM peak: {vram}")

        print("\n=== Config D2: 128K Unified, -np 4, Looped-Qwen4 T=3 (-ncmoe 4, spill-safe) ===")
        proc, lf = start_server(
            ["-c", "131072", "-np", "4", "-ncmoe", "4", "--moe-cache-mib", "512", "--qwen4-loop", str(LOOP3_PATH)],
            REPO_ROOT / "bench_results" / "ma_cfgD2.log",
        )
        mon = VramMonitor(proc.pid)
        mon.start()
        try:
            stream_chat_request("warmup", short_prompt(0), max_tokens=16)

            w_4 = run_parallel_wave([
                {"req_id": "loop4_s1", "messages": short_prompt(0), "max_tokens": 256},
                {"req_id": "loop4_s2", "messages": short_prompt(1), "max_tokens": 256},
                {"req_id": "loop4_s3", "messages": short_prompt(2), "max_tokens": 256},
                {"req_id": "loop4_s4", "messages": short_prompt(3), "max_tokens": 256},
            ])
            print_wave("D2: 4 simultaneous streams (Looped T=3, ncmoe=4)", w_4)
        finally:
            vram4 = mon.stop()
            stop_server(proc, lf)
        print(f"  VRAM peak: {vram4}")
        report["D_128k_loop_t3"] = {"vram_np2": vram, "par2": w_2, "vram_np4": vram4, "par4": w_4}
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved full results -> {out_path}")


if __name__ == "__main__":
    main()
