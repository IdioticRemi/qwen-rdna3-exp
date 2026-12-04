#!/usr/bin/env python3
"""Parse GGML_VK_PERF_LOGGER=1 output into a ranked breakdown table."""
import re
import sys
from collections import defaultdict

LINE_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([0-9.]+)\s+us\s+=\s+([0-9.]+)\s+us(?:\s+\(([0-9.]+)\s+GFLOPS/s\))?")


def parse_file(path: str, top_n: int = 35):
    raw = open(path, "rb").read()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff") or b"\x00V\x00u\x00l\x00k\x00a\x00n" in raw[:4096]:
        text = raw.decode("utf-16", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")

    # Take the last Vulkan Timings block if multiple exist, or aggregate all
    blocks = text.split("Vulkan Timings:")
    if len(blocks) < 2:
        print("No 'Vulkan Timings:' blocks found in", path)
        return

    # Aggregate across all blocks or use the last non-empty block
    entries = defaultdict(lambda: [0, 0.0])  # [count, total_us]
    cat_entries = defaultdict(lambda: [0, 0.0])
    total_us = 0.0

    for blk in blocks[1:]:
        for line in blk.splitlines():
            m = LINE_RE.match(line.strip())
            if not m:
                continue
            name, cnt, avg_us, tot_us, _ = m.groups()
            cnt_i = int(cnt)
            tot_f = float(tot_us)
            entries[name][0] += cnt_i
            entries[name][1] += tot_f
            cat = name.split("(")[0].strip().split()[0]
            cat_entries[cat][0] += cnt_i
            cat_entries[cat][1] += tot_f
            total_us += tot_f

    if total_us <= 0:
        print("No timing entries parsed.")
        return

    print(f"=== Aggregated Vulkan GPU Time: {total_us/1000.0:.2f} ms across {len(blocks)-1} block(s) ===")
    print("\n--- By Category ---")
    print(f"{'Category':<30} {'Calls':>8} {'Total ms':>10} {'Avg us':>9} {'Share':>7}")
    for cat, (cnt, tus) in sorted(cat_entries.items(), key=lambda x: -x[1][1])[:20]:
        print(f"{cat:<30} {cnt:>8d} {tus/1000.0:>10.2f} {tus/cnt:>9.2f} {100.0*tus/total_us:>6.2f}%")

    print(f"\n--- Top {top_n} Exact Ops ---")
    print(f"{'Op / Shape':<68} {'Calls':>7} {'Total ms':>9} {'Avg us':>8} {'Share':>7}")
    for name, (cnt, tus) in sorted(entries.items(), key=lambda x: -x[1][1])[:top_n]:
        short = name if len(name) <= 67 else name[:64] + "..."
        print(f"{short:<68} {cnt:>7d} {tus/1000.0:>9.2f} {tus/cnt:>8.2f} {100.0*tus/total_us:>6.2f}%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: parse_vk_perf.py <logfile> [top_n]")
        sys.exit(1)
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 35
    parse_file(sys.argv[1], top_n)
