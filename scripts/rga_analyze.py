#!/usr/bin/env python3
"""Analyze GLSL (.comp) or SPIR-V (.spv) compute shaders for AMD RDNA 3 (gfx1100) using glslc + RGA.

Auto-resolves tools/rga/rga.exe, tools/VulkanSDK/Bin/{glslc,spirv-opt,spirv-val,spirv-dis}.exe,
and llama.cpp shader include/spv directories relative to the repo root.

Outputs VGPRs, SGPRs, LDS bytes, scratch/spills, exact RDNA 3 Wave32/Wave64 occupancy + register
cliff hints, and ISA instruction mix (v_wmma, ds_*, global/buffer loads & stores, v_fmac/v_dot,
VOPD dual-issue, barriers, waitcnt, scratch spills), plus --dump-isa, --livereg, and --diff.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VK_BIN = REPO_ROOT / "tools" / "VulkanSDK" / "Bin"
RGA_DIR = REPO_ROOT / "tools" / "rga"
DEFAULT_SHADER_INC = REPO_ROOT / "llama.cpp" / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders"
DEFAULT_SPV_DIR = REPO_ROOT / "llama.cpp" / "build" / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders.spv"


def make_clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env["DISABLE_VK_LAYER_VALVE_steam_overlay_1"] = "1"
    env["DISABLE_VK_LAYER_VALVE_steam_fossilize_1"] = "1"
    env["EOS_OVERLAY_DISABLE"] = "1"
    return env


def resolve_tool(local_path: Path, fallback_name: str) -> str:
    if local_path.exists():
        return str(local_path)
    found = shutil.which(fallback_name)
    if found:
        return found
    raise FileNotFoundError(f"Tool not found: {local_path} (and '{fallback_name}' not on PATH)")


def resolve_input_shader(shader_arg: str, build_dir: Path | None) -> Path:
    p = Path(shader_arg)
    if p.exists():
        return p.resolve()
    # Try relative to repo root
    p_repo = REPO_ROOT / shader_arg
    if p_repo.exists():
        return p_repo.resolve()
    # Try inside llama.cpp vulkan-shaders source dir
    p_src = DEFAULT_SHADER_INC / shader_arg
    if p_src.exists():
        return p_src.resolve()
    # Try inside built spv dir (with or without .spv suffix)
    spv_dir = (
        (build_dir / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders.spv")
        if build_dir
        else DEFAULT_SPV_DIR
    )
    for cand_name in (shader_arg, f"{shader_arg}.spv"):
        p_spv = spv_dir / cand_name
        if p_spv.exists():
            return p_spv.resolve()
    raise FileNotFoundError(
        f"Shader '{shader_arg}' not found as path, in {DEFAULT_SHADER_INC}, or in {spv_dir}."
    )


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=make_clean_env(),
    )


def parse_spec_constants(spv_path: Path, spirv_dis: str) -> list[dict[str, Any]]:
    """Extract specialization constants (SpecId, name, default) via spirv-dis."""
    p = run_cmd([spirv_dis, str(spv_path)])
    if p.returncode != 0:
        return []
    names: dict[str, str] = {}
    spec_ids: dict[str, int] = {}
    defaults: dict[str, str] = {}

    for line in p.stdout.splitlines():
        m = re.match(r'\s*OpName\s+(%\S+)\s+"([^"]+)"', line)
        if m:
            names[m.group(1)] = m.group(2)
            continue
        m = re.match(r"\s*OpDecorate\s+(%\S+)\s+SpecId\s+(\d+)", line)
        if m:
            spec_ids[m.group(1)] = int(m.group(2))
            continue
        m = re.match(r"\s*(%\S+)\s*=\s*OpSpecConstant(?:True|False)?\s+\S+(?:\s+(.+))?", line)
        if m:
            sym = m.group(1)
            if "OpSpecConstantTrue" in line:
                defaults[sym] = "1 (true)"
            elif "OpSpecConstantFalse" in line:
                defaults[sym] = "0 (false)"
            else:
                defaults[sym] = (m.group(2) or "").strip()

    result = []
    for sym, sid in sorted(spec_ids.items(), key=lambda kv: kv[1]):
        result.append(
            {
                "spec_id": sid,
                "symbol": sym,
                "name": names.get(sym, sym.lstrip("%")),
                "default": defaults.get(sym, "?"),
            }
        )
    return result


def apply_spec_constants(
    spv_in: Path,
    spv_out: Path,
    specs: list[str],
    spirv_dis: str,
    spirv_opt: str,
) -> dict[str, str]:
    """Set and freeze SPIR-V specialization constants by SpecId or GLSL name."""
    info = parse_spec_constants(spv_in, spirv_dis)
    name_to_id: dict[str, int] = {}
    id_to_name: dict[int, str] = {}
    for x in info:
        name_to_id[x["name"]] = x["spec_id"]
        sid = x["spec_id"]
        # Prefer human-readable GLSL identifier over numeric SSA IDs (e.g. BLOCK_SIZE over 634)
        if sid not in id_to_name or (id_to_name[sid].isdigit() and not x["name"].isdigit()):
            id_to_name[sid] = x["name"]

    pairs: list[str] = []
    applied: dict[str, str] = {}
    for raw in specs:
        if "=" not in raw and ":" not in raw:
            raise ValueError(f"Invalid --spec '{raw}': expected ID=VAL or NAME=VAL")
        sep = "=" if "=" in raw else ":"
        k, v = raw.split(sep, 1)
        k, v = k.strip(), v.strip()
        if k.isdigit():
            sid = int(k)
        elif k in name_to_id:
            sid = name_to_id[k]
        else:
            avail = ", ".join(f"{x['name']}({x['spec_id']})" for x in info) or "(none)"
            raise ValueError(f"Unknown specialization constant '{k}'. Available: {avail}")
        pairs.append(f"{sid}:{v}")
        applied[f"{id_to_name.get(sid, sid)}({sid})"] = v

    spec_arg = " ".join(pairs)
    p = run_cmd(
        [
            spirv_opt,
            f"--set-spec-const-default-value={spec_arg}",
            "--freeze-spec-const",
            str(spv_in),
            "-o",
            str(spv_out),
        ]
    )
    if p.returncode != 0:
        raise RuntimeError(f"spirv-opt failed setting spec constants ({spec_arg}):\n{p.stderr}\n{p.stdout}")
    return applied


def parse_amdpal_elf_notes(elf_path: Path) -> dict[str, Any]:
    """Parse exact compiled wavefront_size, wgp_mode, threadgroup_dimensions, VGPR/SGPR/LDS from AMDPAL ELF."""
    readobj = RGA_DIR / "utils" / "lc" / "opencl" / "bin" / "llvm-readobj.exe"
    if not readobj.exists() or not elf_path.exists():
        return {}
    p = run_cmd([str(readobj), "--elf-output-style=GNU", "--notes", str(elf_path)])
    if p.returncode != 0:
        return {}

    text = p.stdout
    meta: dict[str, Any] = {}
    for key, out_key in (
        (".wavefront_size", "wavefront_size"),
        (".vgpr_count", "vgprs"),
        (".vgpr_limit", "vgpr_limit"),
        (".sgpr_count", "sgprs"),
        (".sgpr_limit", "sgpr_limit"),
        (".lds_size", "lds_bytes"),
        (".scratch_memory_size", "scratch_bytes"),
    ):
        m = re.search(rf"{re.escape(key)}:\s*(\d+)", text)
        if m:
            meta[out_key] = int(m.group(1))
    m_wgp = re.search(r"\.wgp_mode:\s*(true|false)", text)
    if m_wgp:
        meta["wgp_mode"] = m_wgp.group(1) == "true"
    m_tg = re.search(
        r"\.threadgroup_dimensions:\s*\n\s*-\s*(\d+)\s*\n\s*-\s*(\d+)\s*\n\s*-\s*(\d+)",
        text,
    )
    if m_tg:
        dims = [int(m_tg.group(1)), int(m_tg.group(2)), int(m_tg.group(3))]
        meta["threadgroup_dimensions"] = dims
        meta["threads_per_workgroup"] = dims[0] * dims[1] * dims[2]
    return meta


def parse_rga_csv(csv_path: Path) -> dict[str, Any]:
    if not csv_path.exists():
        return {}
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    r = rows[0]

    def gi(k: str, default: int = 0) -> int:
        v = (r.get(k) or "").strip()
        try:
            return int(v)
        except ValueError:
            return default

    return {
        "device": (r.get("DEVICE") or "").strip(),
        "scratch_bytes": gi("SCRATCH_MEM"),
        "threads_per_workgroup": gi("THREADS_PER_WORKGROUP"),
        "wavefront_size": gi("WAVEFRONT_SIZE"),
        "available_lds_bytes": gi("AVAILABLE_LDS_BYTES", 65536),
        "lds_bytes": gi("USED_LDS_BYTES"),
        "available_sgprs": gi("AVAILABLE_SGPRs", 106),
        "sgprs": gi("USED_SGPRs"),
        "sgpr_spills": gi("SGPR_SPILLS"),
        "available_vgprs": gi("AVAILABLE_VGPRs", 256),
        "vgprs": gi("USED_VGPRs"),
        "vgpr_spills": gi("VGPR_SPILLS"),
        "isa_bytes": gi("ISA_SIZE"),
    }


def compute_gfx1100_occupancy(
    vgprs: int,
    lds_bytes: int,
    compiled_wave_size: int,
    wg_size: int | None,
) -> dict[str, Any]:
    """Compute exact RDNA 3 (gfx1100) occupancy limits from VGPR and LDS usage.

    gfx1100 hardware:
      - 1,536 VGPRs per SIMD32 (2 SIMDs per CU, 4 per WGP), max 16 waves/SIMD.
      - Wave32 allocation granule: 24 VGPRs -> waves = min(16, 1536 // ceil_24(vgprs)).
      - Wave64 allocation granule: 12 VGPRs (x2 physical 32-lane slots = 24 phys VGPRs/granule)
        -> waves = min(16, 1536 // (ceil_12(vgprs) * 2)).
      - Hardware LDS: 64 KiB per CU (512 B allocation granule); Vulkan LLPC cap: 32 KiB/WG.
    """
    max_waves = 16
    vgpr_pool = 1536

    # Wave32 VGPR occupancy
    alloc_w32 = max(24, math.ceil(max(vgprs, 1) / 24) * 24)
    w32_vgpr_waves = min(max_waves, vgpr_pool // alloc_w32)
    w32_pct = round(100.0 * w32_vgpr_waves / max_waves, 1)

    # Next Wave32 VGPR cliff hint
    w32_cliff_hint = None
    if w32_vgpr_waves < max_waves:
        # Find highest VGPR count that gives strictly more waves/SIMD
        target_waves = w32_vgpr_waves + 1
        while target_waves <= max_waves:
            max_alloc = (vgpr_pool // target_waves // 24) * 24
            if max_alloc > 0 and min(max_waves, vgpr_pool // max_alloc) >= target_waves:
                delta = vgprs - max_alloc
                actual_next = min(max_waves, vgpr_pool // max_alloc)
                w32_cliff_hint = (
                    f"Cut {delta} VGPR(s) ({vgprs} -> {max_alloc}) for "
                    f"{actual_next}/{max_waves} waves/SIMD ({100.0*actual_next/max_waves:.1f}%)"
                )
                break
            target_waves += 1

    # Wave64 VGPR occupancy
    alloc_w64_phys = max(24, math.ceil(max(vgprs, 1) / 12) * 24)
    w64_vgpr_waves = min(max_waves, vgpr_pool // alloc_w64_phys)
    w64_pct = round(100.0 * w64_vgpr_waves / max_waves, 1)

    # LDS occupancy (when WG size is known)
    lds_wg_per_cu: int | None = None
    lds_waves_per_simd: float | None = None
    lds_vulkan_warning = lds_bytes > 32768
    if lds_bytes > 0:
        lds_alloc = math.ceil(lds_bytes / 512) * 512
        lds_wg_per_cu = 65536 // lds_alloc if lds_alloc <= 65536 else 0
        if wg_size and wg_size > 0:
            ws = compiled_wave_size if compiled_wave_size in (32, 64) else 32
            waves_per_wg = math.ceil(wg_size / ws)
            # 2 SIMDs per CU
            lds_waves_per_simd = round((lds_wg_per_cu * waves_per_wg) / 2.0, 2)

    active_vgpr_waves = w64_vgpr_waves if compiled_wave_size == 64 else w32_vgpr_waves
    effective_waves = (
        min(float(active_vgpr_waves), lds_waves_per_simd)
        if lds_waves_per_simd is not None
        else float(active_vgpr_waves)
    )
    limiter = "VGPR"
    if lds_waves_per_simd is not None and lds_waves_per_simd < active_vgpr_waves:
        limiter = "LDS"
    elif active_vgpr_waves == max_waves:
        limiter = "MAX (hardware wave cap)"

    return {
        "compiled_wave_size": compiled_wave_size,
        "wave32_vgpr_alloc": alloc_w32,
        "wave32_waves_per_simd": w32_vgpr_waves,
        "wave32_occupancy_pct": w32_pct,
        "wave32_cliff_hint": w32_cliff_hint,
        "wave64_waves_per_simd": w64_vgpr_waves,
        "wave64_occupancy_pct": w64_pct,
        "lds_wg_per_cu": lds_wg_per_cu,
        "lds_waves_per_simd": lds_waves_per_simd,
        "lds_exceeds_vk_32k_cap": lds_vulkan_warning,
        "effective_waves_per_simd": effective_waves,
        "effective_occupancy_pct": round(100.0 * effective_waves / max_waves, 1),
        "primary_limiter": limiter,
    }


def classify_opcode(op: str) -> str:
    o = op.lower()
    if o.startswith("v_wmma"):
        return "wmma"
    if o.startswith(("scratch_load", "scratch_store")):
        return "scratch"
    if o.startswith(("global_load", "buffer_load", "flat_load", "tbuffer_load", "image_load")):
        return "vmem_load"
    if o.startswith(
        ("global_store", "buffer_store", "flat_store", "tbuffer_store", "image_store", "global_atomic", "buffer_atomic")
    ):
        return "vmem_store"
    if o.startswith(("ds_load", "ds_read")):
        return "lds_load"
    if o.startswith(("ds_store", "ds_write")):
        return "lds_store"
    if o.startswith("ds_"):
        return "lds_other"
    if o.startswith(("s_load", "s_buffer_load")):
        return "smem_load"
    if o.startswith("s_barrier"):
        return "barriers"
    if o.startswith("s_waitcnt"):
        return "waitcnt"
    if o == "s_delay_alu":
        return "delay_alu"
    if o.startswith(("s_cbranch", "s_branch", "s_setpc", "s_swappc")):
        return "branches"
    if o.startswith(
        (
            "v_fmac",
            "v_fma_",
            "v_fmaak",
            "v_fmamk",
            "v_dot",
            "v_mad",
            "v_dual_fmac",
            "v_dual_fma",
            "v_dual_dot",
            "v_pk_fma",
        )
    ):
        return "valu_fma_dot"
    if o.startswith("v_"):
        return "valu_other"
    if o.startswith("s_"):
        return "salu"
    return "other"


def analyze_isa(isa_text: str) -> dict[str, Any]:
    counts: dict[str, int] = {
        "total_insts": 0,
        "vopd_dual_pairs": 0,
        "wmma": 0,
        "valu_fma_dot": 0,
        "valu_other": 0,
        "salu": 0,
        "smem_load": 0,
        "lds_load": 0,
        "lds_store": 0,
        "lds_other": 0,
        "vmem_load": 0,
        "vmem_store": 0,
        "scratch": 0,
        "barriers": 0,
        "waitcnt": 0,
        "branches": 0,
        "delay_alu": 0,
        "other": 0,
    }
    wmma_ops: dict[str, int] = {}

    for line in isa_text.splitlines():
        # Match disassembled instruction lines (tab-indented with // address: encoding)
        if not line.startswith("\t"):
            continue
        code = line.split("//", 1)[0].strip()
        if not code or code.endswith(":"):
            continue
        # Handle RDNA 3 VOPD dual-issue: "v_dual_op1 ... :: v_dual_op2 ..."
        parts = [p.strip() for p in code.split("::")]
        if len(parts) == 2:
            counts["vopd_dual_pairs"] += 1
        for part in parts:
            tok = part.split(None, 1)[0]
            if not tok or not re.match(r"^[a-z][a-z0-9_]*$", tok):
                continue
            cat = classify_opcode(tok)
            counts[cat] += 1
            counts["total_insts"] += 1
            if cat == "wmma":
                wmma_ops[tok] = wmma_ops.get(tok, 0) + 1

    counts["lds_total"] = counts["lds_load"] + counts["lds_store"] + counts["lds_other"]
    counts["vmem_total"] = counts["vmem_load"] + counts["vmem_store"]
    counts["wmma_opcodes"] = wmma_ops
    return counts


def parse_livereg(livereg_path: Path) -> dict[str, Any]:
    if not livereg_path.exists():
        return {}
    max_live = 0
    peaks: list[dict[str, Any]] = []
    for line in livereg_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^\s*(\d+)\s*\|\s*(\d+)\s*\|[^|]*\|\s*(.+?)\s*$", line)
        if not m:
            continue
        ln, rn, inst = int(m.group(1)), int(m.group(2)), m.group(3)
        if rn > max_live:
            max_live = rn
            peaks = [{"line": ln, "live_vgprs": rn, "inst": inst}]
        elif rn == max_live and len(peaks) < 3:
            peaks.append({"line": ln, "live_vgprs": rn, "inst": inst})
    return {"max_live_vgprs": max_live, "peak_lines": peaks}


def print_report(res: dict[str, Any], baseline: dict[str, Any] | None = None) -> None:
    st = res["stats"]
    occ = res["occupancy"]
    mix = res["isa_mix"]

    print(f"=== RGA RDNA 3 Analysis ({res['asic']} / {res['mode']}) ===")
    print(f"Shader: {res['input']}")
    if res.get("defines"):
        print(f"Defines: {' '.join('-D' + d for d in res['defines'])}")
    if res.get("spec_constants_applied"):
        spec_s = ", ".join(f"{k}={v}" for k, v in res["spec_constants_applied"].items())
        print(f"Spec constants frozen: {spec_s}")

    print("\n[Resources & Occupancy]")
    wg_str = (
        f"{st['threadgroup_dimensions']} ({st['threads_per_workgroup']} threads)"
        if st.get("threadgroup_dimensions")
        else (f"{st['threads_per_workgroup']} threads" if st.get("threads_per_workgroup") else "dynamic/spec")
    )
    print(
        f"  VGPRs: {st['vgprs']}/{st['available_vgprs']} (spills={st['vgpr_spills']}) | "
        f"SGPRs: {st['sgprs']}/{st['available_sgprs']} (spills={st['sgpr_spills']}) | "
        f"Scratch: {st['scratch_bytes']} B"
    )
    print(
        f"  LDS: {st['lds_bytes']} B (hw CU cap 65536 B; Vulkan WG cap 32768 B) | "
        f"ISA size: {st['isa_bytes']} B | WG: {wg_str}"
    )
    w_tag = f"Wave{occ['compiled_wave_size']}" if occ["compiled_wave_size"] else "Wave?"
    print(
        f"  Compiled wave mode: {w_tag} (WGP={st.get('wgp_mode', '?')}) | "
        f"Wave32 VGPR occupancy: {occ['wave32_waves_per_simd']}/16 waves/SIMD ({occ['wave32_occupancy_pct']}%, alloc={occ['wave32_vgpr_alloc']})"
    )
    if occ["compiled_wave_size"] == 64:
        print(
            f"  Wave64 VGPR occupancy: {occ['wave64_waves_per_simd']}/16 waves/SIMD ({occ['wave64_occupancy_pct']}%)"
        )
    if occ["lds_waves_per_simd"] is not None:
        print(
            f"  LDS occupancy: {occ['lds_wg_per_cu']} WG/CU ({occ['lds_waves_per_simd']} waves/SIMD) -> "
            f"Effective: {occ['effective_waves_per_simd']}/16 ({occ['effective_occupancy_pct']}%, limiter={occ['primary_limiter']})"
        )
    if occ["lds_exceeds_vk_32k_cap"]:
        print("  WARNING: LDS exceeds 32,768 B Vulkan LLPC maxComputeSharedMemorySize!")
    if st.get("threads_per_workgroup") == 1 and res.get("has_spec_constants") and not res.get("spec_constants_applied"):
        print(
            "  WARNING: Compiled with WG=[1, 1, 1] (unspecialized local_size_x_id=0); "
            "LLPC likely dead-code-eliminated the inner loop! Re-run with --spec 0=32 (or 0=64) and --list-spec."
        )
    if st["scratch_bytes"] > 0 or st["vgpr_spills"] > 0 or mix["scratch"] > 0:
        print(
            f"  WARNING: REGISTER SPILLS DETECTED! scratch={st['scratch_bytes']} B, "
            f"vgpr_spills={st['vgpr_spills']}, scratch_insts={mix['scratch']}"
        )
    if occ.get("wave32_cliff_hint"):
        print(f"  Cliff hint (Wave32): {occ['wave32_cliff_hint']}")

    print("\n[ISA Instruction Mix]")
    tot = max(mix["total_insts"], 1)

    def pct(n: int) -> str:
        return f"{100.0 * n / tot:4.1f}%"

    print(
        f"  Total ops: {mix['total_insts']} (VOPD dual-issue pairs: {mix['vopd_dual_pairs']}) | "
        f"WMMA: {mix['wmma']} ({pct(mix['wmma'])}) | "
        f"VALU FMA/dot: {mix['valu_fma_dot']} ({pct(mix['valu_fma_dot'])}) | "
        f"VALU other: {mix['valu_other']} ({pct(mix['valu_other'])})"
    )
    print(
        f"  VMEM: {mix['vmem_total']} (load={mix['vmem_load']}, store={mix['vmem_store']}) | "
        f"SMEM load: {mix['smem_load']} | "
        f"LDS: {mix['lds_total']} (load={mix['lds_load']}, store={mix['lds_store']}, other={mix['lds_other']})"
    )
    print(
        f"  SALU: {mix['salu']} | Barriers: {mix['barriers']} | Waitcnt: {mix['waitcnt']} | "
        f"Branches: {mix['branches']} | delay_alu: {mix['delay_alu']} | Scratch: {mix['scratch']}"
    )
    if mix["wmma_opcodes"]:
        wops = ", ".join(f"{k}={v}" for k, v in sorted(mix["wmma_opcodes"].items()))
        print(f"  WMMA opcodes: {wops}")

    if res.get("livereg"):
        lr = res["livereg"]
        print(f"\n[Live VGPR Peak] max_live={lr.get('max_live_vgprs')}")
        for pk in lr.get("peak_lines", []):
            print(f"  ISA line {pk['line']}: {pk['live_vgprs']} live VGPRs  |  {pk['inst']}")

    if baseline is not None:
        print(f"\n[Diff vs Baseline: {baseline.get('input', '<baseline>')}]")
        bst = baseline["stats"]
        bocc = baseline["occupancy"]
        bmix = baseline["isa_mix"]
        rows = [
            ("VGPRs", bst["vgprs"], st["vgprs"], True),
            ("SGPRs", bst["sgprs"], st["sgprs"], True),
            ("LDS bytes", bst["lds_bytes"], st["lds_bytes"], True),
            ("Scratch bytes", bst["scratch_bytes"], st["scratch_bytes"], True),
            ("VGPR spills", bst["vgpr_spills"], st["vgpr_spills"], True),
            ("Wave32 waves/SIMD", bocc["wave32_waves_per_simd"], occ["wave32_waves_per_simd"], False),
            ("ISA bytes", bst["isa_bytes"], st["isa_bytes"], True),
            ("Total insts", bmix["total_insts"], mix["total_insts"], True),
            ("VOPD dual pairs", bmix["vopd_dual_pairs"], mix["vopd_dual_pairs"], False),
            ("WMMA", bmix["wmma"], mix["wmma"], None),
            ("VALU FMA/dot", bmix["valu_fma_dot"], mix["valu_fma_dot"], None),
            ("VMEM load", bmix["vmem_load"], mix["vmem_load"], True),
            ("LDS total", bmix["lds_total"], mix["lds_total"], True),
            ("Barriers", bmix["barriers"], mix["barriers"], True),
            ("Waitcnt", bmix["waitcnt"], mix["waitcnt"], True),
            ("Scratch insts", bmix["scratch"], mix["scratch"], True),
        ]
        print(f"  {'Metric':<20} {'Baseline':>10} {'Current':>10} {'Delta':>10} {'Status':>10}")
        for label, old, new, lower_better in rows:
            d = new - old
            d_str = f"{d:+d}" if isinstance(d, int) else f"{d:+.1f}"
            if d == 0:
                status = "="
            elif lower_better is None:
                status = "changed"
            elif (d < 0 and lower_better) or (d > 0 and not lower_better):
                status = "BETTER"
            else:
                status = "WORSE"
            print(f"  {label:<20} {old:>10} {new:>10} {d_str:>10} {status:>10}")


def analyze_shader(
    shader_arg: str,
    defines: list[str] | None = None,
    includes: list[str] | None = None,
    specs: list[str] | None = None,
    asic: str = "gfx1100",
    mode: str = "vk-spv-offline",
    target_env: str | None = None,
    no_opt: bool = False,
    validate: bool = False,
    livereg: bool = False,
    wg_size: int | None = None,
    build_dir: Path | None = None,
    list_spec: bool = False,
) -> tuple[dict[str, Any], str]:
    rga_exe = resolve_tool(RGA_DIR / "rga.exe", "rga")
    glslc_exe = resolve_tool(VK_BIN / "glslc.exe", "glslc")
    spirv_opt_exe = resolve_tool(VK_BIN / "spirv-opt.exe", "spirv-opt")
    spirv_dis_exe = resolve_tool(VK_BIN / "spirv-dis.exe", "spirv-dis")
    spirv_val_exe = resolve_tool(VK_BIN / "spirv-val.exe", "spirv-val")

    shader_path = resolve_input_shader(shader_arg, build_dir)
    defines = defines or []
    includes = includes or []
    specs = specs or []

    with tempfile.TemporaryDirectory(prefix="rga_analyze_") as tmp:
        tmp_dir = Path(tmp)
        if shader_path.suffix.lower() == ".spv":
            spv_path = shader_path
            compiled_via_glslc = False
        else:
            spv_path = tmp_dir / (shader_path.stem + ".spv")
            name_lower = shader_path.name.lower()
            env_flag = target_env or (
                "vulkan1.3" if ("_cm2" in name_lower or "gated_delta_net" in name_lower) else "vulkan1.2"
            )
            cmd = [glslc_exe, "-fshader-stage=compute", f"--target-env={env_flag}"]
            # Match llama.cpp vulkan-shaders-gen.cpp -O heuristics
            skip_opt = no_opt or any(
                k in name_lower for k in ("_cm1", "_cm2", "bf16", "rope", "_dot2")
            ) or any("COOPMAT" in d for d in defines)
            if not skip_opt:
                cmd.append("-O")
            inc_dirs = [shader_path.parent]
            if DEFAULT_SHADER_INC.exists() and DEFAULT_SHADER_INC not in inc_dirs:
                inc_dirs.append(DEFAULT_SHADER_INC)
            for inc in includes:
                inc_dirs.append(Path(inc).resolve())
            for d in inc_dirs:
                cmd.extend(["-I", str(d)])
            for macro in defines:
                cmd.append(f"-D{macro}")
            cmd.extend([str(shader_path), "-o", str(spv_path)])
            p = run_cmd(cmd)
            if p.returncode != 0:
                raise RuntimeError(f"glslc failed (rc={p.returncode}):\n{' '.join(cmd)}\n{p.stderr}\n{p.stdout}")
            compiled_via_glslc = True

        spec_list = parse_spec_constants(spv_path, spirv_dis_exe)
        if list_spec:
            return {"input": str(shader_path), "spec_constants": spec_list}, ""

        if validate:
            pv = run_cmd([spirv_val_exe, str(spv_path)])
            if pv.returncode != 0:
                raise RuntimeError(f"spirv-val failed:\n{pv.stderr}\n{pv.stdout}")

        spec_applied: dict[str, str] = {}
        rga_spv = spv_path
        if specs:
            frozen_spv = tmp_dir / "frozen.spv"
            spec_applied = apply_spec_constants(spv_path, frozen_spv, specs, spirv_dis_exe, spirv_opt_exe)
            rga_spv = frozen_spv

        isa_out = tmp_dir / "out.isa"
        csv_out = tmp_dir / "stats.csv"
        elf_out = tmp_dir / "out.elf"
        lr_out = tmp_dir / "livereg.txt"

        rga_cmd = [
            rga_exe,
            "-s",
            mode,
            "-c",
            asic,
            "--comp",
            str(rga_spv),
            "--isa",
            str(isa_out),
            "-a",
            str(csv_out),
            "-b",
            str(elf_out),
        ]
        if livereg:
            rga_cmd.extend(["--livereg", str(lr_out)])

        pr = run_cmd(rga_cmd)
        # RGA prepends "<asic>_" and inserts "_comp" before extension
        isa_files = sorted(tmp_dir.glob("*.isa"))
        csv_files = sorted(tmp_dir.glob("*.csv"))
        elf_files = sorted(tmp_dir.glob("*.elf"))
        lr_files = sorted(tmp_dir.glob("*livereg*.txt"))

        if pr.returncode != 0 or not isa_files or not csv_files:
            hint = ""
            spec_list = parse_spec_constants(spv_path, spirv_dis_exe)
            if spec_list and not specs:
                s_names = ", ".join(f"{x['name']}({x['spec_id']})={x['default']}" for x in spec_list[:10])
                hint = (
                    f"\nHint: This shader uses specialization constants ({s_names}). "
                    "Try passing --spec NAME=VAL (e.g. --spec BLOCK_SIZE=128 --spec BM=64 --spec BN=64 --spec BK=32 ...) "
                    "or run with --list-spec first."
                )
            tail_out = (pr.stderr + "\n" + pr.stdout)[-1500:]
            raise RuntimeError(f"RGA failed (rc={pr.returncode}):\n{tail_out}{hint}")

        csv_stats = parse_rga_csv(csv_files[0])
        elf_meta = parse_amdpal_elf_notes(elf_files[0]) if elf_files else {}
        isa_text = isa_files[0].read_text(encoding="utf-8", errors="replace")
        isa_mix = analyze_isa(isa_text)
        lr_info = parse_livereg(lr_files[0]) if (livereg and lr_files) else None

        # Merge authoritative AMDPAL ELF notes over CSV zeroes (e.g. wavefront_size, threadgroup_dimensions)
        merged_stats = dict(csv_stats)
        if elf_meta.get("wavefront_size"):
            merged_stats["wavefront_size"] = elf_meta["wavefront_size"]
        if elf_meta.get("threadgroup_dimensions"):
            merged_stats["threadgroup_dimensions"] = elf_meta["threadgroup_dimensions"]
            merged_stats["threads_per_workgroup"] = elf_meta["threads_per_workgroup"]
        if "wgp_mode" in elf_meta:
            merged_stats["wgp_mode"] = elf_meta["wgp_mode"]
        if wg_size:
            merged_stats["threads_per_workgroup"] = wg_size

        eff_wg = wg_size or merged_stats.get("threads_per_workgroup") or None
        occ = compute_gfx1100_occupancy(
            vgprs=merged_stats["vgprs"],
            lds_bytes=merged_stats["lds_bytes"],
            compiled_wave_size=merged_stats.get("wavefront_size") or 32,
            wg_size=eff_wg,
        )

        result: dict[str, Any] = {
            "input": str(shader_path),
            "compiled_via_glslc": compiled_via_glslc,
            "asic": asic,
            "mode": mode,
            "defines": defines,
            "has_spec_constants": bool(spec_list),
            "spec_constants_applied": spec_applied,
            "stats": merged_stats,
            "occupancy": occ,
            "isa_mix": isa_mix,
        }
        if lr_info:
            result["livereg"] = lr_info
        return result, isa_text


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compile & analyze GLSL (.comp) or SPIR-V (.spv) shaders for AMD RDNA 3 (gfx1100) via RGA."
    )
    ap.add_argument("shader", help="Path to .comp/.spv shader, or variant name in llama.cpp build spv dir")
    ap.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for glslc (repeatable)")
    ap.add_argument("-I", "--include", action="append", default=[], help="Extra include dir for glslc (repeatable)")
    ap.add_argument(
        "--spec",
        action="append",
        default=[],
        help="Set & freeze SPIR-V specialization constant (ID=VAL or NAME=VAL, repeatable)",
    )
    ap.add_argument("--list-spec", action="store_true", help="List SPIR-V specialization constants and exit")
    ap.add_argument("--asic", default="gfx1100", help="Target AMD ASIC codename (default: gfx1100)")
    ap.add_argument("--mode", default="vk-spv-offline", choices=["vk-spv-offline", "vulkan"], help="RGA mode")
    ap.add_argument("--target-env", default=None, help="glslc --target-env override (e.g. vulkan1.2, vulkan1.3)")
    ap.add_argument("--no-opt", action="store_true", help="Disable glslc -O optimization")
    ap.add_argument("--validate", action="store_true", help="Run spirv-val before RGA")
    ap.add_argument("--livereg", action="store_true", help="Run RGA live-VGPR analysis and show peak pressure lines")
    ap.add_argument("--wg-size", type=int, default=None, help="Workgroup thread count for LDS occupancy calculation")
    ap.add_argument("--build-dir", default=None, help="llama.cpp build dir for resolving bare SPV variant names")
    ap.add_argument("--dump-isa", nargs="?", const=-1, type=int, default=None, help="Print ISA lines (optional max lines)")
    ap.add_argument("--isa-out", default=None, help="Write full ISA disassembly to file")
    ap.add_argument("--json", action="store_true", help="Print structured JSON summary")
    ap.add_argument("--json-out", default=None, help="Save JSON summary (usable as --diff baseline)")
    ap.add_argument("--diff", default=None, help="Compare against a baseline JSON from --json-out")
    args = ap.parse_args()

    try:
        res, isa_text = analyze_shader(
            shader_arg=args.shader,
            defines=args.define,
            includes=args.include,
            specs=args.spec,
            asic=args.asic,
            mode=args.mode,
            target_env=args.target_env,
            no_opt=args.no_opt,
            validate=args.validate,
            livereg=args.livereg,
            wg_size=args.wg_size,
            build_dir=Path(args.build_dir).resolve() if args.build_dir else None,
            list_spec=args.list_spec,
        )
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if args.list_spec:
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Specialization constants in {res['input']}:")
            if not res["spec_constants"]:
                print("  (none)")
            for sc in res["spec_constants"]:
                print(f"  SpecId {sc['spec_id']:>2}: {sc['name']:<28} default={sc['default']}")
        return 0

    if args.isa_out:
        p = Path(args.isa_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(isa_text, encoding="utf-8")

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    baseline = None
    if args.diff:
        baseline = json.loads(Path(args.diff).read_text(encoding="utf-8"))

    if args.json:
        out = {"current": res, "baseline": baseline} if baseline else res
        print(json.dumps(out, indent=2))
    else:
        print_report(res, baseline)
        if args.dump_isa is not None:
            print("\n=== ISA Disassembly ===")
            lines = isa_text.splitlines()
            if args.dump_isa > 0 and len(lines) > args.dump_isa:
                print("\n".join(lines[: args.dump_isa]))
                print(f"... ({len(lines) - args.dump_isa} more lines; use --dump-isa or --isa-out for full dump)")
            else:
                print(isa_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
