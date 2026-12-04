#!/usr/bin/env python3
"""Query authoritative Vulkan hardware capabilities for AMD RDNA 3 (gfx1100) via vulkaninfo + live Vulkan API.

Auto-resolves tools/VulkanSDK/Bin/vulkaninfoSDK.exe relative to the repo root, disables
third-party overlay layers, and prints a compact hardware spec card (or --json) so agents
never hallucinate RDNA 3 Vulkan limits.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VK_BIN = REPO_ROOT / "tools" / "VulkanSDK" / "Bin"

COOPMAT_COMPONENT_TYPES = {
    0: "f16",
    1: "f32",
    2: "f64",
    3: "s8",
    4: "s16",
    5: "s32",
    6: "s64",
    7: "u8",
    8: "u16",
    9: "u32",
    10: "u64",
    1000141000: "bf16",
    1000491002: "f8_e4m3",
    1000491003: "f8_e5m2",
}

COOPMAT_SCOPES = {
    1: "Device",
    2: "Workgroup",
    3: "Subgroup",
    5: "QueueFamily",
}

KEY_EXTENSIONS = [
    "VK_KHR_cooperative_matrix",
    "VK_EXT_cooperative_matrix_maintenance1",
    "VK_NV_cooperative_matrix2",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_16bit_storage",
    "VK_KHR_8bit_storage",
    "VK_KHR_shader_integer_dot_product",
    "VK_KHR_shader_bfloat16",
    "VK_EXT_subgroup_size_control",
    "VK_KHR_push_descriptor",
    "VK_KHR_buffer_device_address",
    "VK_KHR_vulkan_memory_model",
    "VK_KHR_shader_subgroup_rotate",
    "VK_KHR_maintenance4",
    "VK_KHR_maintenance5",
    "VK_EXT_memory_budget",
    "VK_VALVE_mixed_float_dot_product",
]

# Authoritative RDNA 3 (gfx1100 / Navi 31 / RX 7900 XTX) hardware architectural constants
GFX1100_ARCH_REF = {
    "isa": "gfx1100 (RDNA 3 / Navi 31)",
    "compute_units": 96,
    "wgps": 48,
    "simd32_per_cu": 2,
    "total_simd32": 192,
    "vgpr_pool_per_simd": 1536,
    "max_vgprs_per_thread": 256,
    "vgpr_granule_wave32": 24,
    "vgpr_granule_wave64": 12,
    "max_waves_per_simd": 16,
    "max_sgprs_per_wave": 106,
    "hw_lds_per_cu_bytes": 65536,
    "hw_lds_per_wgp_bytes": 131072,
    "lds_banks": 32,
    "lds_bank_width_bytes": 4,
    "l0_cache_per_cu_kib": 32,
    "l1_cache_per_sa_kib": 256,
    "l2_cache_mib": 6,
    "infinity_cache_l3_mib": 96,
    "vram_bus_bits": 384,
    "vram_peak_bw_gbs": 960,
    "vopd_dual_issue": "Wave32 only (2x FP32 VALU per cycle per SIMD32)",
    "wmma_peak_fp16_ops_per_cu_clk": 256,
}


def make_clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env["DISABLE_VK_LAYER_VALVE_steam_overlay_1"] = "1"
    env["DISABLE_VK_LAYER_VALVE_steam_fossilize_1"] = "1"
    env["EOS_OVERLAY_DISABLE"] = "1"
    return env


def find_vulkaninfo() -> str:
    candidates = [
        VK_BIN / "vulkaninfoSDK.exe",
        VK_BIN / "vulkaninfo.exe",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    for name in ("vulkaninfoSDK", "vulkaninfo"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError(
        f"Could not find vulkaninfoSDK.exe in {VK_BIN} or on PATH."
    )


def parse_int(val: str) -> int | None:
    s = val.strip().split()[0]
    try:
        return int(s, 0)
    except ValueError:
        return None


def parse_bool(val: str) -> bool | None:
    s = val.strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return None


def split_gpu_blocks(text: str) -> list[tuple[int, str]]:
    """Split vulkaninfo full output into per-GPU text blocks (starting at GPU0:, GPU1:, ...)."""
    # Find the detailed 'Presentable Surfaces' or 'Device Properties and Extensions' section
    idx = text.find("Device Properties and Extensions:")
    body = text[idx:] if idx != -1 else text
    matches = list(re.finditer(r"(?m)^GPU(\d+):\s*$", body))
    if not matches:
        return [(0, body)]
    blocks: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        blocks.append((int(m.group(1)), body[start:end]))
    return blocks


def extract_section(block: str, header: str) -> str:
    m = re.search(rf"(?m)^{re.escape(header)}:\s*\n[-=]+\s*\n", block)
    if not m:
        return ""
    rest = block[m.end():]
    # Section ends at next non-indented header line followed by --- or ===
    end_m = re.search(r"(?m)^[A-Za-z0-9_ ]+:.*\n[-=]{3,}\s*$", rest)
    return rest[: end_m.start()] if end_m else rest


def parse_kv(section: str, key: str) -> str | None:
    m = re.search(rf"(?m)^\s*{re.escape(key)}\s*=\s*(.+?)\s*$", section)
    return m.group(1).strip() if m else None


def parse_list_after(section: str, key: str) -> list[str]:
    m = re.search(rf"(?m)^(\s*){re.escape(key)}:\s*count\s*=\s*(\d+)\s*$", section)
    if not m:
        return []
    base_indent = len(m.group(1).expandtabs(4))
    count = int(m.group(2))
    items: list[str] = []
    for line in section[m.end():].splitlines():
        if not line.strip():
            continue
        indent = len(line.expandtabs(4)) - len(line.expandtabs(4).lstrip())
        if indent <= base_indent:
            break
        items.append(line.strip())
        if len(items) >= count:
            break
    return items


def parse_extensions(block: str) -> dict[str, int]:
    m = re.search(r"(?m)^Device Extensions:\s*count\s*=\s*\d+\s*\n", block)
    if not m:
        return {}
    exts: dict[str, int] = {}
    for line in block[m.end():].splitlines():
        if not line.strip():
            if exts:
                break
            continue
        em = re.match(r"^\s+(VK_\w+)\s*:\s*extension revision\s*(\d+)", line)
        if em:
            exts[em.group(1)] = int(em.group(2))
        elif exts:
            break
    return exts


def parse_memory(block: str) -> dict[str, Any]:
    sec = extract_section(block, "VkPhysicalDeviceMemoryProperties")
    heaps: list[dict[str, Any]] = []
    types: list[dict[str, Any]] = []

    for hm in re.finditer(
        r"(?ms)^\s*memoryHeaps\[(\d+)\]:\s*\n(.*?)(?=^\s*memoryHeaps\[|^\s*memoryTypes:|\Z)",
        sec,
    ):
        idx = int(hm.group(1))
        body = hm.group(2)
        size_m = re.search(r"size\s*=\s*(\d+)", body)
        budget_m = re.search(r"budget\s*=\s*(\d+)", body)
        usage_m = re.search(r"usage\s*=\s*(\d+)", body)
        flags = re.findall(r"MEMORY_HEAP_\w+", body)
        size_b = int(size_m.group(1)) if size_m else 0
        budget_b = int(budget_m.group(1)) if budget_m else None
        usage_b = int(usage_m.group(1)) if usage_m else None
        heaps.append(
            {
                "index": idx,
                "size_bytes": size_b,
                "size_gib": round(size_b / (1024**3), 2),
                "budget_gib": round(budget_b / (1024**3), 2) if budget_b is not None else None,
                "usage_mib": round(usage_b / (1024**2), 2) if usage_b is not None else None,
                "flags": flags,
            }
        )

    for tm in re.finditer(
        r"(?ms)^\s*memoryTypes\[(\d+)\]:\s*\n(.*?)(?=^\s*memoryTypes\[|\Z)",
        sec,
    ):
        idx = int(tm.group(1))
        body = tm.group(2)
        hi_m = re.search(r"heapIndex\s*=\s*(\d+)", body)
        props = re.findall(r"MEMORY_PROPERTY_\w+", body)
        if hi_m:
            types.append(
                {
                    "index": idx,
                    "heap_index": int(hi_m.group(1)),
                    "properties": props,
                }
            )

    # Detect Resizable BAR / Smart Access Memory (DEVICE_LOCAL + HOST_VISIBLE on a DEVICE_LOCAL heap)
    rebar_heaps: list[dict[str, Any]] = []
    heap_by_idx = {h["index"]: h for h in heaps}
    seen_rebar = set()
    for t in types:
        props = set(t["properties"])
        h = heap_by_idx.get(t["heap_index"])
        if (
            h
            and "MEMORY_HEAP_DEVICE_LOCAL_BIT" in h["flags"]
            and "MEMORY_PROPERTY_DEVICE_LOCAL_BIT" in props
            and "MEMORY_PROPERTY_HOST_VISIBLE_BIT" in props
            and h["index"] not in seen_rebar
        ):
            seen_rebar.add(h["index"])
            rebar_heaps.append(
                {
                    "heap_index": h["index"],
                    "size_gib": h["size_gib"],
                    "host_coherent": "MEMORY_PROPERTY_HOST_COHERENT_BIT" in props,
                }
            )

    return {
        "heaps": heaps,
        "rebar_host_visible_vram": rebar_heaps,
        "rebar_enabled": any(r["size_gib"] > 1.0 for r in rebar_heaps),
    }


def query_coopmat_shapes_live(gpu_index: int) -> list[dict[str, Any]]:
    """Query VK_KHR_cooperative_matrix supported shapes directly from vulkan-1.dll."""
    try:
        vk = ctypes.WinDLL("vulkan-1.dll")
    except OSError:
        return []

    class VkApplicationInfo(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_uint32),
            ("pNext", ctypes.c_void_p),
            ("pApplicationName", ctypes.c_char_p),
            ("applicationVersion", ctypes.c_uint32),
            ("pEngineName", ctypes.c_char_p),
            ("engineVersion", ctypes.c_uint32),
            ("apiVersion", ctypes.c_uint32),
        ]

    class VkInstanceCreateInfo(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_uint32),
            ("pNext", ctypes.c_void_p),
            ("flags", ctypes.c_uint32),
            ("pApplicationInfo", ctypes.POINTER(VkApplicationInfo)),
            ("enabledLayerCount", ctypes.c_uint32),
            ("ppEnabledLayerNames", ctypes.c_void_p),
            ("enabledExtensionCount", ctypes.c_uint32),
            ("ppEnabledExtensionNames", ctypes.c_void_p),
        ]

    class VkCooperativeMatrixPropertiesKHR(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_uint32),
            ("pNext", ctypes.c_void_p),
            ("MSize", ctypes.c_uint32),
            ("NSize", ctypes.c_uint32),
            ("KSize", ctypes.c_uint32),
            ("AType", ctypes.c_int32),
            ("BType", ctypes.c_int32),
            ("CType", ctypes.c_int32),
            ("ResultType", ctypes.c_int32),
            ("saturatingAccumulation", ctypes.c_uint32),
            ("scope", ctypes.c_int32),
        ]

    # Disable overlays in-process before creating Vulkan instance
    os.environ["DISABLE_VK_LAYER_VALVE_steam_overlay_1"] = "1"
    os.environ["DISABLE_VK_LAYER_VALVE_steam_fossilize_1"] = "1"
    os.environ["EOS_OVERLAY_DISABLE"] = "1"

    app = VkApplicationInfo(0, None, b"vk_hw_caps", 1, b"vk_hw_caps", 1, (1 << 22) | (3 << 12))
    ici = VkInstanceCreateInfo(1, None, 0, ctypes.pointer(app), 0, None, 0, None)
    inst = ctypes.c_void_p()
    if vk.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(inst)) != 0:
        return []

    shapes: list[dict[str, Any]] = []
    try:
        cnt = ctypes.c_uint32(0)
        if vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(cnt), None) != 0 or cnt.value == 0:
            return []
        devs = (ctypes.c_void_p * cnt.value)()
        vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(cnt), devs)
        if gpu_index >= cnt.value:
            return []

        vk.vkGetInstanceProcAddr.restype = ctypes.c_void_p
        vk.vkGetInstanceProcAddr.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        fn_addr = vk.vkGetInstanceProcAddr(inst, b"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")
        if not fn_addr:
            return []

        fn_type = ctypes.WINFUNCTYPE(
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(VkCooperativeMatrixPropertiesKHR),
        )
        fn = fn_type(fn_addr)
        mcnt = ctypes.c_uint32(0)
        if fn(devs[gpu_index], ctypes.byref(mcnt), None) != 0 or mcnt.value == 0:
            return []
        arr = (VkCooperativeMatrixPropertiesKHR * mcnt.value)()
        for i in range(mcnt.value):
            arr[i].sType = 1000506001  # VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR
        if fn(devs[gpu_index], ctypes.byref(mcnt), arr) != 0:
            return []
        for x in arr:
            shapes.append(
                {
                    "shape": f"{x.MSize}x{x.NSize}x{x.KSize}",
                    "M": x.MSize,
                    "N": x.NSize,
                    "K": x.KSize,
                    "A": COOPMAT_COMPONENT_TYPES.get(x.AType, str(x.AType)),
                    "B": COOPMAT_COMPONENT_TYPES.get(x.BType, str(x.BType)),
                    "C": COOPMAT_COMPONENT_TYPES.get(x.CType, str(x.CType)),
                    "Result": COOPMAT_COMPONENT_TYPES.get(x.ResultType, str(x.ResultType)),
                    "saturating": bool(x.saturatingAccumulation),
                    "scope": COOPMAT_SCOPES.get(x.scope, str(x.scope)),
                }
            )
    finally:
        vk.vkDestroyInstance(inst, None)
    return shapes


def parse_gpu_caps(gpu_idx: int, block: str) -> dict[str, Any]:
    props = extract_section(block, "VkPhysicalDeviceProperties")
    limits = extract_section(block, "VkPhysicalDeviceLimits")
    vk11 = extract_section(block, "VkPhysicalDeviceVulkan11Properties")
    vk12 = extract_section(block, "VkPhysicalDeviceVulkan12Properties")
    vk13 = extract_section(block, "VkPhysicalDeviceVulkan13Properties")
    cm_props = extract_section(block, "VkPhysicalDeviceCooperativeMatrixPropertiesKHR")
    cm_feats = extract_section(block, "VkPhysicalDeviceCooperativeMatrixFeaturesKHR")
    exts = parse_extensions(block)
    mem = parse_memory(block)

    device_name = parse_kv(props, "deviceName") or "Unknown GPU"
    device_id = parse_kv(props, "deviceID") or ""
    vendor_id = parse_kv(props, "vendorID") or ""

    wg_count = [parse_int(x) for x in parse_list_after(limits, "maxComputeWorkGroupCount")]
    wg_size = [parse_int(x) for x in parse_list_after(limits, "maxComputeWorkGroupSize")]
    subgroup_ops = parse_list_after(vk11, "subgroupSupportedOperations")
    req_sg_stages = parse_list_after(vk13, "requiredSubgroupSizeStages")
    cm_stages = parse_list_after(cm_props, "cooperativeMatrixSupportedStages")

    # Dot product acceleration flags
    dot_flags = {}
    for k in (
        "integerDotProduct8BitSignedAccelerated",
        "integerDotProduct8BitUnsignedAccelerated",
        "integerDotProduct8BitMixedSignednessAccelerated",
        "integerDotProduct4x8BitPackedSignedAccelerated",
        "integerDotProduct4x8BitPackedUnsignedAccelerated",
        "integerDotProduct4x8BitPackedMixedSignednessAccelerated",
        "integerDotProduct16BitSignedAccelerated",
    ):
        v = parse_kv(vk13, k)
        if v is not None:
            dot_flags[k] = parse_bool(v)

    coopmat_shapes = query_coopmat_shapes_live(gpu_idx) if "VK_KHR_cooperative_matrix" in exts else []

    caps: dict[str, Any] = {
        "gpu_index": gpu_idx,
        "identity": {
            "deviceName": device_name,
            "deviceType": parse_kv(props, "deviceType"),
            "vendorID": vendor_id,
            "deviceID": device_id,
            "apiVersion": parse_kv(props, "apiVersion"),
            "driverVersion": parse_kv(props, "driverVersion"),
            "driverName": parse_kv(vk12, "driverName"),
            "driverInfo": parse_kv(vk12, "driverInfo"),
        },
        "subgroups": {
            "default_subgroup_size": parse_int(parse_kv(vk11, "subgroupSize") or ""),
            "min_subgroup_size": parse_int(parse_kv(vk13, "minSubgroupSize") or ""),
            "max_subgroup_size": parse_int(parse_kv(vk13, "maxSubgroupSize") or ""),
            "max_compute_workgroup_subgroups": parse_int(
                parse_kv(vk13, "maxComputeWorkgroupSubgroups") or ""
            ),
            "required_subgroup_size_compute": "SHADER_STAGE_COMPUTE_BIT" in req_sg_stages,
            "supported_operations": [op.replace("SUBGROUP_FEATURE_", "").replace("_BIT", "") for op in subgroup_ops],
        },
        "compute_limits": {
            "max_compute_shared_memory_bytes": parse_int(
                parse_kv(limits, "maxComputeSharedMemorySize") or ""
            ),
            "max_compute_workgroup_invocations": parse_int(
                parse_kv(limits, "maxComputeWorkGroupInvocations") or ""
            ),
            "max_compute_workgroup_size": wg_size,
            "max_compute_workgroup_count": wg_count,
            "max_push_constants_bytes": parse_int(parse_kv(limits, "maxPushConstantsSize") or ""),
            "max_storage_buffer_range_bytes": parse_int(
                parse_kv(limits, "maxStorageBufferRange") or ""
            ),
            "max_buffer_size_bytes": parse_int(parse_kv(vk13, "maxBufferSize") or ""),
            "max_memory_allocation_bytes": parse_int(
                parse_kv(vk11, "maxMemoryAllocationSize") or ""
            ),
            "max_inline_uniform_block_bytes": parse_int(
                parse_kv(vk13, "maxInlineUniformBlockSize") or ""
            ),
        },
        "integer_dot_product": dot_flags,
        "cooperative_matrix": {
            "khr_supported": "VK_KHR_cooperative_matrix" in exts,
            "khr_revision": exts.get("VK_KHR_cooperative_matrix"),
            "nv_cm2_supported": "VK_NV_cooperative_matrix2" in exts,
            "feature_enabled": parse_bool(parse_kv(cm_feats, "cooperativeMatrix") or ""),
            "robust_buffer_access": parse_bool(
                parse_kv(cm_feats, "cooperativeMatrixRobustBufferAccess") or ""
            ),
            "supported_stages": [s.replace("SHADER_STAGE_", "").replace("_BIT", "") for s in cm_stages],
            "shapes": coopmat_shapes,
        },
        "key_extensions": {k: (exts[k] if k in exts else None) for k in KEY_EXTENSIONS},
        "memory": mem,
    }

    if "7900 XTX" in device_name or device_id.lower() == "0x744c":
        caps["rdna3_arch_ref"] = GFX1100_ARCH_REF

    return caps


def format_bytes(b: int | None) -> str:
    if b is None:
        return "N/A"
    if b >= 1024**3:
        return f"{b / (1024**3):.2f} GiB ({b:,} B)"
    if b >= 1024**2:
        return f"{b / (1024**2):.1f} MiB ({b:,} B)"
    if b >= 1024:
        return f"{b / 1024:.0f} KiB ({b:,} B)"
    return f"{b} B"


def print_spec_card(caps: dict[str, Any]) -> None:
    ident = caps["identity"]
    sg = caps["subgroups"]
    cl = caps["compute_limits"]
    cm = caps["cooperative_matrix"]
    mem = caps["memory"]

    print(f"=== Vulkan Compute Spec Card: {ident['deviceName']} (GPU{caps['gpu_index']}) ===")
    print(
        f"Driver: {ident['driverName']} {ident['driverInfo']} | "
        f"Vulkan API: {ident['apiVersion']} | PCI: {ident['vendorID']}:{ident['deviceID']}"
    )
    print()

    print("[Subgroup / Wavefront]")
    print(
        f"  Default subgroupSize: {sg['default_subgroup_size']} | "
        f"Supported range: {sg['min_subgroup_size']}..{sg['max_subgroup_size']} | "
        f"Compute requiredSubgroupSize: {sg['required_subgroup_size_compute']}"
    )
    print(f"  Operations: {', '.join(sg['supported_operations'])}")
    print()

    print("[Compute & Push Constant Limits]")
    print(
        f"  maxComputeSharedMemorySize (per WG): {format_bytes(cl['max_compute_shared_memory_bytes'])}  "
        "(NOTE: Vulkan LLPC cap is 32 KiB/WG; gfx1100 HW LDS is 64 KiB/CU, 128 KiB/WGP)"
    )
    print(
        f"  maxComputeWorkGroupInvocations: {cl['max_compute_workgroup_invocations']} | "
        f"WorkGroupSize: {cl['max_compute_workgroup_size']} | "
        f"WorkGroupCount: {cl['max_compute_workgroup_count']}"
    )
    print(
        f"  maxPushConstantsSize: {cl['max_push_constants_bytes']} B | "
        f"maxInlineUniformBlock: {format_bytes(cl['max_inline_uniform_block_bytes'])}"
    )
    print(
        f"  maxBufferSize: {format_bytes(cl['max_buffer_size_bytes'])} | "
        f"maxStorageBufferRange: {format_bytes(cl['max_storage_buffer_range_bytes'])} | "
        f"maxMemoryAllocation: {format_bytes(cl['max_memory_allocation_bytes'])}"
    )
    print()

    print("[VK_KHR_cooperative_matrix (WMMA)]")
    print(
        f"  CM1 (VK_KHR_cooperative_matrix): {cm['khr_supported']} (rev {cm['khr_revision']}) | "
        f"CM2 (VK_NV_cooperative_matrix2): {cm['nv_cm2_supported']} | "
        f"Stages: {', '.join(cm['supported_stages']) or 'N/A'}"
    )
    if cm["shapes"]:
        # Collapse saturating=False/True pairs for compact readability
        grouped: dict[tuple[str, str, str, str, str, str], list[bool]] = {}
        for s in cm["shapes"]:
            key = (s["shape"], s["A"], s["B"], s["C"], s["Result"], s["scope"])
            grouped.setdefault(key, []).append(s["saturating"])
        print("  Supported shapes (queried live from vulkan-1.dll):")
        for (shape, a, b, c, r, scope), sats in grouped.items():
            sat_str = "sat=0/1" if (True in sats and False in sats) else f"sat={int(sats[0])}"
            print(f"    {shape:<8}  A={a:<4} B={b:<4} C={c:<4} -> R={r:<4}  ({scope}, {sat_str})")
    else:
        print("  (No cooperative matrix shapes reported)")
    print()

    print("[Integer Dot Product & Key Compute Extensions]")
    dp = caps["integer_dot_product"]
    dp8 = dp.get("integerDotProduct4x8BitPackedSignedAccelerated")
    dp8m = dp.get("integerDotProduct4x8BitPackedMixedSignednessAccelerated")
    dp16 = dp.get("integerDotProduct16BitSignedAccelerated")
    print(f"  HW int8 4x8-bit packed dot (sdot/udot/sudot): signed={dp8}, mixed={dp8m} | int16 dot: {dp16}")
    present = [f"{k}(r{v})" for k, v in caps["key_extensions"].items() if v is not None]
    missing = [k for k, v in caps["key_extensions"].items() if v is None]
    print(f"  Present ({len(present)}): {', '.join(present)}")
    if missing:
        print(f"  Absent  ({len(missing)}): {', '.join(missing)}")
    print()

    print("[Memory Heaps & Resizable BAR]")
    for h in mem["heaps"]:
        fl = ",".join(f.replace("MEMORY_HEAP_", "").replace("_BIT", "") for f in h["flags"]) or "HOST_ONLY"
        b_str = f"budget={h['budget_gib']:.2f} GiB" if h["budget_gib"] is not None else ""
        print(f"  Heap[{h['index']}]: {h['size_gib']:6.2f} GiB  [{fl}]  {b_str}")
    rebar = mem["rebar_host_visible_vram"]
    if rebar:
        r_desc = ", ".join(
            f"Heap[{r['heap_index']}]={r['size_gib']:.2f} GiB (coherent={r['host_coherent']})"
            for r in rebar
        )
        print(f"  ReBAR / Host-Visible VRAM: ENABLED ({r_desc})")
    else:
        print("  ReBAR / Host-Visible VRAM: NOT DETECTED")

    if "rdna3_arch_ref" in caps:
        ref = caps["rdna3_arch_ref"]
        print()
        print(f"[RDNA 3 Hardware Reference ({ref['isa']})]")
        print(
            f"  {ref['compute_units']} CUs ({ref['wgps']} WGPs, {ref['total_simd32']} SIMD32) | "
            f"VRAM: 24 GiB GDDR6 ({ref['vram_bus_bits']}-bit, {ref['vram_peak_bw_gbs']} GB/s) | "
            f"L3 Infinity Cache: {ref['infinity_cache_l3_mib']} MiB | L2: {ref['l2_cache_mib']} MiB"
        )
        print(
            f"  VGPRs: {ref['vgpr_pool_per_simd']}/SIMD32 (max {ref['max_vgprs_per_thread']}/thread, "
            f"granule {ref['vgpr_granule_wave32']} in Wave32 / {ref['vgpr_granule_wave64']} in Wave64, "
            f"max {ref['max_waves_per_simd']} waves/SIMD)"
        )
        print(
            f"  Wave32 occupancy cliffs: <=96 VGPRs -> 16w (100%) | 97-120 -> 12w (75%) | "
            f"121-144 -> 10w (62.5%) | 145-168 -> 9w (56%) | 169-192 -> 8w (50%)"
        )
        print(
            f"  LDS: {ref['hw_lds_per_cu_bytes']//1024} KiB/CU ({ref['hw_lds_per_wgp_bytes']//1024} KiB/WGP), "
            f"{ref['lds_banks']} banks x {ref['lds_bank_width_bytes']}B | {ref['vopd_dual_issue']}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Print authoritative Vulkan compute hardware spec card.")
    ap.add_argument("--gpu", default=None, help="Substring filter for GPU deviceName (default: first discrete GPU)")
    ap.add_argument("--json", action="store_true", help="Output structured JSON instead of text card")
    ap.add_argument("--json-out", default=None, help="Also write JSON output to file")
    args = ap.parse_args()

    vkinfo = find_vulkaninfo()
    proc = subprocess.run(
        [vkinfo],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=make_clean_env(),
    )
    if proc.returncode != 0 and "VkPhysicalDeviceProperties" not in proc.stdout:
        print(f"ERROR: {vkinfo} failed (rc={proc.returncode}):\n{proc.stderr}", file=sys.stderr)
        return proc.returncode or 1

    blocks = split_gpu_blocks(proc.stdout)
    all_caps = [parse_gpu_caps(idx, blk) for idx, blk in blocks]

    selected = None
    if args.gpu:
        q = args.gpu.lower()
        for c in all_caps:
            if q in (c["identity"]["deviceName"] or "").lower():
                selected = c
                break
        if selected is None:
            names = [c["identity"]["deviceName"] for c in all_caps]
            print(f"ERROR: No GPU matching '{args.gpu}'. Found: {names}", file=sys.stderr)
            return 2
    else:
        for c in all_caps:
            if c["identity"]["deviceType"] == "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU":
                selected = c
                break
        if selected is None and all_caps:
            selected = all_caps[0]

    if selected is None:
        print("ERROR: No Vulkan GPUs found.", file=sys.stderr)
        return 1

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(selected, indent=2))
    else:
        print_spec_card(selected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
