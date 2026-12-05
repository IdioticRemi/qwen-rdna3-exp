#!/usr/bin/env python3
"""Convert Looped-Qwen4-35B-A3B safetensors sidecar (mlx/default_t3 or sushi/default_t3) to GGUF v3.

Pure Python stdlib (no numpy/torch required).

Conventions converted cleanly for ggml/llama.cpp:
  - Norm weights (`norm_s.weight`, `norm_a.weight`, `mixer.{lid}.norm.weight`) have `+1.0` folded in
    so ggml applies `ggml_mul(ggml_rms_norm(x, 1e-6), w)` directly (matching `GroupedRMSNorm`).
  - Projection weights (`entry_a_t`, `entry_b_t`, `mix_a_t`, `mix_b_t`) in mlx safetensors are stored
    transposed `[in_dim, out_dim]` row-major; we transpose them back to `[out_dim, in_dim]` row-major
    (`ggml` shape `ne = [in_dim, out_dim]`) and store as F16 so Vulkan `mul_mat` runs native FP16.
  - Gate tensors (`gs_tanh`, `gm_tanh`, `gamma_tanh`, `one_plus_dkappa_tanh`) are stored as F32
    with `ggml` shape `ne = [hidden_size, hc_count]`.
"""
import argparse
import array
import json
import math
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def bf16_bytes_to_f32_list(raw: bytes) -> list[float]:
    u16 = array.array("H")
    u16.frombytes(raw)
    u32 = array.array("I", (v << 16 for v in u16))
    f32 = array.array("f")
    f32.frombytes(u32.tobytes())
    return f32.tolist()


def f32_bytes_to_f32_list(raw: bytes) -> list[float]:
    a = array.array("f")
    a.frombytes(raw)
    return a.tolist()


def f32_list_to_f16_bytes(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def f32_list_to_f32_bytes(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def transpose_2d(vals: list[float], rows: int, cols: int) -> list[float]:
    out = [0.0] * (rows * cols)
    for r in range(rows):
        base = r * cols
        for c in range(cols):
            out[c * rows + r] = vals[base + c]
    return out


def load_safetensors(path: Path) -> dict[str, tuple[list[int], list[float]]]:
    tensors: dict[str, tuple[list[int], list[float]]] = {}
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            dtype = info["dtype"]
            shape = list(info["shape"])
            s, e = info["data_offsets"]
            f.seek(data_start + s)
            raw = f.read(e - s)
            if dtype == "F32":
                vals = f32_bytes_to_f32_list(raw)
            elif dtype == "BF16":
                vals = bf16_bytes_to_f32_list(raw)
            elif dtype == "F16":
                vals = list(struct.unpack(f"<{len(raw)//2}e", raw))
            else:
                raise ValueError(f"Unsupported dtype {dtype} for {name}")
            tensors[name] = (shape, vals)
    return tensors


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(out_path: Path, kvs: list[tuple[str, int, object]], tensors: list[tuple[str, list[int], int, bytes]]):
    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))

    for k, vtype, val in kvs:
        buf += pack_str(k)
        buf += struct.pack("<I", vtype)
        if vtype == GGUF_TYPE_STRING:
            buf += pack_str(val)
        elif vtype == GGUF_TYPE_UINT32:
            buf += struct.pack("<I", int(val))
        elif vtype == GGUF_TYPE_INT32:
            buf += struct.pack("<i", int(val))
        elif vtype == GGUF_TYPE_BOOL:
            buf += struct.pack("<B", 1 if val else 0)
        elif vtype == GGUF_TYPE_ARRAY:
            elem_type, items = val
            buf += struct.pack("<IQ", elem_type, len(items))
            for item in items:
                if elem_type == GGUF_TYPE_INT32:
                    buf += struct.pack("<i", int(item))
                elif elem_type == GGUF_TYPE_UINT32:
                    buf += struct.pack("<I", int(item))
                else:
                    raise ValueError(f"Unsupported array elem type {elem_type}")
        else:
            raise ValueError(f"Unsupported kv type {vtype}")

    # Tensor infos with aligned relative offsets
    rel_offset = 0
    for name, ne, ggml_type, data in tensors:
        buf += pack_str(name)
        buf += struct.pack("<I", len(ne))
        for d in ne:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", ggml_type, rel_offset)
        padded = ((len(data) + GGUF_ALIGN - 1) // GGUF_ALIGN) * GGUF_ALIGN
        rel_offset += padded

    # Pad header to GGUF_ALIGN
    rem = len(buf) % GGUF_ALIGN
    if rem:
        buf += b"\x00" * (GGUF_ALIGN - rem)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(buf)
        for _, _, _, data in tensors:
            f.write(data)
            r = len(data) % GGUF_ALIGN
            if r:
                f.write(b"\x00" * (GGUF_ALIGN - r))


def main():
    ap = argparse.ArgumentParser(description="Convert Looped-Qwen4-35B-A3B safetensors sidecar to GGUF v3")
    ap.add_argument(
        "--in-dir",
        default=str(REPO_ROOT / "models" / "Qwen4-35B-A3B-GGUF" / "loop" / "default_t3"),
        help="Directory containing loop_adapter_mlx.json and loop_adapter_mlx.safetensors",
    )
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "models" / "Qwen4-35B-A3B-GGUF" / "loop" / "qwen4-35b-a3b-loop-t3.gguf"),
        help="Output GGUF path",
    )
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    meta = json.loads((in_dir / "loop_adapter_mlx.json").read_text(encoding="utf-8"))
    st = load_safetensors(in_dir / "loop_adapter_mlx.safetensors")

    core_start = int(meta["core_start"])
    core_end = int(meta["core_end"])
    num_passes = int(meta["num_passes"])
    hc_count = int(meta["hc_count"])
    hidden_size = int(meta["hidden_size"])
    mixer_layers = [int(x) for x in meta["mixer_layers"]]
    delta_rms_match = bool(meta.get("delta_rms_match", True))

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen4_loop"),
        ("general.name", GGUF_TYPE_STRING, "Looped-Qwen4-35B-A3B-v4"),
        ("qwen4_loop.core_start", GGUF_TYPE_UINT32, core_start),
        ("qwen4_loop.core_end", GGUF_TYPE_UINT32, core_end),
        ("qwen4_loop.num_passes", GGUF_TYPE_UINT32, num_passes),
        ("qwen4_loop.hc_count", GGUF_TYPE_UINT32, hc_count),
        ("qwen4_loop.hidden_size", GGUF_TYPE_UINT32, hidden_size),
        ("qwen4_loop.mixer_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, mixer_layers)),
        ("qwen4_loop.delta_rms_match", GGUF_TYPE_BOOL, delta_rms_match),
    ]

    out_tensors: list[tuple[str, list[int], int, bytes]] = []

    def add_f32_hc(name: str, vals: list[float]):
        # ggml ne = [hidden_size, hc_count] (row-major [hc_count, hidden_size])
        out_tensors.append((name, [hidden_size, hc_count], GGML_TYPE_F32, f32_list_to_f32_bytes(vals)))

    def add_f16_mat_from_t(name: str, src_key: str):
        shape, vals = st[src_key]
        in_dim, out_dim = shape[0], shape[1]
        # Transpose [in_dim, out_dim] -> [out_dim, in_dim] row-major => ggml ne = [in_dim, out_dim]
        t_vals = transpose_2d(vals, in_dim, out_dim)
        out_tensors.append((name, [in_dim, out_dim], GGML_TYPE_F16, f32_list_to_f16_bytes(t_vals)))

    # 1. WorkspaceEntry shared weights (fold 1.0 + norm.weight)
    add_f32_hc("loop.entry.norm_s.weight", [1.0 + v for v in st["workspace_entry.norm_s.weight"][1]])
    add_f32_hc("loop.entry.norm_a.weight", [1.0 + v for v in st["workspace_entry.norm_a.weight"][1]])
    add_f16_mat_from_t("loop.entry.a.weight", "workspace_entry.entry_a_t")
    add_f16_mat_from_t("loop.entry.b.weight", "workspace_entry.entry_b_t")

    # 2. Per-pass WorkspaceEntry gates
    for p in range(1, num_passes):
        add_f32_hc(f"loop.pass.{p}.entry.gs", st[f"pass.{p}.workspace_entry.gs_tanh"][1])
        gm_key = f"pass.{p}.workspace_entry.gm_tanh" if f"pass.{p}.workspace_entry.gm_tanh" in st else f"pass.{p}.workspace_entry.gm"
        add_f32_hc(f"loop.pass.{p}.entry.gm", st[gm_key][1])

    # 3. Cross-pass mixers
    for lid in mixer_layers:
        add_f32_hc(f"loop.mixer.{lid}.norm.weight", [1.0 + v for v in st[f"mixer.{lid}.norm.weight"][1]])
        add_f16_mat_from_t(f"loop.mixer.{lid}.a.weight", f"mixer.{lid}.mix_a_t")
        add_f16_mat_from_t(f"loop.mixer.{lid}.b.weight", f"mixer.{lid}.mix_b_t")
        for p in range(1, num_passes):
            g_key = f"pass.{p}.mixer.{lid}.gamma_tanh" if f"pass.{p}.mixer.{lid}.gamma_tanh" in st else f"pass.{p}.mixer.{lid}.gamma"
            dk_key = f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh" if f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh" in st else f"pass.{p}.mixer.{lid}.one_plus_dkappa"
            add_f32_hc(f"loop.pass.{p}.mixer.{lid}.gamma", st[g_key][1])
            add_f32_hc(f"loop.pass.{p}.mixer.{lid}.one_plus_dkappa", st[dk_key][1])

    out_path = Path(args.out)
    write_gguf(out_path, kvs, out_tensors)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({sz_mb:.2f} MiB, {len(out_tensors)} tensors), core=[{core_start},{core_end}), T={num_passes}, mixers={mixer_layers}, delta_rms_match={delta_rms_match}")


if __name__ == "__main__":
    main()
