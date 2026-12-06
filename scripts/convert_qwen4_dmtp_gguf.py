#!/usr/bin/env python3
"""Convert Piggy12/Qwen4-35B-A3B-dmtp (DFlash2 + Qwen4 HC + MTP T1 residual) to GGUF v3.

Pure Python stdlib (no numpy/torch required).

Features:
  - Copies exact `tokenizer.*` metadata verbatim from an existing Qwen4 GGUF
    (e.g. `dflash2-Qwen4-35B-A3B-Q8_0.gguf` or shard 1 of Qwen4-35B-A3B) so llama.cpp
    validates tokenizer compatibility automatically.
  - Preserves all 2D/codebook weights bit-exact as GGML_TYPE_BF16 (type 30), ready for
    direct Vulkan BF16 inference or CPU `llama-quantize.exe ... Q8_0`.
  - Converts all 1D norms & DFlash2 conv base kernels to F32, folding `+1.0` into every
    zero-centered norm (`hidden_norm`, `q_norm`, `k_norm`, `hc_norm`) while leaving
    `mtp_prefix_conditioner.norm` un-shifted (`mtp_t1_residual_norm_zero_centered_gamma=false`).
  - Merges `[input_mix_weight_down; block_inject_weight]` into `blk.%d.hc_{attn,ffn}_down_inject.weight`
    (`[8192, 260]` in ggml) to match Qwen4's fused `MUL_MAT_SCALE` path.
"""
import argparse
import array
import json
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30

SCALAR_SIZES = {
    GGUF_TYPE_UINT8: 1,
    GGUF_TYPE_INT8: 1,
    GGUF_TYPE_UINT16: 2,
    GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4,
    GGUF_TYPE_INT32: 4,
    GGUF_TYPE_FLOAT32: 4,
    GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT64: 8,
    GGUF_TYPE_INT64: 8,
    GGUF_TYPE_FLOAT64: 8,
}


def extract_tokenizer_raw_kvs(gguf_path: Path) -> list[bytes]:
    """Read raw serialized (key, type, value) byte chunks for all `tokenizer.*` KVs."""
    raw_kvs: list[bytes] = []
    with open(gguf_path, "rb") as f:
        magic, ver, _nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == GGUF_MAGIC and ver == 3, f"Unsupported GGUF: {magic} v{ver}"

        def skip_val(vtype: int):
            if vtype == GGUF_TYPE_STRING:
                slen = struct.unpack("<Q", f.read(8))[0]
                f.seek(slen, 1)
            elif vtype == GGUF_TYPE_ARRAY:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in SCALAR_SIZES:
                    f.seek(SCALAR_SIZES[et] * cnt, 1)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                f.seek(SCALAR_SIZES[vtype], 1)

        for _ in range(nkv):
            start = f.tell()
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8")
            vtype = struct.unpack("<I", f.read(4))[0]
            skip_val(vtype)
            end = f.tell()
            if key.startswith("tokenizer."):
                f.seek(start)
                raw_kvs.append(f.read(end - start))
    if not raw_kvs:
        raise RuntimeError(f"No tokenizer.* KVs found in {gguf_path}")
    return raw_kvs


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def encode_kv(k: str, vtype: int, val) -> bytes:
    out = bytearray()
    out += pack_str(k)
    out += struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_STRING:
        out += pack_str(val)
    elif vtype == GGUF_TYPE_UINT32:
        out += struct.pack("<I", int(val))
    elif vtype == GGUF_TYPE_INT32:
        out += struct.pack("<i", int(val))
    elif vtype == GGUF_TYPE_FLOAT32:
        out += struct.pack("<f", float(val))
    elif vtype == GGUF_TYPE_BOOL:
        out += struct.pack("<B", 1 if val else 0)
    elif vtype == GGUF_TYPE_ARRAY:
        et, items = val
        out += struct.pack("<IQ", et, len(items))
        for item in items:
            if et == GGUF_TYPE_STRING:
                out += pack_str(item)
            elif et == GGUF_TYPE_UINT32:
                out += struct.pack("<I", int(item))
            elif et == GGUF_TYPE_INT32:
                out += struct.pack("<i", int(item))
            elif et == GGUF_TYPE_BOOL:
                out += struct.pack("<B", 1 if item else 0)
            else:
                raise ValueError(f"Unsupported array elem type {et}")
    else:
        raise ValueError(f"Unsupported kv type {vtype}")
    return bytes(out)


def bf16_bytes_to_f32_bytes(raw: bytes, add_one: bool = False) -> bytes:
    u16 = array.array("H")
    u16.frombytes(raw)
    u32 = array.array("I", (v << 16 for v in u16))
    f32 = array.array("f")
    f32.frombytes(u32.tobytes())
    if add_one:
        f32 = array.array("f", (x + 1.0 for x in f32))
    return f32.tobytes()


def main():
    ap = argparse.ArgumentParser(description="Convert Qwen4-35B-A3B D-MTP safetensors to GGUF v3")
    ap.add_argument(
        "--in-dir",
        default=str(REPO_ROOT / "models" / "Qwen4-35B-A3B-dmtp"),
        help="Directory containing config.json and model.safetensors",
    )
    ap.add_argument(
        "--tok-gguf",
        default=str(REPO_ROOT / "models" / "Qwen4-35B-A3B-GGUF" / "dflash2" / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"),
        help="Existing Qwen4 GGUF to copy tokenizer.* metadata from",
    )
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "models" / "Qwen4-35B-A3B-GGUF" / "dmtp" / "dmtp-Qwen4-35B-A3B-BF16.gguf"),
        help="Output GGUF v3 path",
    )
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    cfg = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
    dc = cfg["dflash_config"]
    st_path = in_dir / "model.safetensors"

    n_layer = int(cfg["num_hidden_layers"])
    n_embd = int(cfg["hidden_size"])
    n_ff = int(cfg["intermediate_size"])
    n_head = int(cfg["num_attention_heads"])
    n_head_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    hc = int(dc["hc_count"])
    hc_lr = int(dc["hc_lowrank"])
    rot_dim = int(round(head_dim * float(cfg["partial_rotary_factor"])))
    mrope_sec = list(cfg["rope_scaling"]["mrope_section"]) + [0]
    swa_pattern = [lt == "sliding_attention" for lt in cfg["layer_types"]]
    zcg = dc.get("zero_centered_gamma", {})

    # Read safetensors header
    st_file = open(st_path, "rb")
    hdr_len = struct.unpack("<Q", st_file.read(8))[0]
    hdr = json.loads(st_file.read(hdr_len).decode("utf-8"))
    data_base = 8 + hdr_len

    def read_raw(name: str) -> tuple[list[int], str, bytes]:
        info = hdr[name]
        s, e = info["data_offsets"]
        st_file.seek(data_base + s)
        return list(info["shape"]), info["dtype"], st_file.read(e - s)

    used_keys: set[str] = set()
    # List of (gguf_name, ne_dims, ggml_type, byte_provider_callable_or_bytes)
    tensors: list[tuple[str, list[int], int, bytes]] = []

    def add_bf16(gguf_name: str, st_key: str, expected_shape: list[int], ggml_ne: list[int]):
        sh, dt, raw = read_raw(st_key)
        assert sh == expected_shape and dt == "BF16", f"{st_key}: got {dt} {sh}, want BF16 {expected_shape}"
        used_keys.add(st_key)
        tensors.append((gguf_name, ggml_ne, GGML_TYPE_BF16, raw))

    def add_f32_from_bf16(gguf_name: str, st_key: str, expected_shape: list[int], ggml_ne: list[int], add_one: bool):
        sh, dt, raw = read_raw(st_key)
        assert sh == expected_shape and dt == "BF16", f"{st_key}: got {dt} {sh}, want BF16 {expected_shape}"
        used_keys.add(st_key)
        tensors.append((gguf_name, ggml_ne, GGML_TYPE_F32, bf16_bytes_to_f32_bytes(raw, add_one=add_one)))

    def add_merged_bf16(gguf_name: str, key_a: str, sh_a: list[int], key_b: str, sh_b: list[int], ggml_ne: list[int]):
        sa, da, ra = read_raw(key_a)
        sb, db, rb = read_raw(key_b)
        assert sa == sh_a and da == "BF16", f"{key_a}: {da} {sa}"
        assert sb == sh_b and db == "BF16", f"{key_b}: {db} {sb}"
        used_keys.add(key_a)
        used_keys.add(key_b)
        tensors.append((gguf_name, ggml_ne, GGML_TYPE_BF16, ra + rb))

    n_vocab = int(cfg["vocab_size"])
    sel_rank = int(dc["selector_rank"])
    t1_rank = int(dc["mtp_t1_residual_rank"])
    fc_in = int(dc["fc_in_features"])
    hc_dim = hc * n_embd

    # Global tensors (11)
    add_bf16("selector_hidden.weight", "candidate_selector.hidden_projection.weight", [sel_rank, n_embd], [n_embd, sel_rank])
    add_bf16("selector_predecessor.weight", "candidate_selector.predecessor_codebook", [n_vocab, sel_rank], [sel_rank, n_vocab])
    add_bf16("selector_successor.weight", "candidate_selector.successor_codebook", [n_vocab, sel_rank], [sel_rank, n_vocab])
    add_bf16("fc.weight", "fc.weight", [n_embd, fc_in], [fc_in, n_embd])
    add_f32_from_bf16("enc.output_norm.weight", "hidden_norm.weight", [n_embd], [n_embd], add_one=bool(zcg.get("hidden_norm", True)))

    add_f32_from_bf16("output_hc_norm.weight", "hc_mixer.hc_norm.weight", [hc_dim], [n_embd, hc], add_one=bool(zcg.get("hc_norm", True)))
    add_bf16("output_hc_down.weight", "hc_mixer.input_mix_weight_down.weight", [hc_lr, hc_dim], [hc_dim, hc_lr])
    add_bf16("output_hc_up.weight", "hc_mixer.input_mix_weight_up.weight", [hc_dim, hc_lr], [hc_lr, hc_dim])

    add_f32_from_bf16(
        "dmtp_t1_norm.weight",
        "mtp_prefix_conditioner.norm.weight",
        [n_embd],
        [n_embd],
        add_one=bool(dc.get("mtp_t1_residual_norm_zero_centered_gamma", False)),
    )
    add_bf16("dmtp_t1_down.weight", "mtp_prefix_conditioner.down_proj.weight", [t1_rank, n_embd], [n_embd, t1_rank])
    add_bf16("dmtp_t1_proj.weight", "mtp_prefix_conditioner.proj.weight", [n_embd, t1_rank], [t1_rank, n_embd])

    # Per-layer tensors (22 -> 20 after merging down+inject)
    k_conv = int(dc["conv_kernel_size"])
    g_conv = int(dc["conv_group_size"])
    conv_proj_out = 2 * k_conv * (n_embd // g_conv)
    q_dim = n_head * head_dim
    kv_dim = n_head_kv * head_dim

    for i in range(n_layer):
        p = f"layers.{i}"
        add_f32_from_bf16(f"blk.{i}.attn_conv_base", f"{p}.attention_conv.base_kernel", [2, k_conv, n_embd], [n_embd, k_conv, 2], add_one=False)
        add_bf16(f"blk.{i}.attn_conv_proj.weight", f"{p}.attention_conv.kernel_projection.weight", [conv_proj_out, n_embd], [n_embd, conv_proj_out])

        add_f32_from_bf16(f"blk.{i}.hc_attn_norm.weight", f"{p}.attn_hc.hc_norm.weight", [hc_dim], [n_embd, hc], add_one=bool(zcg.get("hc_norm", True)))
        add_merged_bf16(
            f"blk.{i}.hc_attn_down_inject.weight",
            f"{p}.attn_hc.input_mix_weight_down.weight", [hc_lr, hc_dim],
            f"{p}.attn_hc.block_inject_weight.weight", [hc, hc_dim],
            [hc_dim, hc_lr + hc],
        )
        add_bf16(f"blk.{i}.hc_attn_up.weight", f"{p}.attn_hc.input_mix_weight_up.weight", [hc_dim, hc_lr], [hc_lr, hc_dim])

        add_f32_from_bf16(f"blk.{i}.ffn_conv_base", f"{p}.mlp_conv.base_kernel", [2, k_conv, n_embd], [n_embd, k_conv, 2], add_one=False)
        add_bf16(f"blk.{i}.ffn_conv_proj.weight", f"{p}.mlp_conv.kernel_projection.weight", [conv_proj_out, n_embd], [n_embd, conv_proj_out])

        add_f32_from_bf16(f"blk.{i}.hc_ffn_norm.weight", f"{p}.mlp_hc.hc_norm.weight", [hc_dim], [n_embd, hc], add_one=bool(zcg.get("hc_norm", True)))
        add_merged_bf16(
            f"blk.{i}.hc_ffn_down_inject.weight",
            f"{p}.mlp_hc.input_mix_weight_down.weight", [hc_lr, hc_dim],
            f"{p}.mlp_hc.block_inject_weight.weight", [hc, hc_dim],
            [hc_dim, hc_lr + hc],
        )
        add_bf16(f"blk.{i}.hc_ffn_up.weight", f"{p}.mlp_hc.input_mix_weight_up.weight", [hc_dim, hc_lr], [hc_lr, hc_dim])

        add_bf16(f"blk.{i}.ffn_gate.weight", f"{p}.mlp.gate_proj.weight", [n_ff, n_embd], [n_embd, n_ff])
        add_bf16(f"blk.{i}.ffn_up.weight", f"{p}.mlp.up_proj.weight", [n_ff, n_embd], [n_embd, n_ff])
        add_bf16(f"blk.{i}.ffn_down.weight", f"{p}.mlp.down_proj.weight", [n_embd, n_ff], [n_ff, n_embd])

        add_bf16(f"blk.{i}.attn_q.weight", f"{p}.self_attn.q_proj.weight", [q_dim, n_embd], [n_embd, q_dim])
        add_bf16(f"blk.{i}.attn_gate.weight", f"{p}.self_attn.output_gate_proj.weight", [q_dim, n_embd], [n_embd, q_dim])
        add_bf16(f"blk.{i}.attn_k.weight", f"{p}.self_attn.k_proj.weight", [kv_dim, n_embd], [n_embd, kv_dim])
        add_bf16(f"blk.{i}.attn_v.weight", f"{p}.self_attn.v_proj.weight", [kv_dim, n_embd], [n_embd, kv_dim])
        add_bf16(f"blk.{i}.attn_output.weight", f"{p}.self_attn.o_proj.weight", [n_embd, q_dim], [q_dim, n_embd])

        add_f32_from_bf16(f"blk.{i}.attn_q_norm.weight", f"{p}.self_attn.q_norm.weight", [head_dim], [head_dim], add_one=bool(zcg.get("block_norms", True)))
        add_f32_from_bf16(f"blk.{i}.attn_k_norm.weight", f"{p}.self_attn.k_norm.weight", [head_dim], [head_dim], add_one=bool(zcg.get("block_norms", True)))

    st_file.close()

    all_st_keys = {k for k in hdr.keys() if k != "__metadata__"}
    missing = all_st_keys - used_keys
    assert not missing, f"Unconverted safetensors keys: {sorted(missing)}"

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "dflash"),
        ("general.type", GGUF_TYPE_STRING, "model"),
        ("general.name", GGUF_TYPE_STRING, "Qwen4-35B-A3B-DMTP"),
        ("general.size_label", GGUF_TYPE_STRING, "359M"),
        ("general.file_type", GGUF_TYPE_UINT32, 32),  # MOSTLY_BF16
        ("general.quantization_version", GGUF_TYPE_UINT32, 2),
        ("dflash.block_count", GGUF_TYPE_UINT32, n_layer),
        ("dflash.context_length", GGUF_TYPE_UINT32, 1048576),
        ("dflash.embedding_length", GGUF_TYPE_UINT32, n_embd),
        ("dflash.feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        ("dflash.attention.head_count", GGUF_TYPE_UINT32, n_head),
        ("dflash.attention.head_count_kv", GGUF_TYPE_UINT32, n_head_kv),
        ("dflash.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.attention.value_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, float(cfg["rms_norm_eps"])),
        ("dflash.rope.freq_base", GGUF_TYPE_FLOAT32, float(cfg["rope_theta"])),
        ("dflash.rope.dimension_count", GGUF_TYPE_UINT32, rot_dim),
        ("dflash.rope.dimension_sections", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, mrope_sec)),
        ("dflash.attention.sliding_window", GGUF_TYPE_UINT32, int(dc["swa_window_size"])),
        ("dflash.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, swa_pattern)),
        ("dflash.attention.causal", GGUF_TYPE_BOOL, False),
        ("dflash.block_size", GGUF_TYPE_UINT32, int(dc["block_size"])),
        ("dflash.conv_kernel_size", GGUF_TYPE_UINT32, k_conv),
        ("dflash.conv_group_size", GGUF_TYPE_UINT32, g_conv),
        ("dflash.selector_rank", GGUF_TYPE_UINT32, sel_rank),
        ("dflash.selector_top_k", GGUF_TYPE_UINT32, int(dc["selector_top_k"])),
        ("dflash.logit_scale", GGUF_TYPE_FLOAT32, 1.0),
        ("dflash.target_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [int(x) for x in dc["target_layer_ids"]])),
        ("dflash.hyper_connection.count", GGUF_TYPE_UINT32, hc),
        ("dflash.hyper_connection.low_rank", GGUF_TYPE_UINT32, hc_lr),
        ("dflash.dmtp.t1_residual_rank", GGUF_TYPE_UINT32, t1_rank),
        ("dflash.dmtp.clip_mlp_output", GGUF_TYPE_FLOAT32, float(dc.get("clip_mlp_output") or 0.0)),
        ("dflash.dmtp.target_hidden_source", GGUF_TYPE_STRING, str(dc.get("target_hidden_source", "post_next_hc_mix"))),
        ("dflash.dmtp.mask_token_id", GGUF_TYPE_UINT32, int(dc.get("mask_token_id", 248280))),
    ]

    tok_raw_kvs = extract_tokenizer_raw_kvs(Path(args.tok_gguf))
    total_kvs = len(kvs) + len(tok_raw_kvs)

    hdr_buf = bytearray()
    hdr_buf += GGUF_MAGIC
    hdr_buf += struct.pack("<IQQ", GGUF_VERSION, len(tensors), total_kvs)
    for k, vt, v in kvs:
        hdr_buf += encode_kv(k, vt, v)
    for raw_kv in tok_raw_kvs:
        hdr_buf += raw_kv

    rel_offset = 0
    for name, ne, ggml_type, data in tensors:
        hdr_buf += pack_str(name)
        hdr_buf += struct.pack("<I", len(ne))
        for d in ne:
            hdr_buf += struct.pack("<Q", int(d))
        hdr_buf += struct.pack("<IQ", ggml_type, rel_offset)
        padded = ((len(data) + GGUF_ALIGN - 1) // GGUF_ALIGN) * GGUF_ALIGN
        rel_offset += padded

    rem = len(hdr_buf) % GGUF_ALIGN
    if rem:
        hdr_buf += b"\x00" * (GGUF_ALIGN - rem)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as out_f:
        out_f.write(hdr_buf)
        for _, _, _, data in tensors:
            out_f.write(data)
            r = len(data) % GGUF_ALIGN
            if r:
                out_f.write(b"\x00" * (GGUF_ALIGN - r))

    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Wrote {out_path} ({sz_mb:.2f} MiB, {len(tensors)} tensors, {total_kvs} KVs) "
        f"| 121/121 source tensors converted | HC={hc} lr={hc_lr} | T1_rank={t1_rank} | SWA={swa_pattern}"
    )


if __name__ == "__main__":
    main()
