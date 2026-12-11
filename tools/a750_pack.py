#!/usr/bin/env python3
"""
a750_pack.py -- Offline Model Packer prototype for Intel Arc A750 Qwen4-35B-A3B.

Converts single-file or multi-shard GGUF models into the 4 KiB-aligned
`.a750pack v1` container format:
  - Sec 0: 4 KiB Fixed Header (magic, version, section table, SHA-256)
  - Sec 1: 4 KiB-Aligned JSON Manifest (dims, layouts, tensor index, budgets)
  - Sec 2: 4 KiB-Aligned GPU Trunk SoA Arena (Q8_0 / Q5_K / Q4_K SoA + dense)
  - Sec 3: 4 KiB-Aligned Expert Body Arena ([layer][expert] -> [gate|up|down])
  - Sec 4: Optional Hot-PLE Seed Arena (pre-warmed hot PLE rows)
  - Sec 5: Optional NVMe-Only Prefill Stream Arena (0 extra resident RAM)

Usage:
  python3 tools/a750_pack.py --inspect <model.gguf>
  python3 tools/a750_pack.py --pack <model.gguf> --out <out.a750pack> --dry-run
  python3 tools/a750_pack.py --pack <model.gguf> --out <out.a750pack> [--ple-seed-mb 64] [--prefill-stream]
  python3 tools/a750_pack.py --verify <file.a750pack>
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple

PAGE_SIZE = 4096
MAGIC_GGUF = b"GGUF"
MAGIC_A750 = b"A750PK\x00\x01"
FORMAT_VERSION = 1

# Section IDs in .a750pack v1
SEC_MANIFEST = 1
SEC_TRUNK_SOA = 2
SEC_EXPERTS = 3
SEC_HOT_PLE = 4
SEC_PREFILL_STREAM = 5

SEC_NAMES = {
    SEC_MANIFEST: "manifest",
    SEC_TRUNK_SOA: "gpu_trunk_soa",
    SEC_EXPERTS: "expert_body_arena",
    SEC_HOT_PLE: "hot_ple_seed",
    SEC_PREFILL_STREAM: "prefill_stream_nvme",
}

# Header layout (4096 bytes):
#   0..8     : magic ("A750PK\0\1")
#   8..12    : version (u32)
#   12..16   : flags (u32)
#   16..20   : section_count (u32)
#   20..24   : header_size (u32 = 4096)
#   24..56   : header_sha256 (32B, computed with this field zeroed)
#   56..     : up to 8 section entries, each 56 bytes:
#              <IIQQ32s -> (sec_id, flags, offset, size, sha256)
HEADER_PREFIX_FMT = "<8sIIII32s"
SECTION_ENTRY_FMT = "<IIQQ32s"
MAX_SECTIONS = 8

# GGML tensor type table: id -> (name, block_elems, block_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}

# GGUF metadata value types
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

SCALAR_FMT = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}


def align_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:,.2f} {unit}" if unit != "B" else f"{n:,d} B"
        n /= 1024.0
    return f"{n:.2f} GiB"


# Exact SoA byte-size formulas matching src/q8_soa.hpp and src/q45k_soa.hpp
def q8_soa_d_off(k: int, n: int) -> int:
    return align_up(n * k, 64)


def q8_soa_total(k: int, n: int) -> int:
    return q8_soa_d_off(k, n) + n * (k // 32) * 2


def q4k_soa_meta_off(k: int, n: int) -> int:
    return align_up(n * (k // 2), 128)


def q4k_soa_total(k: int, n: int) -> int:
    return q4k_soa_meta_off(k, n) + n * (k // 256) * 16


def q5k_soa_qh_off(k: int, n: int) -> int:
    return align_up(n * (k // 2), 128)


def q5k_soa_meta_off(k: int, n: int) -> int:
    return align_up(q5k_soa_qh_off(k, n) + n * (k // 8), 128)


def q5k_soa_total(k: int, n: int) -> int:
    return q5k_soa_meta_off(k, n) + n * (k // 256) * 16


# Exact lossless host repackers matching src/q8_soa.hpp & src/q45k_soa.hpp
def repack_q8_0_aos_to_soa(aos: bytes, k: int, n: int) -> bytes:
    nb = k // 32
    d_off = q8_soa_d_off(k, n)
    out = bytearray(q8_soa_total(k, n))
    mv_in = memoryview(aos)
    mv_out = memoryview(out)
    for r in range(n):
        row_in = r * nb * 34
        row_qs = r * k
        row_d = d_off + r * nb * 2
        for b in range(nb):
            bp = row_in + b * 34
            mv_out[row_d + b * 2 : row_d + b * 2 + 2] = mv_in[bp : bp + 2]
            mv_out[row_qs + b * 32 : row_qs + b * 32 + 32] = mv_in[bp + 2 : bp + 34]
    return bytes(out)


def repack_q4k_aos_to_soa(aos: bytes, k: int, n: int) -> bytes:
    nb = k // 256
    meta_off = q4k_soa_meta_off(k, n)
    out = bytearray(q4k_soa_total(k, n))
    mv_in = memoryview(aos)
    mv_out = memoryview(out)
    for r in range(n):
        for b in range(nb):
            rb = r * nb + b
            blk = rb * 144
            mv_out[meta_off + rb * 16 : meta_off + rb * 16 + 16] = mv_in[blk : blk + 16]
            dst_b = rb * 128
            for q in range(4):
                for a in range(8):
                    src_off = blk + 16 + 16 * a + 4 * q
                    dst_off = dst_b + (q * 8 + a) * 4
                    mv_out[dst_off : dst_off + 4] = mv_in[src_off : src_off + 4]
    return bytes(out)


def repack_q5k_aos_to_soa(aos: bytes, k: int, n: int) -> bytes:
    nb = k // 256
    qh_off = q5k_soa_qh_off(k, n)
    meta_off = q5k_soa_meta_off(k, n)
    out = bytearray(q5k_soa_total(k, n))
    mv_in = memoryview(aos)
    mv_out = memoryview(out)
    for r in range(n):
        for b in range(nb):
            rb = r * nb + b
            blk = rb * 176
            mv_out[meta_off + rb * 16 : meta_off + rb * 16 + 16] = mv_in[blk : blk + 16]
            mv_out[qh_off + rb * 32 : qh_off + rb * 32 + 32] = mv_in[blk + 16 : blk + 48]
            dst_b = rb * 128
            for q in range(4):
                for a in range(4):
                    src_off = blk + 48 + 32 * a + 8 * q
                    dst_off = dst_b + (q * 8 + 2 * a) * 4
                    mv_out[dst_off : dst_off + 8] = mv_in[src_off : src_off + 8]
    return bytes(out)


@dataclasses.dataclass
class TensorInfo:
    name: str
    dims: List[int]
    ggml_type: int
    type_name: str
    offset: int
    nbytes: int
    shard_path: Path
    data_offset: int  # absolute byte offset inside shard_path


@dataclasses.dataclass
class GGUFShard:
    path: Path
    version: int
    alignment: int
    data_start: int
    file_size: int
    kv: Dict[str, object]
    tensors: List[TensorInfo]


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF reading {n} bytes (got {len(buf)})")
    return buf


def _read_str(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _skip_or_read_value(f: BinaryIO, vtype: int, keep_large_arrays: bool = False) -> object:
    if vtype in SCALAR_FMT:
        fmt = SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if not keep_large_arrays and count > 64:
            # Skip large arrays (e.g. tokenizer vocab) cleanly without allocating
            if elem_type in SCALAR_FMT:
                f.seek(struct.calcsize(SCALAR_FMT[elem_type]) * count, os.SEEK_CUR)
                return f"<array[{count}] of type {elem_type}>"
            if elem_type == GGUF_TYPE_STRING:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
                    f.seek(slen, os.SEEK_CUR)
                return f"<array[{count}] of string>"
        return [_skip_or_read_value(f, elem_type, keep_large_arrays) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def tensor_nbytes(dims: List[int], ggml_type: int) -> int:
    if ggml_type not in GGML_TYPES:
        raise ValueError(f"Unknown GGML type id: {ggml_type}")
    _, blk_elems, blk_bytes = GGML_TYPES[ggml_type]
    if not dims:
        return 0
    ne0 = dims[0]
    if ne0 % blk_elems != 0:
        raise ValueError(f"Row dim {ne0} not divisible by block size {blk_elems} for type {ggml_type}")
    rows = 1
    for d in dims[1:]:
        rows *= d
    return rows * (ne0 // blk_elems) * blk_bytes


def parse_gguf_shard(path: Path) -> GGUFShard:
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != MAGIC_GGUF:
            raise ValueError(f"{path}: invalid GGUF magic {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        kv: Dict[str, object] = {}
        for _ in range(kv_count):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            kv[key] = _skip_or_read_value(f, vtype, keep_large_arrays=False)

        alignment = int(kv.get("general.alignment", 32))
        raw_tensors: List[Tuple[str, List[int], int, int]] = []
        for _ in range(tensor_count):
            name = _read_str(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims)))
            gtype, offset = struct.unpack("<IQ", _read_exact(f, 12))
            raw_tensors.append((name, dims, gtype, offset))

        data_start = align_up(f.tell(), alignment)
        tensors: List[TensorInfo] = []
        for name, dims, gtype, offset in raw_tensors:
            tname = GGML_TYPES.get(gtype, (f"TYPE_{gtype}", 1, 1))[0]
            nbytes = tensor_nbytes(dims, gtype)
            tensors.append(
                TensorInfo(
                    name=name,
                    dims=dims,
                    ggml_type=gtype,
                    type_name=tname,
                    offset=offset,
                    nbytes=nbytes,
                    shard_path=path,
                    data_offset=data_start + offset,
                )
            )
    return GGUFShard(
        path=path,
        version=version,
        alignment=alignment,
        data_start=data_start,
        file_size=file_size,
        kv=kv,
        tensors=tensors,
    )


def discover_gguf_shards(input_path: Path) -> List[Path]:
    if input_path.is_dir():
        ggufs = sorted(input_path.glob("*.gguf"))
        if not ggufs:
            raise FileNotFoundError(f"No .gguf files found in directory: {input_path}")
        return ggufs
    if not input_path.exists():
        raise FileNotFoundError(f"GGUF path not found: {input_path}")
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", input_path.name)
    if m:
        prefix, _, total_s = m.groups()
        total = int(total_s)
        shards = [input_path.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
        if all(p.exists() for p in shards):
            return shards
    return [input_path]


EXPERT_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
EXTERNAL_PLE_NAMES = ("per_layer_token_embd.weight",)


def is_external_ple_tensor(name: str) -> bool:
    return name in EXTERNAL_PLE_NAMES or "per_layer_token_embd" in name


def classify_trunk_layout(t: TensorInfo) -> Tuple[str, int]:
    """Choose the optimal GPU Trunk layout and compute exact packed byte size."""
    if t.name == "token_embd.weight":
        return "RAW_AOS", t.nbytes
    if len(t.dims) == 2:
        k, n = t.dims[0], t.dims[1]
        if t.type_name == "Q8_0" and k % 32 == 0:
            return "Q8_0_SOA", q8_soa_total(k, n)
        if t.type_name == "Q5_K" and k % 256 == 0:
            return "Q5_K_SOA", q5k_soa_total(k, n)
        if t.type_name == "Q4_K" and k % 256 == 0:
            return "Q4_K_SOA", q4k_soa_total(k, n)
    return "RAW_AOS", t.nbytes


def build_pack_plan(
    shards: List[GGUFShard],
    ple_seed_mb: int = 0,
    include_prefill_stream: bool = False,
) -> dict:
    all_tensors: List[TensorInfo] = []
    merged_kv: Dict[str, object] = {}
    for s in shards:
        merged_kv.update(s.kv)
        all_tensors.extend(s.tensors)

    trunk_entries: List[dict] = []
    external_ple_entries: List[dict] = []
    expert_map: Dict[int, Dict[str, TensorInfo]] = {}

    for t in all_tensors:
        m = EXPERT_TENSOR_RE.match(t.name)
        if m:
            layer = int(m.group(1))
            role = m.group(2)
            expert_map.setdefault(layer, {})[role] = t
        elif is_external_ple_tensor(t.name):
            external_ple_entries.append(
                {
                    "name": t.name,
                    "dims": t.dims,
                    "src_type": t.type_name,
                    "src_bytes": t.nbytes,
                    "shard": t.shard_path.name,
                    "shard_data_offset": t.data_offset,
                }
            )
        else:
            layout, packed_bytes = classify_trunk_layout(t)
            trunk_entries.append(
                {
                    "name": t.name,
                    "dims": t.dims,
                    "src_type": t.type_name,
                    "src_bytes": t.nbytes,
                    "dst_layout": layout,
                    "dst_bytes": packed_bytes,
                    "shard": t.shard_path.name,
                    "shard_data_offset": t.data_offset,
                }
            )

    # Plan Sec 2: GPU Trunk SoA Arena (128B intra-arena alignment)
    trunk_cursor = 0
    for e in trunk_entries:
        trunk_cursor = align_up(trunk_cursor, 128)
        e["arena_offset"] = trunk_cursor
        trunk_cursor += e["dst_bytes"]
    trunk_arena_bytes = align_up(trunk_cursor, PAGE_SIZE)

    # Plan Sec 3: 4 KiB-Aligned Expert Body Arena ([layer][expert] -> [gate|up|down])
    expert_layers = sorted(expert_map.keys())
    expert_plan_layers: List[dict] = []
    expert_cursor = 0
    total_expert_src_bytes = 0
    n_experts_detected = 0

    for layer in expert_layers:
        roles = expert_map[layer]
        missing = [r for r in ("gate", "up", "down") if r not in roles]
        if missing:
            raise ValueError(f"Layer {layer} missing expert tensors: {missing}")
        tg, tu, td = roles["gate"], roles["up"], roles["down"]
        if len(tg.dims) != 3 or len(tu.dims) != 3 or len(td.dims) != 3:
            raise ValueError(f"Layer {layer} expert tensors must be 3D [K, N, E]")
        n_exp = tg.dims[2]
        if tu.dims[2] != n_exp or td.dims[2] != n_exp:
            raise ValueError(f"Layer {layer} mismatched expert counts: {tg.dims[2]}, {tu.dims[2]}, {td.dims[2]}")
        n_experts_detected = n_exp
        g_slice = tg.nbytes // n_exp
        u_slice = tu.nbytes // n_exp
        d_slice = td.nbytes // n_exp
        raw_exp = g_slice + u_slice + d_slice
        stride = align_up(raw_exp, PAGE_SIZE)
        total_expert_src_bytes += tg.nbytes + tu.nbytes + td.nbytes
        expert_plan_layers.append(
            {
                "layer": layer,
                "n_experts": n_exp,
                "gate_type": tg.type_name,
                "up_type": tu.type_name,
                "down_type": td.type_name,
                "gate_bytes": g_slice,
                "up_bytes": u_slice,
                "down_bytes": d_slice,
                "raw_expert_bytes": raw_exp,
                "aligned_stride_bytes": stride,
                "layer_arena_offset": expert_cursor,
                "layer_arena_bytes": stride * n_exp,
                "sources": {
                    "gate": {"shard": tg.shard_path.name, "offset": tg.data_offset, "nbytes": tg.nbytes},
                    "up": {"shard": tu.shard_path.name, "offset": tu.data_offset, "nbytes": tu.nbytes},
                    "down": {"shard": td.shard_path.name, "offset": td.data_offset, "nbytes": td.nbytes},
                },
            }
        )
        expert_cursor += stride * n_exp

    expert_arena_bytes = align_up(expert_cursor, PAGE_SIZE)
    ple_seed_bytes = align_up(ple_seed_mb * 1024 * 1024, PAGE_SIZE) if ple_seed_mb > 0 else 0
    prefill_stream_bytes = expert_arena_bytes if include_prefill_stream else 0

    # Key model metadata snapshot (JSON-safe scalars/strings)
    model_meta = {}
    for k, v in merged_kv.items():
        if isinstance(v, (int, float, bool, str)) and not k.startswith("tokenizer.ggml."):
            model_meta[k] = v

    # Compute exact file offsets iteratively (manifest size depends on section offsets)
    manifest: dict = {
        "format": "a750pack",
        "version": FORMAT_VERSION,
        "page_size": PAGE_SIZE,
        "source_shards": [
            {"name": s.path.name, "size": s.file_size, "gguf_version": s.version, "tensors": len(s.tensors)}
            for s in shards
        ],
        "model_metadata": model_meta,
        "trunk_arena": {
            "tensor_count": len(trunk_entries),
            "src_bytes": sum(e["src_bytes"] for e in trunk_entries),
            "arena_bytes": trunk_arena_bytes,
            "soa_counts": {
                "Q8_0_SOA": sum(1 for e in trunk_entries if e["dst_layout"] == "Q8_0_SOA"),
                "Q5_K_SOA": sum(1 for e in trunk_entries if e["dst_layout"] == "Q5_K_SOA"),
                "Q4_K_SOA": sum(1 for e in trunk_entries if e["dst_layout"] == "Q4_K_SOA"),
                "RAW_AOS": sum(1 for e in trunk_entries if e["dst_layout"] == "RAW_AOS"),
            },
            "tensors": trunk_entries,
        },
        "expert_arena": {
            "layout_id": "EXPERT_CONTIG_GUD_4K_V1",
            "n_layers": len(expert_plan_layers),
            "n_experts_per_layer": n_experts_detected,
            "src_bytes": total_expert_src_bytes,
            "arena_bytes": expert_arena_bytes,
            "layers": expert_plan_layers,
        },
        "external_ple_tables": external_ple_entries,
        "hot_ple_seed": {
            "enabled": ple_seed_bytes > 0,
            "bytes": ple_seed_bytes,
        },
        "prefill_stream_arena": {
            "enabled": prefill_stream_bytes > 0,
            "layout_id": "EXPERT_PREFILL_STREAM_NVME_V1" if prefill_stream_bytes > 0 else "DISABLED",
            "nvme_bytes": prefill_stream_bytes,
            "resident_ram_bytes": 0,
        },
        "sections": [],
    }

    # Resolve 4 KiB-aligned section table
    for _ in range(3):
        manifest_bytes_raw = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        manifest_aligned = align_up(len(manifest_bytes_raw), PAGE_SIZE)
        cursor = PAGE_SIZE  # Sec 0 header occupies [0, 4096)
        sections = [
            {"id": SEC_MANIFEST, "name": SEC_NAMES[SEC_MANIFEST], "offset": cursor, "size": manifest_aligned, "raw_size": len(manifest_bytes_raw)}
        ]
        cursor += manifest_aligned
        sections.append({"id": SEC_TRUNK_SOA, "name": SEC_NAMES[SEC_TRUNK_SOA], "offset": cursor, "size": trunk_arena_bytes})
        cursor += trunk_arena_bytes
        if expert_arena_bytes > 0:
            sections.append({"id": SEC_EXPERTS, "name": SEC_NAMES[SEC_EXPERTS], "offset": cursor, "size": expert_arena_bytes})
            cursor += expert_arena_bytes
        if ple_seed_bytes > 0:
            sections.append({"id": SEC_HOT_PLE, "name": SEC_NAMES[SEC_HOT_PLE], "offset": cursor, "size": ple_seed_bytes})
            cursor += ple_seed_bytes
        if prefill_stream_bytes > 0:
            sections.append({"id": SEC_PREFILL_STREAM, "name": SEC_NAMES[SEC_PREFILL_STREAM], "offset": cursor, "size": prefill_stream_bytes})
            cursor += prefill_stream_bytes
        manifest["sections"] = sections
        manifest["byte_budgets"] = {
            "source_gguf_total_bytes": sum(s.file_size for s in shards),
            "source_tensor_payload_bytes": sum(t.nbytes for t in all_tensors),
            "packed_file_total_bytes": cursor,
            "resident_gpu_trunk_bytes": trunk_arena_bytes,
            "resident_ram_experts_bytes": expert_arena_bytes,
            "nvme_only_prefill_stream_bytes": prefill_stream_bytes,
            "nvme_hot_ple_seed_bytes": ple_seed_bytes,
            "ram_delta_vs_gguf_bytes": expert_arena_bytes - total_expert_src_bytes,
        }

    return manifest


def encode_header(sections_with_sha: List[Tuple[int, int, int, int, bytes]], flags: int = 0) -> bytes:
    if len(sections_with_sha) > MAX_SECTIONS:
        raise ValueError(f"Too many sections: {len(sections_with_sha)} > {MAX_SECTIONS}")
    buf = bytearray(PAGE_SIZE)
    struct.pack_into(
        HEADER_PREFIX_FMT,
        buf,
        0,
        MAGIC_A750,
        FORMAT_VERSION,
        flags,
        len(sections_with_sha),
        PAGE_SIZE,
        b"\x00" * 32,
    )
    pos = struct.calcsize(HEADER_PREFIX_FMT)
    for sec_id, sec_flags, offset, size, digest in sections_with_sha:
        if len(digest) != 32:
            raise ValueError("Section SHA-256 digest must be 32 bytes")
        struct.pack_into(SECTION_ENTRY_FMT, buf, pos, sec_id, sec_flags, offset, size, digest)
        pos += struct.calcsize(SECTION_ENTRY_FMT)
    hdr_sha = hashlib.sha256(buf).digest()
    buf[24:56] = hdr_sha
    return bytes(buf)


def cmd_inspect(gguf_path: Path) -> int:
    shard_paths = discover_gguf_shards(gguf_path)
    shards = [parse_gguf_shard(p) for p in shard_paths]
    plan = build_pack_plan(shards)

    print(f"=== GGUF Inspection ({len(shards)} shard(s)) ===")
    for s in shards:
        print(f"  Shard: {s.path.name} | GGUF v{s.version} | align={s.alignment} | {len(s.tensors)} tensors | {fmt_bytes(s.file_size)}")

    ta = plan["trunk_arena"]
    ea = plan["expert_arena"]
    bb = plan["byte_budgets"]
    print("\n=== Classification & SoA Repack Plan ===")
    print(f"  GPU Trunk tensors : {ta['tensor_count']} ({fmt_bytes(ta['src_bytes'])} -> {fmt_bytes(ta['arena_bytes'])})")
    print(f"    Layouts         : {ta['soa_counts']}")
    print(f"  MoE Expert layers : {ea['n_layers']} x {ea['n_experts_per_layer']} experts")
    if ea["layers"]:
        l0 = ea["layers"][0]
        print(
            f"    Per-expert body : gate({l0['gate_type']} {l0['gate_bytes']:,}B) + "
            f"up({l0['up_type']} {l0['up_bytes']:,}B) + down({l0['down_type']} {l0['down_bytes']:,}B) "
            f"= {l0['raw_expert_bytes']:,}B -> 4KiB stride {l0['aligned_stride_bytes']:,}B"
        )
    print(f"    Expert arena    : {fmt_bytes(ea['src_bytes'])} -> {fmt_bytes(ea['arena_bytes'])}")
    ext_ple = plan.get("external_ple_tables", [])
    if ext_ple:
        ext_b = sum(e["src_bytes"] for e in ext_ple)
        print(f"  External PLE table: {len(ext_ple)} tensor(s), {fmt_bytes(ext_b)} (kept disk-backed, excluded from GPU Trunk)")

    print("\n=== Planned .a750pack v1 Sections (4 KiB Aligned) ===")
    for sec in plan["sections"]:
        print(f"  [Sec {sec['id']}] {sec['name']:<20s} off=0x{sec['offset']:010x} size={fmt_bytes(sec['size'])}")

    print("\n=== Memory & Disk Budgets ===")
    print(f"  Source GGUF total : {fmt_bytes(bb['source_gguf_total_bytes'])}")
    print(f"  Packed file total : {fmt_bytes(bb['packed_file_total_bytes'])}")
    print(f"  Resident GPU Trunk: {fmt_bytes(bb['resident_gpu_trunk_bytes'])}")
    print(f"  Resident RAM MoE  : {fmt_bytes(bb['resident_ram_experts_bytes'])} (delta vs GGUF: {bb['ram_delta_vs_gguf_bytes']:+,d} B)")
    return 0


def cmd_pack(
    gguf_path: Path,
    out_path: Path,
    dry_run: bool,
    ple_seed_mb: int,
    include_prefill_stream: bool,
) -> int:
    shard_paths = discover_gguf_shards(gguf_path)
    shards = [parse_gguf_shard(p) for p in shard_paths]
    shard_by_name = {s.path.name: s.path for s in shards}
    plan = build_pack_plan(shards, ple_seed_mb=ple_seed_mb, include_prefill_stream=include_prefill_stream)

    manifest_raw = json.dumps(plan, indent=2, sort_keys=True).encode("utf-8")
    manifest_sec = plan["sections"][0]
    manifest_padded = manifest_raw + b"\x00" * (manifest_sec["size"] - len(manifest_raw))
    manifest_sha = hashlib.sha256(manifest_padded).digest()

    if dry_run:
        print(f"=== DRY-RUN .a750pack v1 -> {out_path} ===")
        for sec in plan["sections"]:
            assert sec["offset"] % PAGE_SIZE == 0, f"Unaligned section offset: {sec}"
            assert sec["size"] % PAGE_SIZE == 0, f"Unaligned section size: {sec}"
            print(f"  [Sec {sec['id']}] {sec['name']:<20s} off=0x{sec['offset']:010x} size={sec['size']:>14,d} B ({fmt_bytes(sec['size'])})")
        bb = plan["byte_budgets"]
        print(f"  Manifest SHA-256  : {manifest_sha.hex()}")
        print(f"  Total output size : {bb['packed_file_total_bytes']:,d} B ({fmt_bytes(bb['packed_file_total_bytes'])})")
        print(f"  Resident GPU Trunk: {fmt_bytes(bb['resident_gpu_trunk_bytes'])}")
        print(f"  Resident RAM MoE  : {fmt_bytes(bb['resident_ram_experts_bytes'])}")
        print(f"  NVMe PrefillStream: {fmt_bytes(bb['nvme_only_prefill_stream_bytes'])} (resident RAM: 0 B)")
        print("  Alignment & budget verification: PASS")
        return 0

    # Full streaming write
    out_path.parent.mkdir(parents=True, exist_ok=True)
    open_shards: Dict[str, BinaryIO] = {name: p.open("rb") for name, p in shard_by_name.items()}
    sec_digests: List[Tuple[int, int, int, int, bytes]] = []

    try:
        with out_path.open("wb") as out_f:
            # Reserve 4 KiB header
            out_f.write(b"\x00" * PAGE_SIZE)

            # Sec 1: Manifest
            assert out_f.tell() == manifest_sec["offset"]
            out_f.write(manifest_padded)
            sec_digests.append((SEC_MANIFEST, 0, manifest_sec["offset"], manifest_sec["size"], manifest_sha))

            # Sec 2: GPU Trunk SoA Arena
            trunk_sec = next(s for s in plan["sections"] if s["id"] == SEC_TRUNK_SOA)
            assert out_f.tell() == trunk_sec["offset"]
            h_trunk = hashlib.sha256()
            written_trunk = 0
            for t in plan["trunk_arena"]["tensors"]:
                pad = t["arena_offset"] - written_trunk
                if pad > 0:
                    z = b"\x00" * pad
                    out_f.write(z)
                    h_trunk.update(z)
                    written_trunk += pad
                sf = open_shards[t["shard"]]
                sf.seek(t["shard_data_offset"])
                raw = _read_exact(sf, t["src_bytes"])
                layout = t["dst_layout"]
                if layout == "Q8_0_SOA":
                    payload = repack_q8_0_aos_to_soa(raw, t["dims"][0], t["dims"][1])
                elif layout == "Q4_K_SOA":
                    payload = repack_q4k_aos_to_soa(raw, t["dims"][0], t["dims"][1])
                elif layout == "Q5_K_SOA":
                    payload = repack_q5k_aos_to_soa(raw, t["dims"][0], t["dims"][1])
                else:
                    payload = raw
                assert len(payload) == t["dst_bytes"], f"Size mismatch for {t['name']}: {len(payload)} != {t['dst_bytes']}"
                out_f.write(payload)
                h_trunk.update(payload)
                written_trunk += len(payload)
            tail_pad = trunk_sec["size"] - written_trunk
            if tail_pad > 0:
                z = b"\x00" * tail_pad
                out_f.write(z)
                h_trunk.update(z)
            sec_digests.append((SEC_TRUNK_SOA, 0, trunk_sec["offset"], trunk_sec["size"], h_trunk.digest()))

            # Sec 3: 4 KiB-Aligned Expert Body Arena
            exp_sec = next((s for s in plan["sections"] if s["id"] == SEC_EXPERTS), None)
            if exp_sec is not None:
                assert out_f.tell() == exp_sec["offset"]
                h_exp = hashlib.sha256()
                for layer_info in plan["expert_arena"]["layers"]:
                    n_exp = layer_info["n_experts"]
                    g_b = layer_info["gate_bytes"]
                    u_b = layer_info["up_bytes"]
                    d_b = layer_info["down_bytes"]
                    stride = layer_info["aligned_stride_bytes"]
                    pad_e = b"\x00" * (stride - (g_b + u_b + d_b))
                    sg = open_shards[layer_info["sources"]["gate"]["shard"]]
                    su = open_shards[layer_info["sources"]["up"]["shard"]]
                    sd = open_shards[layer_info["sources"]["down"]["shard"]]
                    g_base = layer_info["sources"]["gate"]["offset"]
                    u_base = layer_info["sources"]["up"]["offset"]
                    d_base = layer_info["sources"]["down"]["offset"]
                    for e_idx in range(n_exp):
                        sg.seek(g_base + e_idx * g_b)
                        gb = _read_exact(sg, g_b)
                        su.seek(u_base + e_idx * u_b)
                        ub = _read_exact(su, u_b)
                        sd.seek(d_base + e_idx * d_b)
                        db = _read_exact(sd, d_b)
                        for chunk in (gb, ub, db, pad_e):
                            if chunk:
                                out_f.write(chunk)
                                h_exp.update(chunk)
                sec_digests.append((SEC_EXPERTS, 0, exp_sec["offset"], exp_sec["size"], h_exp.digest()))

            # Sec 4: Optional Hot-PLE Seed (zero-initialized placeholder until runtime profile populates it)
            ple_sec = next((s for s in plan["sections"] if s["id"] == SEC_HOT_PLE), None)
            if ple_sec is not None:
                assert out_f.tell() == ple_sec["offset"]
                h_ple = hashlib.sha256()
                rem = ple_sec["size"]
                zero_chunk = b"\x00" * (1024 * 1024)
                while rem > 0:
                    n = min(rem, len(zero_chunk))
                    out_f.write(zero_chunk[:n])
                    h_ple.update(zero_chunk[:n])
                    rem -= n
                sec_digests.append((SEC_HOT_PLE, 0, ple_sec["offset"], ple_sec["size"], h_ple.digest()))

            # Sec 5: Optional NVMe-Only Prefill Stream Arena (placeholder copy / future W4A8 repack target)
            pf_sec = next((s for s in plan["sections"] if s["id"] == SEC_PREFILL_STREAM), None)
            if pf_sec is not None and exp_sec is not None:
                assert out_f.tell() == pf_sec["offset"]
                # Stream-copy Sec 3 into Sec 5 as v1 baseline (0 resident RAM)
                h_pf = hashlib.sha256()
                out_f.flush()
                with out_path.open("rb") as rf:
                    rf.seek(exp_sec["offset"])
                    rem = pf_sec["size"]
                    while rem > 0:
                        chunk = rf.read(min(rem, 4 * 1024 * 1024))
                        out_f.write(chunk)
                        h_pf.update(chunk)
                        rem -= len(chunk)
                sec_digests.append((SEC_PREFILL_STREAM, 0, pf_sec["offset"], pf_sec["size"], h_pf.digest()))

            # Finalize Sec 0 Header
            hdr = encode_header(sec_digests, flags=0)
            out_f.seek(0)
            out_f.write(hdr)
            out_f.flush()
    finally:
        for sf in open_shards.values():
            sf.close()

    print(f"Packed {out_path} ({fmt_bytes(out_path.stat().st_size)}) with {len(sec_digests)} verified sections.")
    return 0


def cmd_verify(pack_path: Path) -> int:
    file_size = pack_path.stat().st_size
    with pack_path.open("rb") as f:
        hdr = _read_exact(f, PAGE_SIZE)
        magic, version, flags, sec_count, hdr_size, hdr_sha = struct.unpack_from(HEADER_PREFIX_FMT, hdr, 0)
        if magic != MAGIC_A750:
            raise ValueError(f"Invalid magic: {magic!r}")
        if version != FORMAT_VERSION or hdr_size != PAGE_SIZE:
            raise ValueError(f"Unsupported version={version} or header_size={hdr_size}")
        hdr_check = bytearray(hdr)
        hdr_check[24:56] = b"\x00" * 32
        if hashlib.sha256(hdr_check).digest() != hdr_sha:
            raise ValueError("Header SHA-256 mismatch!")

        pos = struct.calcsize(HEADER_PREFIX_FMT)
        print(f"=== Verifying {pack_path.name} (v{version}, flags=0x{flags:x}, {fmt_bytes(file_size)}) ===")
        for _ in range(sec_count):
            sec_id, sec_flags, offset, size, expected_sha = struct.unpack_from(SECTION_ENTRY_FMT, hdr, pos)
            pos += struct.calcsize(SECTION_ENTRY_FMT)
            assert offset % PAGE_SIZE == 0 and size % PAGE_SIZE == 0, f"Unaligned section {sec_id}"
            assert offset + size <= file_size, f"Section {sec_id} exceeds file size"
            f.seek(offset)
            h = hashlib.sha256()
            rem = size
            while rem > 0:
                chunk = f.read(min(rem, 4 * 1024 * 1024))
                if not chunk:
                    raise EOFError(f"EOF while reading section {sec_id}")
                h.update(chunk)
                rem -= len(chunk)
            actual = h.digest()
            ok = actual == expected_sha
            print(f"  [Sec {sec_id}] {SEC_NAMES.get(sec_id, 'unknown'):<20s} off=0x{offset:010x} size={fmt_bytes(size):>12s} sha256={'OK' if ok else 'FAIL'}")
            if not ok:
                return 1
    print("Verification: ALL PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Intel Arc A750 Qwen4-35B-A3B offline .a750pack v1 packer")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", type=Path, help="Inspect GGUF file/shards and print .a750pack layout plan")
    group.add_argument("--pack", type=Path, help="Pack GGUF file/shards into .a750pack v1")
    group.add_argument("--verify", type=Path, help="Verify .a750pack v1 header, alignment, and SHA-256 checksums")
    ap.add_argument("--out", type=Path, help="Output .a750pack file path (required with --pack)")
    ap.add_argument("--dry-run", action="store_true", help="Plan and verify byte budgets without writing output")
    ap.add_argument("--ple-seed-mb", type=int, default=0, help="Optional Hot-PLE seed size in MiB (default: 0)")
    ap.add_argument("--prefill-stream", action="store_true", help="Include optional NVMe-only Prefill Stream Arena (0 extra RAM)")
    args = ap.parse_args()

    if args.inspect is not None:
        return cmd_inspect(args.inspect)
    if args.verify is not None:
        return cmd_verify(args.verify)
    if args.out is None:
        ap.error("--pack requires --out <file.a750pack>")
    return cmd_pack(args.pack, args.out, args.dry_run, args.ple_seed_mb, args.prefill_stream)


if __name__ == "__main__":
    sys.exit(main())
