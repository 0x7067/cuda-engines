#!/usr/bin/env python3
"""Convert and compose Muse-Glimmer LoRA adapters into fused-Q4_U F16 GGUFs.

glimmer-turbo's fused Q4_U LoRA path (glimmer-lora.patch / glimmer-prefill-fast.patch)
accepts a single F16 GGUF adapter whose per-tensor ranks are even and <= 32, and
requires all matrices in a fused projection group (attn_{q,k,v,gate} or ffn_{gate,up})
to share the same rank when all have LoRAs attached.

This tool:
  - converts HuggingFace PEFT safetensors adapters (BF16/F16/F32) to F16 GGUF LoRAs
    with even-rank zero padding, and
  - algebraically composes multiple GGUF and/or safetensors LoRAs (delta W = sum_i s_i B_i A_i)
    into one F16 GGUF LoRA that stays on the fused Q4_U kernel path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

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
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

U4_MAX_LORA_RANK = 32

# Mapping from HF Muse-Glimmer submodule suffix to llama.cpp GGUF tensor base name.
HF_MODULE_MAP = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.gate_proj": "attn_gate",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}

FUSED_GROUPS = (
    ("attn_q", "attn_k", "attn_v", "attn_gate"),
    ("ffn_gate", "ffn_up"),
)

_HF_KEY_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.((?:self_attn|mlp)\.[a-z_]+)\.(lora_[AB])\.weight$"
)
_GGUF_KEY_RE = re.compile(
    r"^(blk\.(\d+)\.([a-z_]+)\.weight)\.(lora_[ab])$"
)


@dataclass
class LoraPair:
    """Single target tensor's LoRA matrices in row-major FP16 bytes.

    a_bytes: rank * in_features F16 values (GGML dims: (in_features, rank))
    b_bytes: out_features * rank F16 values (GGML dims: (rank, out_features))
    """
    in_features: int
    out_features: int
    rank: int
    a_bytes: bytes
    b_bytes: bytes


def _bf16_bytes_to_f32(raw: bytes) -> List[float]:
    n = len(raw) // 2
    u16 = struct.unpack(f"<{n}H", raw)
    u32 = struct.pack(f"<{n}I", *(v << 16 for v in u16))
    return list(struct.unpack(f"<{n}f", u32))


def _f32_to_f16_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def _scale_f16_bytes(raw: bytes, scale: float) -> bytes:
    if scale == 1.0:
        return raw
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}e", raw)
    return struct.pack(f"<{n}e", *(v * scale for v in vals))


def _raw_to_f16_bytes(raw: bytes, dtype: str, scale: float = 1.0) -> bytes:
    if dtype == "F16":
        return _scale_f16_bytes(raw, scale)
    if dtype == "F32":
        n = len(raw) // 4
        vals = struct.unpack(f"<{n}f", raw)
        if scale != 1.0:
            vals = [v * scale for v in vals]
        return _f32_to_f16_bytes(vals)
    if dtype == "BF16":
        vals = _bf16_bytes_to_f32(raw)
        if scale != 1.0:
            vals = [v * scale for v in vals]
        return _f32_to_f16_bytes(vals)
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def load_safetensors_lora(
    path: Path,
    alpha: Optional[float] = None,
    user_scale: float = 1.0,
) -> Tuple[Dict[str, LoraPair], str]:
    """Fold PEFT scaling (including rank-stabilized LoRA) and user scale into B."""
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"{path}: truncated safetensors header")
    hlen, = struct.unpack_from("<Q", data, 0)
    header = json.loads(data[8:8 + hlen])
    body = memoryview(data)[8 + hlen:]

    cfg_path = path.parent / "adapter_config.json"
    if not cfg_path.exists():
        cfg_path = path.parent / "meta.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    for key in ("use_dora", "fan_in_fan_out", "alpha_pattern", "lora_bias", "use_qalora"):
        if cfg.get(key):
            raise ValueError(f"{path}: unsupported adapter option {key}")
    if alpha is None and cfg.get("lora_alpha") is not None:
        alpha = float(cfg["lora_alpha"])
    rank_stabilized = cfg.get("use_rslora", False)
    if rank_stabilized and alpha is None:
        raise ValueError(f"{path}: rank-stabilized LoRA needs lora_alpha or --alpha")

    grouped: Dict[str, Dict[str, Tuple[str, List[int], bytes]]] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        m = _HF_KEY_RE.search(key)
        if not m:
            raise ValueError(f"{path}: unrecognized safetensors key: {key}")
        layer, mod, which = int(m.group(1)), m.group(2), m.group(3)
        gguf_mod = HF_MODULE_MAP.get(mod)
        if gguf_mod is None:
            raise ValueError(f"{path}: unsupported module {mod!r} in {key}")
        base = f"blk.{layer}.{gguf_mod}.weight"
        start, end = info["data_offsets"]
        raw = bytes(body[start:end])
        grouped.setdefault(base, {})[which] = (info["dtype"], list(info["shape"]), raw)

    pairs: Dict[str, LoraPair] = {}
    for base, parts in sorted(grouped.items()):
        if "lora_A" not in parts or "lora_B" not in parts:
            raise ValueError(f"{path}: incomplete LoRA pair for {base}")
        a_dt, a_sh, a_raw = parts["lora_A"]
        b_dt, b_sh, b_raw = parts["lora_B"]
        if len(a_sh) != 2 or len(b_sh) != 2 or a_sh[0] != b_sh[1]:
            raise ValueError(f"{path}: incompatible shapes for {base}: A={a_sh}, B={b_sh}")
        rank, in_f = a_sh[0], a_sh[1]
        out_f = b_sh[0]
        if rank <= 0:
            raise ValueError(f"{path}: empty LoRA rank for {base}")
        divisor = math.sqrt(rank) if rank_stabilized else rank
        eff_scale = user_scale if alpha is None else (alpha / divisor) * user_scale
        pairs[base] = LoraPair(
            in_features=in_f,
            out_features=out_f,
            rank=rank,
            a_bytes=_raw_to_f16_bytes(a_raw, a_dt, 1.0),
            b_bytes=_raw_to_f16_bytes(b_raw, b_dt, eff_scale),
        )
    return pairs, "muse-glimmer"


def _read_gguf_str(f) -> str:
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def _read_gguf_val(f, vtype: int):
    scalar = {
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
    if vtype in scalar:
        fmt = scalar[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        et, cnt = struct.unpack("<IQ", f.read(12))
        return [_read_gguf_val(f, et) for _ in range(cnt)]
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def load_gguf_lora(path: Path, user_scale: float = 1.0) -> Tuple[Dict[str, LoraPair], str]:
    """Load an existing GGUF LoRA and fold alpha/rank * user_scale into B."""
    with path.open("rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != GGUF_MAGIC or version != GGUF_VERSION:
            raise ValueError(f"{path}: unsupported GGUF magic/version ({magic!r}, {version})")
        kv: Dict[str, object] = {}
        for _ in range(n_kv):
            k = _read_gguf_str(f)
            vt, = struct.unpack("<I", f.read(4))
            kv[k] = _read_gguf_val(f, vt)

        if kv.get("general.type") != "adapter" or kv.get("adapter.type") != "lora":
            raise ValueError(f"{path}: not a GGUF LoRA adapter")
        arch = str(kv.get("general.architecture", "muse-glimmer"))
        alpha = float(kv.get("adapter.lora.alpha", 0.0))
        align = int(kv.get("general.alignment", GGUF_ALIGNMENT))

        infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ttype, offset))

        data_start = (f.tell() + align - 1) // align * align
        dtype_map = {GGML_TYPE_F32: ("F32", 4), GGML_TYPE_F16: ("F16", 2), GGML_TYPE_BF16: ("BF16", 2)}

        grouped: Dict[str, Dict[str, Tuple[str, Tuple[int, ...], bytes]]] = {}
        for name, dims, ttype, offset in infos:
            m = _GGUF_KEY_RE.match(name)
            if not m:
                raise ValueError(f"{path}: unrecognized GGUF LoRA tensor: {name}")
            if ttype not in dtype_map:
                raise ValueError(f"{path}: unsupported ggml type {ttype} for {name}")
            dt_str, elem_bytes = dtype_map[ttype]
            n_elems = math.prod(dims)
            f.seek(data_start + offset)
            raw = f.read(n_elems * elem_bytes)
            grouped.setdefault(m.group(1), {})[m.group(4)] = (dt_str, dims, raw)

    pairs: Dict[str, LoraPair] = {}
    for base, parts in sorted(grouped.items()):
        if "lora_a" not in parts or "lora_b" not in parts:
            raise ValueError(f"{path}: incomplete LoRA pair for {base}")
        a_dt, a_dims, a_raw = parts["lora_a"]
        b_dt, b_dims, b_raw = parts["lora_b"]
        if len(a_dims) != 2 or len(b_dims) != 2 or a_dims[1] != b_dims[0]:
            raise ValueError(f"{path}: incompatible dims for {base}: A={a_dims}, B={b_dims}")
        in_f, rank = a_dims[0], a_dims[1]
        out_f = b_dims[1]
        eff_scale = (alpha / rank) * user_scale if alpha != 0.0 else user_scale
        pairs[base] = LoraPair(
            in_features=in_f,
            out_features=out_f,
            rank=rank,
            a_bytes=_raw_to_f16_bytes(a_raw, a_dt, 1.0),
            b_bytes=_raw_to_f16_bytes(b_raw, b_dt, eff_scale),
        )
    return pairs, arch


def load_adapter(path: Path, alpha: Optional[float] = None, scale: float = 1.0) -> Tuple[Dict[str, LoraPair], str]:
    if path.suffix == ".gguf":
        if alpha is not None:
            raise ValueError(f"--alpha override is only for safetensors inputs, not {path}")
        return load_gguf_lora(path, user_scale=scale)
    if path.suffix == ".safetensors":
        return load_safetensors_lora(path, alpha=alpha, user_scale=scale)
    raise ValueError(f"Unsupported adapter extension: {path}")


def _pad_pair_f16(pair: LoraPair, target_rank: int) -> LoraPair:
    if target_rank == pair.rank:
        return pair
    if target_rank < pair.rank:
        raise ValueError(f"Cannot pad rank {pair.rank} down to {target_rank}")
    pad = target_rank - pair.rank
    a_bytes = pair.a_bytes + b"\x00" * (2 * pair.in_features * pad)
    old_row_bytes = 2 * pair.rank
    pad_bytes = b"\x00" * (2 * pad)
    mv = memoryview(pair.b_bytes)
    b_bytes = b"".join(
        bytes(mv[r * old_row_bytes:(r + 1) * old_row_bytes]) + pad_bytes
        for r in range(pair.out_features)
    )
    return LoraPair(pair.in_features, pair.out_features, target_rank, a_bytes, b_bytes)


def _concat_pairs_f16(pairs: Sequence[LoraPair], target_rank: int) -> LoraPair:
    if len(pairs) == 1:
        return _pad_pair_f16(pairs[0], target_rank)
    in_f = pairs[0].in_features
    out_f = pairs[0].out_features
    total_rank = 0
    for p in pairs:
        if p.in_features != in_f or p.out_features != out_f:
            raise ValueError(
                f"Shape mismatch while composing: expected ({in_f}, {out_f}), got ({p.in_features}, {p.out_features})"
            )
        total_rank += p.rank
    if target_rank < total_rank:
        raise ValueError(f"target_rank {target_rank} < total_rank {total_rank}")
    pad = target_rank - total_rank

    a_bytes = b"".join(p.a_bytes for p in pairs) + b"\x00" * (2 * in_f * pad)
    pad_bytes = b"\x00" * (2 * pad)
    views = [(memoryview(p.b_bytes), 2 * p.rank) for p in pairs]
    b_chunks: List[bytes] = []
    for row in range(out_f):
        for mv, stride in views:
            b_chunks.append(bytes(mv[row * stride:(row + 1) * stride]))
        if pad:
            b_chunks.append(pad_bytes)
    return LoraPair(in_f, out_f, target_rank, a_bytes, b"".join(b_chunks))


def compose_adapters(
    adapters: Sequence[Dict[str, LoraPair]],
    *,
    even_rank: bool = True,
    harmonize_groups: bool = True,
    max_rank: int = U4_MAX_LORA_RANK,
) -> Dict[str, LoraPair]:
    """Compose one or more adapters into a single fused-Q4_U-compatible adapter dict."""
    if not adapters:
        raise ValueError("At least one adapter is required")

    all_keys = sorted({k for ad in adapters for k in ad})
    composed: Dict[str, LoraPair] = {}
    for key in all_keys:
        items = [ad[key] for ad in adapters if key in ad]
        raw_rank = sum(p.rank for p in items)
        target_rank = raw_rank + (raw_rank % 2) if even_rank else raw_rank
        composed[key] = _concat_pairs_f16(items, target_rank)

    if harmonize_groups:
        layers = sorted({int(k.split(".")[1]) for k in composed if k.startswith("blk.")})
        for layer in layers:
            for group in FUSED_GROUPS:
                keys = [f"blk.{layer}.{m}.weight" for m in group]
                present = [k for k in keys if k in composed]
                if len(present) > 1:
                    group_max = max(composed[k].rank for k in present)
                    if even_rank and group_max % 2 != 0:
                        group_max += 1
                    for k in present:
                        if composed[k].rank != group_max:
                            composed[k] = _pad_pair_f16(composed[k], group_max)

    if max_rank > 0:
        for key, pair in composed.items():
            if pair.rank > max_rank:
                raise ValueError(
                    f"{key}: composed rank {pair.rank} exceeds fused Q4_U limit {max_rank}"
                )
            if even_rank and pair.rank % 2 != 0:
                raise ValueError(f"{key}: rank {pair.rank} is not even")

    return composed


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(k: str, v: str) -> bytes:
    return _pack_gguf_str(k) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_gguf_str(v)


def _pack_kv_f32(k: str, v: float) -> bytes:
    return _pack_gguf_str(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, v)


def _pack_kv_u32(k: str, v: int) -> bytes:
    return _pack_gguf_str(k) + struct.pack("<II", GGUF_TYPE_UINT32, v)


def write_gguf_lora(
    path: Path,
    pairs: Dict[str, LoraPair],
    *,
    name: str,
    arch: str = "muse-glimmer",
) -> str:
    """Write F16 GGUF LoRA atomically and return its SHA-256 hex digest.

    Because effective scales are already folded into lora_b:
      - If all tensors share one rank R, set adapter.lora.alpha = float(R) (scale = R/R = 1.0).
      - If ranks vary across tensors (e.g. rank-16 untouched + rank-18 composed), set
        adapter.lora.alpha = 0.0 so llama.cpp's get_scale() returns adapter_scale (1.0)
        uniformly without rescaling any tensor.
    """
    ranks = {p.rank for p in pairs.values()}
    alpha = float(next(iter(ranks))) if len(ranks) == 1 else 0.0

    kvs = [
        _pack_kv_str("general.architecture", arch),
        _pack_kv_str("general.type", "adapter"),
        _pack_kv_str("adapter.type", "lora"),
        _pack_kv_str("general.name", name),
        _pack_kv_f32("adapter.lora.alpha", alpha),
        _pack_kv_u32("general.quantization_version", 2),
    ]

    tensor_entries: List[Tuple[str, Tuple[int, int], bytes]] = []
    for base in sorted(pairs):
        p = pairs[base]
        tensor_entries.append((f"{base}.lora_a", (p.in_features, p.rank), p.a_bytes))
        tensor_entries.append((f"{base}.lora_b", (p.rank, p.out_features), p.b_bytes))

    header_parts = [struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensor_entries), len(kvs))]
    header_parts.extend(kvs)

    offset = 0
    for tname, (d0, d1), raw in tensor_entries:
        header_parts.append(_pack_gguf_str(tname))
        header_parts.append(struct.pack("<IQQIQ", 2, d0, d1, GGML_TYPE_F16, offset))
        aligned_len = (len(raw) + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT * GGUF_ALIGNMENT
        offset += aligned_len

    header_bytes = b"".join(header_parts)
    header_pad = (GGUF_ALIGNMENT - (len(header_bytes) % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT

    path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp_f:
        tmp = Path(tmp_f.name)
        try:
            head = header_bytes + b"\x00" * header_pad
            tmp_f.write(head)
            hasher.update(head)
            for _, _, raw in tensor_entries:
                tmp_f.write(raw)
                hasher.update(raw)
                pad = (GGUF_ALIGNMENT - (len(raw) % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT
                if pad:
                    z = b"\x00" * pad
                    tmp_f.write(z)
                    hasher.update(z)
            tmp_f.flush()
            tmp.chmod(0o644)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return hasher.hexdigest()


def parse_input_spec(spec: str) -> Tuple[Path, float]:
    """Parse PATH or PATH:SCALE (without splitting Windows drive letters)."""
    if ":" in spec:
        head, tail = spec.rsplit(":", 1)
        try:
            return Path(head), float(tail)
        except ValueError:
            pass
    return Path(spec), 1.0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more LoRA adapters (.gguf or .safetensors), optionally with :SCALE suffix",
    )
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output F16 GGUF LoRA path")
    parser.add_argument("--name", default="Muse Glimmer 1.5 Composed LoRA", help="GGUF general.name")
    parser.add_argument("--alpha", type=float, default=None, help="Override lora_alpha for safetensors inputs")
    parser.add_argument("--no-harmonize", action="store_true", help="Disable fused QKV/FFN group rank padding")
    parser.add_argument("--allow-unfused", action="store_true", help="Allow rank > 32 or odd rank")
    args = parser.parse_args(argv)

    loaded: List[Dict[str, LoraPair]] = []
    arch = "muse-glimmer"
    for spec in args.inputs:
        in_path, scale = parse_input_spec(spec)
        pairs, in_arch = load_adapter(in_path, alpha=args.alpha if in_path.suffix == ".safetensors" else None, scale=scale)
        arch = in_arch
        loaded.append(pairs)

    composed = compose_adapters(
        loaded,
        even_rank=not args.allow_unfused,
        harmonize_groups=not args.no_harmonize,
        max_rank=0 if args.allow_unfused else U4_MAX_LORA_RANK,
    )
    digest = write_gguf_lora(args.output, composed, name=args.name, arch=arch)

    rank_hist: Dict[int, int] = {}
    for p in composed.values():
        rank_hist[p.rank] = rank_hist.get(p.rank, 0) + 1
    ranks_str = ", ".join(f"r{r}:{c}" for r, c in sorted(rank_hist.items()))
    print(f"{digest}  {args.output}  (targets={len(composed)}, {ranks_str})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
