#!/usr/bin/env python3
"""Repack Glimmer language or DFlash fractional_q4 shards using a GGUF v3 template.

Codes and fp16 scales are exact. The additive term is rounded to fp16 times
a shared 6-bit integer, which cannot represent every product of two halves.
The separate vision encoder is outside the language GGUF.
"""

import argparse
import json
import math
import os
import struct
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors import safe_open

Q4_K, F32, BF16 = 12, 0, 30
DFLASH = Path("/data/development/llama-serving/glimmer-cuda/dflash-f60ab6dee108.gguf")


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    kind: int
    offset: int

    @property
    def size(self):
        return math.prod(self.shape) * {Q4_K: 144, F32: 1024, BF16: 512}[self.kind] // 256


def template(path, name=None):
    """Skip metadata values in place, then copy the prefix including the table."""
    with open(path, "rb") as f:

        def number(fmt="Q"):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(number()).decode()

        def skip(kind, count=1):
            if kind == 8:
                for _ in range(count):
                    size = number()
                    if size < 4096:
                        f.read(size)
                    else:
                        f.seek(size, 1)
            elif kind == 9:
                for _ in range(count):
                    skip(number("I"), number())
            else:
                f.seek((1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)[kind] * count, 1)

        if f.read(8) != b"GGUF\x03\0\0\0":
            raise ValueError("expected little-endian GGUF v3")
        nt, nk = number(), number()
        fields = {}
        for _ in range(nk):
            key, kind = string(), number("I")
            if key in ("general.architecture", "general.name") and kind == 8:
                start = f.tell()
                fields[key] = string()
                if key == "general.name":
                    span = start, f.tell()
            elif key == "general.alignment" and kind == 4:
                if number("I") != 32:
                    raise ValueError("expected 32-byte alignment")
            else:
                skip(kind)
        tensors = []
        for _ in range(nt):
            key = string()
            shape = tuple(number() for _ in range(number("I")))[::-1]
            t = Tensor(key, shape, number("I"), number())
            if t.kind == Q4_K and (len(shape) != 2 or shape[1] % 256 or shape[0] % 16):
                raise ValueError(f"incompatible Q4_U dimensions: {t}")
            tensors.append(t)
        tensors.sort(key=lambda t: t.offset)
        end = 0
        for t in tensors:
            if t.offset % 32 or t.offset < end:
                raise ValueError(f"bad tensor offset: {t}")
            end = t.offset + t.size
        if len({t.name for t in tensors}) != nt:
            raise ValueError("duplicate tensor names")
        length = f.tell()
        f.seek(0)
        header = f.read(length)
        if name is not None:
            if "general.name" not in fields:
                raise ValueError("template lacks general.name")
            raw = name.encode()
            header = header[: span[0]] + struct.pack("<Q", len(raw)) + raw + header[span[1] :]
        return fields["general.architecture"], header + bytes(-len(header) % 32), tensors, (length + 31) & ~31


def minimum_table():
    # For normalized products in [1,2), all fp16*m candidates are multiples
    # of 2^-16. Index by quarter-steps so nearest rounding changes at midpoints.
    grid = np.arange(262144, 524289, dtype=np.float32) / 262144
    best = np.full(grid.shape, np.inf)
    table = np.ones(grid.shape, np.uint8)
    for m in range(1, 64, 2):  # even factors are redundant with the exponent
        error = abs(grid - (grid / m).astype(np.float16).astype(np.float32) * m)
        table[error < best] = m
        np.minimum(best, error, out=best)
    return table


MINIMUM = minimum_table()


def uniform(blocks):
    words = blocks[:, 4:16].view("<u4")
    m = words[:, 1] & 63
    repeat = 0x01010101
    return (
        np.all(words[:, 0] == repeat)
        and np.all(words[:, 1] == repeat * (m | ((m >> 4) << 6)))
        and np.all(words[:, 2] == repeat * (((m & 15) << 4) | 1))
    )


def pack(packed, scale, offset):
    scale = scale.reshape(-1)
    minimum = -offset.reshape(-1).astype(np.float32) * scale
    if not np.isfinite(minimum).all():
        raise ValueError("nonfinite fractional_q4 parameters")
    # Keep exact grid points. Between points choose the nearer side of
    # each midpoint (odd index), including products one float32 ulp away.
    bits = abs(minimum).view(np.uint32) & 0x7FFFFF
    index = bits >> 5
    index += ((bits & 31) != 0) & ((index & 1) == 0)
    m = MINIMUM[index]
    # Near underflow a divided minimum can lose more precision than m=1.
    m[abs(minimum) < 2**-8] = 1
    with np.errstate(over="raise"):
        dmin = (minimum / m).astype("<f2")
    out = np.empty((scale.size, 144), np.uint8)
    out[:, :2].view("<f2")[:, 0] = scale
    out[:, 2:4].view("<f2")[:, 0] = dmin
    words = out[:, 4:16].view("<u4")
    words[:, 0] = 0x01010101
    words[:, 1] = (m | (m << 2 & 192)).astype(np.uint32) * 0x01010101
    words[:, 2] = (m << 4 | 1).astype(np.uint32) * 0x01010101
    # Interleave low and high halves of each 64-code chunk.
    src = packed.reshape(-1, 4, 2, 16)
    a, b = src[:, :, 0], src[:, :, 1]
    dst = out[:, 16:].reshape(-1, 4, 32)
    dst[:, :, ::2] = (a & 15) | (b << 4)
    dst[:, :, 1::2] = (a >> 4) | (b & 240)
    if not uniform(out):
        raise ValueError("Q4_U uniformity check failed")
    return out


ROOTS = {
    "token_embd.weight": "embed_tokens.weight",
    "output.weight": "lm_head.weight",
    "output_norm.weight": "norm.weight",
    "enc.output_norm.weight": "hidden_norm.weight",
    "fc.weight": "fc.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}
LAYERS = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "pre_feedforward_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    **{f"attn_{p}": f"self_attn.{p}_proj" for p in ("q", "k", "v", "gate")},
    **{f"ffn_{p}": f"mlp.{p}_proj" for p in ("gate", "up", "down")},
}


def source_name(name, target):
    if name in ROOTS:
        return ROOTS[name]
    _, layer, part = name.split(".", 2)
    part = part.removesuffix(".weight")
    prefix = f"layers.{layer}."
    if "_conv_" in part:
        module, op = part.split("_conv_")
        conv = {"attn": "attention_conv", "ffn": "mlp_conv"}[module]
        return prefix + conv + "." + {"proj": "kernel_projection.weight", "base": "base_kernel"}[op]
    if not target and part == "ffn_norm":
        return prefix + "post_attention_layernorm.weight"
    return prefix + LAYERS[part] + ".weight"


def sources(directory, target):
    # safe_open validates the shard and its ranges. Map raw words so BF16
    # requires neither torch nor a NumPy extension. Only touched pages fault in.
    arrays = {}
    for path in sorted(directory.glob("*.safetensors")):
        with safe_open(path, framework="np") as shard, path.open("rb") as f:
            meta = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            base = f.tell()
            for key in shard.offset_keys():
                name = key.removeprefix("model.").removeprefix("language_model.")
                if target and name.startswith(("vision_adapter.", "vision_tower.", "vision_projection.")):
                    continue
                if name in arrays:
                    raise ValueError(f"duplicate source: {key}")
                info = meta[key]
                dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "U8": "u1"}.get(info["dtype"])
                if dtype is None:
                    raise ValueError(f"{key}: unsupported {info['dtype']}, expected fractional_q4")
                arrays[name] = np.memmap(
                    path, dtype, "r", base + info["data_offsets"][0], tuple(info["shape"])
                )
    return arrays


def plan(tensors, arrays, target):
    jobs = deque()
    for t in tensors:
        key = source_name(t.name, target)
        if target and key.endswith((".q_norm.weight", ".k_norm.weight")):
            # The official table carries synthetic qk_scale_factor and identity.
            jobs.append((t, None))
            continue
        if t.kind == Q4_K:
            rows, cols = t.shape
            args = []
            for suffix, width, dtype in (
                ("_packed", 2, "u1"),
                ("_scale", 256, "<f2"),
                ("_offset", 256, "<f2"),
            ):
                a = arrays.pop(key + suffix)
                if a.shape != (rows, cols // width) or a.dtype != dtype:
                    raise ValueError(f"{key + suffix}: unexpected {a.shape} {a.dtype}")
                args.append(a)
            jobs.append((t, args))
        else:
            a = arrays.pop(key)
            if a.shape != t.shape or a.dtype == np.uint8 or (t.kind == BF16 and a.dtype != np.uint16):
                raise ValueError(f"{key}: unexpected {a.shape} {a.dtype}")
            jobs.append((t, a))
    if arrays:
        raise ValueError(f"extra tensors: {sorted(arrays)}")
    return jobs


def chunk(args, start, stop, rope):
    blocks = pack(*(a[start:stop] for a in args))
    if rope:
        # HF rotate_half -> ggml interleaved, including the per-row parameters.
        blocks = blocks.reshape(-1, 2, 64, blocks.nbytes // (stop - start))
        return blocks.swapaxes(1, 2).copy()
    return blocks


def write_quantized(f, pool, args, rope):
    rows, width = args[0].shape
    step = max(1, (2 << 20) // (128 * width)) * 128
    pending = deque()
    for start in range(0, rows, step):
        pending.append(pool.submit(chunk, args, start, min(rows, start + step), rope))
        if len(pending) >= 8:
            f.write(pending.popleft().result())
    for job in pending:
        f.write(job.result())


def convert(template_path, src, out, name):
    arch, header, tensors, original_base = template(template_path, name)
    if arch not in ("muse-glimmer", "dflash"):
        raise ValueError(arch)
    target = arch == "muse-glimmer"
    jobs = plan(tensors, sources(src, target), target)
    if out.resolve() == template_path.resolve() or out.suffix == ".safetensors":
        raise ValueError("use a distinct GGUF output path")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "output"
        with staged.open("wb") as f, template_path.open("rb") as original, ThreadPoolExecutor(6) as pool:
            f.write(header)
            while jobs:
                t, data = jobs.popleft()
                pos = len(header) + t.offset
                f.seek(pos)
                if data is None:
                    original.seek(original_base + t.offset)
                    f.write(original.read(t.size))
                elif t.kind == Q4_K:
                    rope = target and t.name.endswith((".attn_q.weight", ".attn_k.weight"))
                    write_quantized(f, pool, data, rope)
                elif t.kind == BF16:
                    f.write(data)
                else:
                    if data.dtype == np.uint16:
                        data = (data.astype("<u4") << 16).view("<f4")
                    data = data.astype("<f4", copy=False)
                    if target and t.name != "output_norm.weight":
                        data = data + 1
                    f.write(data)
                if f.tell() != pos + t.size:
                    raise ValueError(f"wrong byte count for {t.name}")
            f.write(bytes(-f.tell() % 32))
        os.replace(staged, out)
    print(f"{out}: {len(tensors)} tensors, {sum(t.kind == Q4_K for t in tensors)} uniform Q4_K")


def reference(blocks):
    """Decode all eight subgroups independently like ggml dequantize_row_q4_K."""
    d, dmin = blocks[:, :4].copy().view("<f2").astype(np.float32).T
    s = blocks[:, 4:16]
    scales = np.column_stack((s[:, :4] & 63, (s[:, 8:] & 15) | ((s[:, :4] >> 6) << 4)))
    mins = np.column_stack((s[:, 4:8] & 63, (s[:, 8:] >> 4) | ((s[:, 4:8] >> 6) << 4)))
    qs = blocks[:, 16:].reshape(-1, 4, 32)
    q = np.concatenate((qs & 15, qs >> 4), axis=2).reshape(-1, 8, 32)
    weights = (d[:, None] * scales)[:, :, None] * q - (dmin[:, None] * mins)[:, :, None]
    return q.reshape(-1, 256), weights.reshape(-1, 256)


def adjacent(q):
    return q[:, ::2] | (q[:, 1::2] << 4)


def self_test():
    rng = np.random.default_rng(42)
    q = rng.integers(0, 16, (4096, 256), dtype=np.uint8)
    scale = rng.uniform(0.001, 0.125, len(q)).astype(np.float16)
    offset = rng.uniform(-15, 15, len(q)).astype(np.float16)
    blocks = pack(adjacent(q), scale, offset)
    codes, actual = reference(blocks)
    np.testing.assert_array_equal(codes, q)
    expected = (q + offset.astype(np.float32)[:, None]) * scale[:, None]
    error = abs(actual - expected).max(axis=1)
    minimum = -offset.astype(np.float32) * scale
    bound = abs(minimum - minimum.astype(np.float16).astype(np.float32))
    np.testing.assert_array_less(error, bound + 4 * np.finfo(np.float32).eps)
    for i in range(4, 16):
        bad = blocks[:1].copy()
        bad[0, i] ^= 1
        if uniform(bad):
            raise AssertionError(f"accepted corrupt byte {i}")
    print(f"Random blocks: exact codes, max absolute error {error.max():.8g}")

    _, _, tensors, base = template(DFLASH)
    fc = next(t for t in tensors if t.name == "fc.weight" and t.kind == Q4_K)
    with DFLASH.open("rb") as f:
        f.seek(base + fc.offset)
        real = np.frombuffer(f.read(144), np.uint8).reshape(1, 144)
    if not uniform(real):
        raise AssertionError("nonuniform official fc block")
    codes, weights = reference(real)
    d = real[:, :2].view("<f2").reshape(-1)
    # Recover the effective offset before rounding, since the original
    # fractional zero point is not stored in GGUF.
    offset = (weights[:, 0] / d - codes[:, 0]).astype(np.float32)
    rebuilt = pack(adjacent(codes), d, offset)
    np.testing.assert_array_equal(rebuilt, real)
    print("DFlash fc.weight: all 144 bytes match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--src", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.template and args.src and args.out:
        convert(args.template, args.src, args.out, args.name)
    else:
        parser.error("provide --template, --src and --out or --self-test")
