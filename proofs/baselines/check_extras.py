"""Compare the DSpark and vision packs with their original safetensors."""

import argparse
import ctypes
from pathlib import Path
import struct

import numpy as np

from check_pack import Pack, Source, equal, int8_codes, invert_marlin, widen


def fuse_alpha(raw):
    # Match the packer's single-precision exp and left-to-right sum.
    expf = ctypes.CDLL("libm.so.6").expf
    expf.argtypes = (ctypes.c_float,)
    expf.restype = ctypes.c_float
    values = raw.reshape(4, 4)
    result = np.empty_like(values)
    for src, dst in zip(values, result):
        dst[:] = [expf(x) for x in (src - src.max())]
        dst /= np.add.accumulate(dst)[-1]
    return result


def check_folded_head(target, draft, pack):
    # Compare independent, blocked FP64 matrix products with the packer's
    # scalar accumulation followed by per-row INT8 rounding.
    proj = draft.f32("markov_head.hidden_out.weight").astype("<f8").reshape(2304, 256)
    bias = draft.f32("markov_head.hidden_out.bias").astype("<f8").reshape(2304)
    head = target.tensor("model.llm.unembed.weight", "BF16").view("<u2").reshape(201024, 2304)
    out = pack.entries["D.fold.q"].reshape(len(head), 256)
    scale = pack.entries["D.fold.s"].view("<f4").reshape(len(head))
    offset = pack.entries["D.fold.b"].view("<f4").reshape(len(head))
    for start in range(0, len(head), 2048):
        block = slice(start, start+2048)
        w = widen(head[block]).astype("<f8")
        codes, scales = int8_codes(w @ proj)
        equal("D.fold.q", out[block], codes)
        equal("D.fold.s", scale[block], scales)
        equal("D.fold.b", offset[block], (w @ bias).astype("<f4"))
    pack.checked.update(("D.fold.q", "D.fold.s", "D.fold.b"))


def dspark(root, path):
    pack = Pack(path)
    if pack.engine != "inkling" or not pack.has_mtp:
        raise ValueError("Expected an Inkling pack with DSpark")
    draft = Source(root, "mtp.safetensors")
    for dst, src in [("norm", "norm.weight"), ("mask", "mask_embed"),
                     ("mdnorm", "markov_head.dflare_norm.weight"),
                     ("mw1", "markov_head.markov_w1.weight")]:
        pack.check("D." + dst, draft.tensor(src, "BF16"))
    pack.check("D.falpha", fuse_alpha(draft.f32("fuse_weight")))
    weights = draft.tensor("markov_head.rnn_proj.weight", "BF16").view("<u2").reshape(768, 5120)
    pack.check("D.rnns", weights[:, :512])
    pack.check("D.rnnc", weights[:, 512:])
    pack.check("D.rnnb", draft.f32("markov_head.rnn_proj.bias"))
    for i in range(3):
        dst, src = f"D{i}.", f"layers.{i}."
        for short, name in [("inorm", "input_layernorm"), ("pnorm", "post_attention_layernorm"),
                            ("dnorm", "dflare_norm"), ("qnorm", "self_attn.q_norm"),
                            ("knorm", "self_attn.k_norm"), ("knormc", "self_attn.k_norm_ctx")]:
            pack.check(dst + short, draft.tensor(src + name + ".weight", "BF16"))
        for short, cols, names in [
            ("qkv", 2304, ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
            ("kvc", 2304, ["self_attn.k_proj_ctx", "self_attn.v_proj_ctx"]),
            ("o", 3072, ["self_attn.o_proj"]),
            ("gu", 2304, ["mlp.gate_proj", "mlp.up_proj"]),
            ("dn", 9216, ["mlp.down_proj"]),
        ]:
            parts = [int8_codes(draft.f32(src + n + ".weight").reshape(-1, cols)) for n in names]
            pack.check(dst + short + ".q", *(q for q, _ in parts))
            pack.check(dst + short + ".s", *(s for _, s in parts))
        print(f"DSpark layer {i+1}/3 checked", flush=True)
    check_folded_head(Source(root), draft, pack)
    if draft.used != set(draft.files) or {k for k in pack.entries if k.startswith("D")} != pack.checked:
        raise ValueError("Incomplete DSpark coverage")
    size = sum(pack.entries[k].nbytes for k in pack.checked)
    print(f"DSpark: {len(pack.checked)} entries, {size} bytes, {len(draft.used)} draft tensors "
          "and the original target head checked")


def qwen_schema():
    def layer(name):
        return [name + ".weight", name + ".bias"]

    yield from layer("patch_embed.proj")
    yield "pos_embed.weight"
    for i in range(27):
        for op in ["norm1", "attn.qkv", "attn.proj", "norm2", "mlp.linear_fc1", "mlp.linear_fc2"]:
            yield from layer(f"blocks.{i}.{op}")
    for op in ["norm", "linear_fc1", "linear_fc2"]:
        yield from layer("merger." + op)


def inkling_spans(data):
    count, size = struct.unpack_from("<IQ", data, 8)
    if count != 422:
        raise ValueError("Unexpected Inkling vision entry count")
    pos = 20
    spans = {}
    cursor = 0
    for _ in range(count):
        length, = struct.unpack_from("<I", data, pos)
        pos += 4
        if not 0 < length < 256:
            raise ValueError("Invalid vision entry name")
        name = data[pos:pos+length].tobytes().decode("ascii")
        pos += length
        start, length = struct.unpack_from("<QQ", data, pos)
        pos += 16
        if start != (cursor + 63) // 64 * 64 or not length or name in spans:
            raise ValueError(f"Invalid vision entry {name}")
        cursor = start + length
        spans[name] = (start, cursor)
    base = (pos + 63) // 64 * 64
    if base + size != len(data) or size != (cursor + 63) // 64 * 64:
        raise ValueError("Invalid Inkling vision payload")
    for name, (start, end) in spans.items():
        yield name, data[base+start:base+end]


def vision(root, path):
    source = Source(root)
    data = np.memmap(path, dtype="u1", mode="r")
    magic = data[:8].tobytes()
    if magic == b"Q38VIS01":
        offset = 8
        for name in qwen_schema():
            key = "model.visual." + name
            tensor = source.tensor(key, "BF16")
            equal(key, data[offset:offset+len(tensor)], tensor)
            offset += len(tensor)
        if offset != len(data):
            raise ValueError("Trailing bytes in Qwen vision pack")
    elif magic == b"INKV0001":
        for key, raw in inkling_spans(data):
            equal(key, raw, source.tensor(key))
    else:
        raise ValueError("Unknown vision pack")
    if source.used != {k for k in source.files if k.startswith("model.visual.")}:
        raise ValueError("Unverified vision tensors")
    print(f"{path.name}: {len(source.used)} vision tensors checked against {root.name}")


def draft_schema():
    # Q8DFBIN1 is positional. The six linear operators per layer are
    # quantized after row concatenation. All other entries stay BF16.
    yield 4, ["fc.weight"]
    for name in ["hidden_norm.weight", "norm.weight", "candidate_selector.hidden_projection.weight",
                 "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"]:
        yield 0, [name]
    for i in range(5):
        prefix = f"layers.{i}."
        for name in ["input_layernorm.weight", "post_attention_layernorm.weight",
                     "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                     "attention_conv.base_kernel", "mlp_conv.base_kernel"]:
            yield 0, [prefix + name]
        for keys in [("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("self_attn.o_proj",),
                     ("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",),
                     ("attention_conv.kernel_projection",), ("mlp_conv.kernel_projection",)]:
            yield 4, [prefix + name + ".weight" for name in keys]


def draft_codes(w):
    # The Qwen3.8 draft uses division by the rounded scale and ties to
    # even. Qwen4's QBN4 packer uses a reciprocal and ties away from zero.
    w = w.reshape(-1, 128)
    if not np.isfinite(w).all():
        raise ValueError("Non-finite DFlash weights")
    scale = np.maximum(np.abs(w).max(1) / 7, np.float32(2**-24)).astype("<f2")
    code = (np.rint(w / scale.astype("<f4")[:, None]).clip(-8, 7) + 8).astype("u1")
    return code[:, ::2] | (code[:, 1::2] << 4), scale


def dflash(root, path):
    source = Source(root, "model.safetensors")
    data = np.memmap(path, dtype="u1", mode="r")
    magic, count = struct.unpack_from("<8sQ", data)
    entry = struct.Struct("<QQ4I")
    schema = list(draft_schema())
    if magic != b"Q8DFBIN1" or count != len(schema):
        raise ValueError("Expected Qwen3.8 DFlash 2 pack")
    base = 16 + count * entry.size
    cursor = 0
    for i, (expected, names) in enumerate(schema):
        start, size, rows, cols, kind, _ = entry.unpack_from(data, 16 + i * entry.size)
        if kind != expected or start != cursor or not size or base+start+size > len(data):
            raise ValueError(f"Invalid DFlash entry {i}")
        raw = data[base+start:base+start+size]
        if not kind:
            if cols != 1 or size != rows * 2:
                raise ValueError(f"Wrong BF16 extent at {i}")
            equal(names[0], raw, source.tensor(names[0], "BF16"))
        else:
            if not cols or cols % 128 or rows % 16 or size != rows * (cols//2 + cols//64):
                raise ValueError(f"Wrong W4 extent at {i}")
            cut = rows * cols // 2
            packed = raw[:cut].reshape(rows, cols//2)
            scales = raw[cut:].view("<f2").reshape(rows//16, cols//128, 16)
            row = 0
            for name in names:
                src = source.tensor(name, "BF16").view("<u2").reshape(-1, cols)
                if source.meta(name)["shape"] != list(src.shape) or len(src) % 16:
                    raise ValueError(f"Wrong source shape for {name}")
                for j in range(0, len(src), 512):
                    w = widen(src[j:j+512])
                    codes, stored = draft_codes(w)
                    end = row + len(w)
                    equal(name, invert_marlin(packed[row:end], cols, 4), codes)
                    equal(name + " scales", scales[row//16:end//16].transpose(0, 2, 1), stored)
                    row = end
            if row != rows:
                raise ValueError(f"Incomplete DFlash rows for {names}")
        cursor = (start + size + 255) // 256 * 256
    if base + cursor != len(data) or source.used != set(source.files):
        raise ValueError("Incomplete DFlash coverage")
    print(f"DFlash 2: {count} entries, {len(source.used)} tensors checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--dspark", type=Path)
    parser.add_argument("--dflash", type=Path)
    args = parser.parse_args()
    if not args.vision and not args.dspark and not args.dflash:
        parser.error("Expected --vision, --dspark or --dflash")
    if args.vision:
        vision(args.source, args.vision)
    if args.dspark:
        dspark(args.source, args.dspark)
    if args.dflash:
        dflash(args.source, args.dflash)
