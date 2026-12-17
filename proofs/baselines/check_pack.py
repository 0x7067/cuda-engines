"""Read-only comparison of native text target arenas with their source tensors.

The checkpoint may already be quantized. Check transformations independently
of inference and of the C++ packers. Never deserialize pickle or run model code.
"""

import argparse
import json
import math
import struct
import zipfile
from pathlib import Path

import numpy as np


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate field {key}")
        result[key] = value
    return result


def read_header(file):
    with file.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > min(100_000_000, file.stat().st_size - 8):
            raise ValueError("Invalid safetensors header size")
        return 8 + size, json.loads(f.read(size), object_pairs_hook=unique_fields)


class Source:
    def __init__(self, root, single=None):
        self.root = root
        self.headers = {}
        self.used = set()
        if single:
            base, tensors = read_header(root / single)
            self.files = {name: single for name in tensors if name != "__metadata__"}
            self.headers[root / single] = base, tensors
        else:
            index = root / "model.safetensors.index.json"
            self.files = json.loads(index.read_text(), object_pairs_hook=unique_fields)["weight_map"]
        if not self.files or any(Path(f).is_absolute() or ".." in Path(f).parts
                                 for f in self.files.values()):
            raise ValueError("Empty or invalid weight map")

    def meta(self, name):
        file = self.root / self.files[name]
        if file not in self.headers:
            self.headers[file] = read_header(file)
        return self.headers[file][1][name]

    def tensor(self, name, dtype=None):
        meta = self.meta(name)
        file = self.root / self.files[name]
        base = self.headers[file][0]
        start, end = meta["data_offsets"]
        if not 0 <= start < end <= file.stat().st_size - base:
            raise ValueError(f"Bad span for {name}")
        if dtype and meta["dtype"] not in (dtype if isinstance(dtype, tuple) else (dtype,)):
            raise ValueError(f"Expected {dtype} for {name}, got {meta['dtype']}")
        widths = {"F32": 4, "BF16": 2, "F16": 2, "I64": 8, "I32": 4, "U8": 1, "I8": 1,
                  "F8_E4M3": 1, "F8_E8M0": 1}
        if (any(type(n) is not int or n <= 0 for n in meta["shape"]) or
                math.prod(meta["shape"]) * widths[meta["dtype"]] != end - start):
            raise ValueError(f"Wrong byte count for {name}")
        self.used.add(name)
        return np.memmap(file, mode="r", dtype="u1", offset=base + start, shape=end-start)

    def f32(self, name):
        data = self.tensor(name)
        kind = self.meta(name)["dtype"]
        if kind == "BF16":
            return widen(data.view("<u2"))
        if kind == "F16":
            return data.view("<f2").astype("<f4")
        if kind == "F32":
            return data.view("<f4")
        raise ValueError(f"Cannot convert {name} ({kind}) to float32")


def widen(bits):
    return (bits.astype("<u4") << 16).view("<f4")


def bf16(values):
    bits = values.view("<u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")


def equal(name, actual, expected):
    a = np.ascontiguousarray(actual).view("u1").reshape(-1)
    b = np.ascontiguousarray(expected).view("u1").reshape(-1)
    if len(a) != len(b):
        raise ValueError(f"{name}: size mismatch {len(a)} vs {len(b)}")
    for start in range(0, len(a), 1 << 23):
        end = start + (1 << 23)
        if not np.array_equal(a[start:end], b[start:end]):
            first = start + int(np.argmax(a[start:end] != b[start:end]))
            raise ValueError(f"{name}: mismatch at byte {first}")


class Pack:
    def __init__(self, path):
        self.data = np.memmap(path, mode="r", dtype="u1")
        self.entries = {}
        self.checked = set()
        self.shapes = {}
        if self.data[:4].tobytes() == b"QQBN":
            header, entry = struct.Struct("<4sIII7Q"), struct.Struct("<96sQQiiII")
            _, version, flags, count, tok, toks, arena, emb, size, scales, base = header.unpack_from(self.data)
            self.has_mtp = bool(flags & 1)
            if version != 2 or flags & 6 != 6 or base + arena != len(self.data):
                raise ValueError("Expected Marlin qbin v2")
            self.add("embed", emb, size)
            self.add("embed_scale", emb + size, scales)
            self.tokenizer = self.data[tok:tok+toks]
            self.engine = "qwen"
        elif self.data[:4].tobytes() == b"QBN4":
            header, entry = struct.Struct("<4s7IQII"), struct.Struct("<96sQQII")
            _, version, layers, experts, vocab, ple, w4, mtp, rows, count, _ = header.unpack_from(self.data)
            if ((version, layers, experts, vocab, ple, rows) != (1, 40, 256, 248320, 1, 160003584)
                    or w4 not in (0, 1) or mtp not in (0, 1)):
                raise ValueError("Expected Qwen4-35B-A3B qbin v1")
            self.has_mtp = bool(mtp)
            self.ple_bits = 4 if w4 else 8
            self.engine = "qwen4"
            base = 0
        elif self.data[:8].tobytes() == b"INKLBIN1":
            header, entry = struct.Struct("<8sII3QII"), struct.Struct("<96sB7xQQ")
            _, version, count, arena, host, base, mtp, _ = header.unpack_from(self.data)
            if version != 1 or mtp not in (0, 1) or base + arena + host != len(self.data):
                raise ValueError("Expected Inkling ibin v1")
            self.has_mtp = bool(mtp)
            self.engine = "inkling"
        else:
            raise ValueError("Unknown pack")
        directory_end = header.size + count * entry.size
        if count == 0 or directory_end > len(self.data):
            raise ValueError("Truncated pack directory")
        if self.engine == "qwen" and not (
                directory_end <= tok < tok+toks <= emb < emb+size+scales <= base):
            raise ValueError("Invalid tokenizer or embedding span")
        if self.engine == "inkling" and base < directory_end:
            raise ValueError("Invalid arena offset")
        spans = []
        for i in range(count):
            raw, *fields = entry.unpack_from(self.data, header.size + i * entry.size)
            name = raw.split(b"\0", 1)[0].decode("ascii")
            if self.engine == "qwen":
                offset, length, n, k, kind, _ = fields
                self.shapes[name] = (n, k, kind)
            elif self.engine == "qwen4":
                offset, length, host_flag, _ = fields
                if host_flag != int(name.startswith(("embed.", "ple.tbl."))):
                    raise ValueError(f"Wrong location for {name}")
            else:
                host_flag, offset, length = fields
                if host_flag not in (0, 1):
                    raise ValueError(f"Wrong location for {name}")
                offset += host_flag * arena
            if self.engine == "qwen4" and offset < directory_end:
                raise ValueError(f"Entry inside pack directory: {name}")
            if self.engine == "inkling" and offset + length > arena + host_flag * host:
                raise ValueError(f"Entry crosses arena boundary: {name}")
            spans.append((base + offset, base + offset + length))
            self.add(name, base + offset, length)
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError("Overlapping pack entries")

    def add(self, name, offset, length):
        if not name or name in self.entries or not 0 <= offset < offset + length <= len(self.data):
            raise ValueError(f"Duplicate or invalid entry {name}")
        self.entries[name] = self.data[offset:offset + length]

    def check(self, name, *parts):
        offset = 0
        for part in parts:
            equal(name, self.entries[name][offset:offset+part.nbytes], part)
            offset += part.nbytes
        if offset != len(self.entries[name]):
            raise ValueError(f"Trailing data in {name}")
        self.checked.add(name)


def invert_marlin(data, k, bits):
    """Reassemble adjacent K codes. See Packing.marlin4 and marlin8."""
    if bits == 8:
        tile = data.reshape(-1, k//64, 2, 8, 4, 4, 2, 2)
        return tile.transpose(0, 2, 3, 1, 5, 6, 4, 7).reshape(-1, k) ^ 128
    if bits != 4:
        raise ValueError(f"Unsupported Marlin width {bits}")
    tile = data.reshape(-1, k//64, 8, 4, 2, 2, 4)
    pairs = np.empty_like(tile)
    pairs[..., ::2] = (tile[..., :2] & 15) | (tile[..., 2:] << 4)
    pairs[..., 1::2] = (tile[..., :2] >> 4) | (tile[..., 2:] & 240)
    return pairs.transpose(0, 4, 2, 1, 5, 6, 3).reshape(-1, k//2)


def projection(source, proj, k, bits):
    packed = proj + ".weight_packed"
    data = source.tensor(packed, ("I32", "U8", "I8")).reshape(-1, k * bits // 8)
    shape = proj + ".weight_shape"
    if shape in source.files:
        equal(shape, source.tensor(shape, "I64"), np.array([len(data), k], dtype="<i8"))
    if len(data) % 16 or source.meta(packed)["shape"][0] != len(data):
        raise ValueError(f"Unaligned projection {proj}")
    return data


def marlin(source, pack, name, projections, bits):
    n, k, kind = pack.shapes[name + ".packed"]
    if (kind != (1 if bits == 4 else 3) or k <= 0 or k % 128 or n <= 0 or n % 16
            or pack.shapes[name + ".scale"] != (n, k, kind+1)):
        raise ValueError(f"Wrong shape or kind for {name}")
    width = k * bits // 8
    weights = pack.entries[name + ".packed"].reshape(n, width)
    scales = pack.entries[name + ".scale"].view("<u2").reshape(n//16, k//128, 16)
    row = 0
    for proj in projections:
        src = projection(source, proj, k, bits)
        for j in range(0, len(src), 1024):
            chunk = src[j:j+1024]
            actual = invert_marlin(weights[row+j:row+j+len(chunk)], k, bits)
            equal(f"{proj} row {j}", actual, chunk)
        scale = scales[row//16:(row+len(src))//16].transpose(0, 2, 1)
        equal(proj + ".scale", scale, source.tensor(proj + ".weight_scale", "F16"))
        row += len(src)
    if row != n:
        raise ValueError(f"Incomplete rows for {name}")
    pack.checked.update([name + ".packed", name + ".scale"])


def qwen_layer(layer):
    raw = {"input_norm": "input_layernorm", "post_norm": "post_attention_layernorm"}
    proj = {"gate_up": ["mlp.gate_proj", "mlp.up_proj"], "down": ["mlp.down_proj"]}
    if (layer + 1) % 4 == 0:
        raw.update(q_norm="self_attn.q_norm", k_norm="self_attn.k_norm")
        proj.update(qkv=[f"self_attn.{x}_proj" for x in "qkv"], o=["self_attn.o_proj"])
    else:
        raw.update(conv1d_w="linear_attn.conv1d", lin_norm="linear_attn.norm",
                   in_proj_a="linear_attn.in_proj_a", in_proj_b="linear_attn.in_proj_b")
        proj.update(qkvz=["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"],
                    out=["linear_attn.out_proj"])
    return raw, proj


def qwen(source, pack):
    lang = "model.language_model."
    pack.check("embed", projection(source, lang + "embed_tokens", 5120, 8))
    name = lang + "embed_tokens.weight_scale"
    scales = source.tensor(name, ("BF16", "F16"))
    if source.meta(name)["dtype"] == "F16":
        values = scales.view("<f2").astype("<f4")
        scales = bf16(values)
        print("F16 to BF16 embed scale changes:", np.count_nonzero(values != widen(scales)))
    pack.check("embed_scale", scales)
    pack.check("final_norm", source.tensor(lang + "norm.weight"))
    marlin(source, pack, "lm_head", ["lm_head"], 8)
    for layer in range(64):
        src, dst = f"{lang}layers.{layer}.", f"L{layer}."
        raw, proj = qwen_layer(layer)
        if (layer + 1) % 4:
            for name in ("A_log", "dt_bias"):
                pack.check(dst + name, source.f32(src + "linear_attn." + name))
        for name, key in raw.items():
            pack.check(dst + name, source.tensor(src + key + ".weight"))
        for name, keys in proj.items():
            marlin(source, pack, dst + name, [src + key for key in keys], 4)
        if (layer + 1) % 8 == 0:
            print(f"Marlin target layers checked: {layer+1}/64", flush=True)
    return "mtp."


def draft_ids(path):
    # Read only the raw array, never the pickle bundled in the torch archive.
    with zipfile.ZipFile(path) as archive:
        names = [i for i in archive.infolist() if i.filename.endswith("/data/0")]
        if len(names) != 1 or names[0].file_size != 40960 * 8:
            raise ValueError("Expected one 40960-entry draft vocabulary")
        ids = np.frombuffer(archive.read(names[0]), dtype="<i8")
    if ids.min() < 0 or ids.max() >= 248320 or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid or repeated draft token ID")
    return ids


def qwen_w8(weights):
    w = weights.reshape(-1, 128)
    if w.dtype != np.float32 or not np.isfinite(w).all():
        raise ValueError("Expected finite Qwen3.8 W8 groups")
    stored = (np.abs(w).max(1) / 127).astype("<f2")
    s = stored.astype("<f4")
    inv = np.reciprocal(s, where=s > 0, out=np.zeros_like(s))
    codes = (np.rint(w * inv[:, None]).clip(-127, 127) + 128).astype("u1")
    return codes, stored


def qwen_mtp(source, pack, ids):
    for key, src in [("pre_fc_norm_emb", "pre_fc_norm_embedding"),
                     ("pre_fc_norm_hid", "pre_fc_norm_hidden"), ("norm", "norm"),
                     ("input_norm", "layers.0.input_layernorm"),
                     ("post_norm", "layers.0.post_attention_layernorm"),
                     ("q_norm", "layers.0.self_attn.q_norm"), ("k_norm", "layers.0.self_attn.k_norm")]:
        pack.check("mtp." + key, source.tensor("mtp." + src + ".weight", "BF16"))
    pack.check("mtp.draft_vocab_ids", ids)
    fused = {"fc": ["fc"], "qkv": [f"layers.0.self_attn.{k}_proj" for k in "qkv"],
             "o_proj": ["layers.0.self_attn.o_proj"],
             "gate_up": ["layers.0.mlp.gate_proj", "layers.0.mlp.up_proj"],
             "down_proj": ["layers.0.mlp.down_proj"], "draft_lm_head": ["draft_lm_head"]}
    for suffix, names in fused.items():
        name = "mtp." + suffix
        keys = ["mtp." + key for key in names]
        if keys[0] + ".weight_packed" in source.files:
            marlin(source, pack, name, keys, 8)
            continue
        n, k, kind = pack.shapes[name + ".packed"]
        if kind != 3 or (n, k, 4) != pack.shapes[name + ".scale"] or n % 16 or k % 128:
            raise ValueError(f"Bad MTP projection {name}")
        data = pack.entries[name + ".packed"].reshape(n, k)
        scales = pack.entries[name + ".scale"].view("<f2").reshape(n//16, k//128, 16)
        row = 0
        for key in keys:
            if suffix == "draft_lm_head":
                if "lm_head.weight" in source.files:
                    src = source.tensor("lm_head.weight", "BF16").view("<u2").reshape(-1, k)
                else:
                    src = projection(source, "lm_head", k, 8)
                    scale = source.tensor("lm_head.weight_scale", "F16").view("<f2").reshape(-1, k//128)
                length = len(ids)
            else:
                src = source.tensor(key + ".weight", "BF16").view("<u2").reshape(-1, k)
                length = len(src)
            for i in range(0, length, 256):
                step = min(length-i, 256)
                if suffix == "draft_lm_head":
                    selection = ids[i:i+step]
                    if "lm_head.weight" in source.files:
                        codes, stored = qwen_w8(widen(src[selection]))
                    else:
                        codes, stored = src[selection], scale[selection]
                else:
                    codes, stored = qwen_w8(widen(src[i:i+step]))
                equal(key, invert_marlin(data[row:row+step], k, 8), codes)
                equal(key + " scales", scales[row//16:(row+step)//16].transpose(0, 2, 1), stored)
                row += step
        if row != n:
            raise ValueError(f"Incomplete MTP rows for {name}")
        pack.checked.update((name + ".packed", name + ".scale"))


def quantize(groups, bits, embed=False, *, overlay=False):
    """QBN4, contiguous groups of 128. Round after multiplying by the FP32
    reciprocal of the *stored* scale. C++ lround uses ties away from zero.
    """
    if (bits not in (4, 8) or groups.ndim != 2 or groups.shape[1] != 128 or not len(groups)
            or groups.dtype != np.float32 or not np.isfinite(groups).all()):
        raise ValueError("Expected finite QBN4 groups of 128")
    peak = np.abs(groups).max(1)
    limit = 7 if bits == 4 else 127
    scale = np.maximum(peak / limit, np.float32(1e-6 if bits == 4 else 1e-7))
    stored = bf16(scale) if embed else scale.astype("<f2")
    actual = widen(stored) if embed else stored.astype("<f4")
    if not np.isfinite(actual).all():
        raise ValueError("Scale overflow")
    levels = groups * np.reciprocal(actual)[:, None]
    # Widen before adding 0.5 so e.g. the float below 0.5 cannot round up.
    # dense.py uses a binary32 addition before floor.
    magnitude = np.abs(levels).astype("<f4" if overlay else "<f8")
    rounded = np.copysign(np.floor(magnitude + .5), levels)
    codes = rounded.clip(-8 if bits == 4 else -127, limit).astype("<f4")
    error = np.abs(codes * actual[:, None] - groups)
    packed = (codes + limit + 1).astype("u1")
    if bits == 4:
        packed = packed[:, ::2] | (packed[:, 1::2] << 4)
    return packed, stored, int(np.count_nonzero(error)), float(error.max())


def qwen4_plan(ple_bits, mtp=False):
    """List (pack name, source tensors, conversion) in QBN4 target order."""
    lang = "model.language_model."
    plan = []

    def quant(name, tensors, bits):
        plan.append((name, tensors, bits))

    def raw(name, tensor, kind="raw"):
        plan.append((name, [tensor], kind))

    def hc(dst, src, inject=True):
        raw(dst + ".norm", src + ".hc_norm.weight")
        for key in ("down", "up"):
            quant(dst + "." + key, [src + ".input_mix_weight_" + key + ".weight"], 8)
        if inject:
            raw(dst + ".inj", src + ".block_inject_weight.weight")

    def ple(src):
        for name, key in [("mult", "ple_embedding.layer_multipliers"),
                          ("vs", "ple_embedding.ngram_heads_vocab_sizes"),
                          ("off", "ple_embedding.ngram_heads_offsets"),
                          ("nk", "norm_key.weight"), ("nq", "norm_query.weight"),
                          ("nc", "norm_conv.weight"), ("cw", "conv1d.weight")]:
            raw("ple." + name, src + key)
        for name, key in [("kp", "key"), ("vp", "value")]:
            quant("ple." + name, [src + key + "_proj.weight"], 8)
        shards = [src + f"ple_embedding.ngram_embedding.shard_{s}.weight" for s in range(128)]
        quant("ple.tbl", shards, ple_bits)

    def decoder(dst, src, full):
        hc(dst + ".ahc", src + ".attn_hyper_connection")
        hc(dst + ".mhc", src + ".mlp_hyper_connection")
        if full:
            attn = src + ".self_attn."
            for key in "qk":
                raw(f"{dst}.{key}n", attn + key + "_norm.weight")
                raw(f"{dst}.i{key}n", attn + "indexer." + key + "_layernorm.weight")
            for key in "qkvo":
                quant(f"{dst}.{key}p", [attn + key + "_proj.weight"], 4)
            quant(dst + ".iqk", [attn + "indexer.index_qk_proj.weight"], 8)
        else:
            attn = src + ".linear_attn."
            for name, key in [("cw", "conv1d"), ("gn", "norm"), ("ia", "in_proj_a"), ("ib", "in_proj_b")]:
                raw(dst + "." + name, attn + key + ".weight")
            for name, key in [("alog", "A_log"), ("dt", "dt_bias")]:
                raw(dst + "." + name, attn + key, "f32")
            for name, key in [("iqkv", "in_proj_qkv"), ("iz", "in_proj_z"), ("op", "out_proj")]:
                quant(dst + "." + name, [attn + key + ".weight"], 4)
        mlp = src + ".mlp."
        for name, key in [("mg", "gate"), ("seg", "shared_expert_gate")]:
            raw(dst + "." + name, mlp + key + ".weight")
        for name, key in [("mgu", "experts.gate_up_proj"), ("mdn", "experts.down_proj"),
                          ("sg", "shared_expert.gate_proj.weight"), ("su", "shared_expert.up_proj.weight"),
                          ("sd", "shared_expert.down_proj.weight")]:
            quant(dst + "." + name, [mlp + key], 4)

    quant("embed", [lang + "embed_tokens.weight"], 8)
    quant("lm_head", ["lm_head.weight"], 8)
    hc("hc_mixer", lang + "hyper_connection_mixer", False)
    for layer in range(40):
        if layer == 1:
            ple(lang + "layers.1.ple.")
        decoder(f"L{layer}", f"{lang}layers.{layer}", layer % 4 == 3)
    if mtp:
        for dst, src in [("pne", "pre_fc_norm_embedding"), ("pnh", "pre_fc_norm_hidden"),
                         ("fce", "fc_embedding"), ("fch", "fc_hidden")]:
            raw("mtp." + dst, "mtp." + src + ".weight")
        hc("mtp.hc_mixer", "mtp.hyper_connection_mixer", False)
        decoder("mtp", "mtp.layers.0", True)
    return plan


def overlay_entries(pack, path):
    """Return Swift W8 codes and scales in the same slices as the QBN4 entries."""
    data = np.memmap(path, dtype="u1", mode="r")
    if data[:8].tobytes() != b"SWIFTW8\x01":
        raise ValueError("Bad W8 header")
    offset = 8
    entries = {}
    for layer in range(40):
        attention = ["qp", "kp", "vp", "op"] if layer % 4 == 3 else ["iqkv", "iz", "op"]
        for keys in [[k] for k in attention] + [["sg", "su"], ["sd"]]:
            count, = struct.unpack_from("<I", data, offset)
            offset += 4
            start = 0
            for key in keys:
                name = f"L{layer}.{key}"
                n = 2 * len(pack.entries[name + ".p"])
                entries[name] = (data[offset+start:offset+start+n],
                                 data[offset+count+start//64:offset+count+(start+n)//64])
                start += n
            if start != count:
                raise ValueError("Wrong W8 projection size")
            offset += count + count//64
    if offset != len(data):
        raise ValueError("Truncated or trailing W8 data")
    return entries


def check_overlay(source, pack, path):
    entries = overlay_entries(pack, path)
    total = changed = 0
    peak = 0.
    for name, tensors, kind in qwen4_plan(pack.ple_bits):
        if name not in entries:
            continue
        if kind != 4 or len(tensors) != 1:
            raise ValueError(f"Invalid W8 override {name}")
        data, scales = entries.pop(name)
        src = source.tensor(tensors[0], "BF16").view("<u2").reshape(-1, 128)
        if len(data) != src.size or len(scales) != 2*len(src):
            raise ValueError(f"Wrong W8 overlay length for {name}")
        for i in range(0, len(src), 8192):
            group = widen(src[i:i+8192])
            codes, stored, count, diff = quantize(group, 8, overlay=True)
            equal(name + " override codes", data[i*128:(i+len(group))*128], codes)
            equal(name + " override scales", scales[i*2:(i+len(group))*2], stored)
            total += group.size
            changed += count
            peak = max(peak, diff)
    if entries:
        raise ValueError(f"Unchecked W8 overrides: {sorted(entries)}")
    print(f"W8 overlay codes and scales exact. Reconstructed FP32 differences: "
          f"{changed}/{total}, max abs {peak:.9g}", flush=True)


def qwen4(source, pack):
    stats = {}

    def quant(name, tensors, bits, embed=False):
        data, scales = (pack.entries[name + suffix] for suffix in (".p", ".s"))
        width = bits * 128 // 8
        total, changed, peak = stats.get(bits, (0, 0, 0.))
        pos = 0
        for index, tensor in enumerate(tensors):
            if index and index % 16 == 0:
                print(f"{name} tensors checked: {index}/{len(tensors)}", flush=True)
            if source.meta(tensor)["shape"][-1] % 128:
                raise ValueError(f"Misaligned groups in {tensor}")
            src = source.tensor(tensor, "BF16").view("<u2").reshape(-1, 128)
            for i in range(0, len(src), 8192):
                group = widen(src[i:i+8192])
                codes, stored, count, diff = quantize(group, bits, embed)
                end = pos + len(group)
                equal(f"{tensor} scale group {i}", scales[2*pos:2*end], stored)
                equal(f"{tensor} code group {i}", data[width*pos:width*end], codes)
                total += group.size
                changed += count
                peak = max(peak, diff)
                pos = end
        if (len(data), len(scales)) != (width*pos, 2*pos):
            raise ValueError(f"Incorrect group count in {name}")
        pack.checked.update((name + ".p", name + ".s"))
        stats[bits] = total, changed, peak

    for name, tensors, kind in qwen4_plan(pack.ple_bits, pack.has_mtp):
        if kind == "raw":
            pack.check(name, source.tensor(tensors[0]))
        elif kind == "f32":
            pack.check(name, source.f32(tensors[0]))
        else:
            quant(name, tensors, kind, name == "embed")
        if name == "ple.tbl":
            print("PLE table checked: 128/128", flush=True)
        if name.startswith("L") and name.endswith(".sd"):
            print(f"QBN4 target layers checked: {int(name[1:-3])+1}/40", flush=True)
    for bits, (total, changed, peak) in sorted(stats.items()):
        print(f"W{bits} codes and scales exact. Reconstructed FP32 differences: "
              f"{changed}/{total}, max abs {peak:.9g}", flush=True)
    return "mtp."


def int8_codes(w):
    if not np.isfinite(w).all():
        raise ValueError("Non-finite row in INT8 projection")
    amax = np.abs(w).max(axis=1)
    inv = np.divide(127, amax, where=amax > 0, out=np.zeros_like(amax))
    codes = np.rint(w * inv[:, None]).clip(-127, 127).astype("i1")
    scales = np.where(amax > 0, amax / 127, 1).astype("<f4")
    return codes, scales


def int8_head(source, pack):
    raw = source.tensor("model.llm.unembed.weight", "BF16").view("<u2").reshape(-1, 2304)
    q = pack.entries["lm_head.q"].view("i1").reshape(raw.shape)
    scale = pack.entries["lm_head.s"].view("<f4")
    if len(scale) != len(raw):
        raise ValueError("Wrong head scale count")
    peak, changed = 0.0, 0
    for i in range(0, len(raw), 1024):
        w = widen(raw[i:i+1024])
        codes, scales = int8_codes(w)
        equal("lm_head.q", q[i:i+len(w)], codes)
        equal("lm_head.s", scale[i:i+len(w)], scales)
        error = np.abs(w - codes * scales[:, None])
        peak = max(peak, float(error.max()))
        changed += np.count_nonzero(error)
    pack.checked.update(("lm_head.q", "lm_head.s"))
    print(f"Head codes and scales exact. Reconstructed FP32 differences: "
          f"{changed}/{raw.size}, max abs {peak:.9g}", flush=True)


def mx_fits(weight, scale):
    """Experts.mx_exact_iff, in units of 2^-149, for finite input codes."""
    if weight & 127 == 127 or scale == 255:
        return False
    e = (weight >> 3) & 15
    m = (weight & 7) + (8 if e else 0)
    units = m << (13 + scale + max(0, e - 1))
    return units % 65536 == 0 and units < 1 << 277


def expert_products(name, weights, scales, global_scales=None):
    """Check shared BF16 dequantization before the global scale and MMA."""
    mx = global_scales is None
    if not len(scales) or len(weights) != len(scales) * (32 if mx else 8):
        raise ValueError(f"Wrong packed expert group size for {name}")
    if not mx and not np.isfinite(global_scales).all():
        raise ValueError(f"Non-finite global scale for {name}")
    # Bounded slices keep temporaries small for the largest expert matrices.
    span = 1 << 19
    exceptions = 0
    for start in range(0, len(scales), span):
        s = scales[start:start+span]
        if not mx:
            if np.any((s & 127) == 127):
                raise ValueError(f"Reserved E4M3 scale for {name}")
            continue  # All E2M1 nibbles are valid. See Experts.nv_exact.
        w = weights[32*start:32*(start+len(s))].reshape(-1, 32)
        if np.any((w & 127) == 127) or np.any(s == 255):
            raise ValueError(f"Reserved MXFP8 code for {name}")
        outside = (s < 3) | (s > 246)
        exceptions += int(outside.sum())
        for value in np.unique(s[outside]):
            for code in np.unique(w[s == value]):
                if not mx_fits(int(code), int(value)):
                    raise ValueError(f"Inexact BF16 product for {name} weight={code} scale={value}")
    return exceptions


def inkling(source, pack):
    lang = "model.llm."
    for dst, key in [("embed", "embed"), ("embed_norm", "embed_norm"), ("final_norm", "norm")]:
        pack.check(dst, source.tensor(lang + key + ".weight"))
    int8_head(source, pack)
    factor = np.float32(1/48)
    for key, count in [("attn", 23), ("mlp", 24)]:
        for i in range(count):
            pack.check(f"{key}_q.{i}", source.f32(f"{lang}attn_res.{key}_queries.{i}") * factor)
    pack.check("out_q", source.f32(lang + "attn_res.output_query") * factor)
    a, b = (source.f32(lang + "middle_cycle_cross_pass" + part + "_queries").reshape(12, 2, 2304)
            for part in ("", "_kv"))
    pack.check("msg_q", np.concatenate((a[:, :1], b, a[:, 1:]), axis=1) * factor)
    counts = [0, 0]
    outliers = 0
    lo, hi = 255, 0
    for i in range(24):
        src, dst = f"{lang}layers.{i}.", f"L{i}."

        def copy(name, *keys):
            pack.check(dst + name, *(source.tensor(src + k) for k in keys))

        copy("qkvr", *(f"attn.{k}.weight" for k in
                      ("wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv")))
        copy("wo", "attn.wo_ud.weight")
        copy("qs", "attn.q_l2_clip.scale")
        copy("rs", "attn.rel_l2_clip.scale")
        proj = source.tensor(src + "attn.rel_logits_proj.proj", "BF16")
        pack.check(dst + "rproj", proj.view("<u2").reshape(16, 1024).T)
        if (i+1) % 6:
            copy("anorm", "attn_norm.weight")
            for k in "kv":
                copy(k + "sconv", f"attn.{k}_sconv.weight")
        else:
            copy("anorm", *(k + "_input_norm.weight" for k in "qkv"))
            for k in "kv":
                copy(k + "sconv", f"attn.{k}_sconv.static_w")
                copy(k + "proj", f"attn.{k}_sconv.weight_proj")
        for name, key in [("asconv", "attn_sconv.weight"), ("msconv", "mlp_sconv.weight"),
                          ("mnorm", "mlp_norm.weight"), ("gw", "mlp.gate.weight"),
                          ("gb", "mlp.gate.bias")]:
            copy(name, key)
        for p in ("w13", "w2"):
            base = f"mlp.experts.{p}_weight"
            copy(p, base)
            copy(p + "s", base + "_scale")
            global_scales = None
            scales = pack.entries[dst + p + "s"]
            if i < 20:
                global_scales = (source.f32(src + base + "_amax") /
                                 source.f32(src + base + "_outer_scale_denominator"))
                pack.check(dst + p + "g", global_scales)
            else:
                lo, hi = min(lo, int(scales.min())), max(hi, int(scales.max()))
            outliers += expert_products(dst + p, pack.entries[dst + p], scales, global_scales)
            counts[int(i >= 20)] += len(scales)
        if 6 <= i < 18:
            groups = ("attn", "k", "v", "mlp")
            copy("cdown", *(f"controllers.{k}.down_weight" for k in groups))
            copy("cgf", *(f"controllers.{k}.{op}_weight" for k in groups for op in ("gain", "forget")))
        if (i+1) % 6 == 0:
            print(f"Inkling target layers checked: {i+1}/24", flush=True)
    print(f"Expert products fit BF16: {16*counts[0]} NVFP4 and {32*counts[1]} MXFP8. "
          f"E8M0 range {lo}..{hi}, {outliers} groups outside 3..246.", flush=True)
    return "D"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--draft-ids", type=Path, help="Qwen3.8 mtp_draft_vocab_ids.pt")
    parser.add_argument("--dense", type=Path, help="Also compare Swift dense.w8 with source BF16")
    args = parser.parse_args()
    source = Source(args.source)
    pack = Pack(args.pack)
    if args.dense:
        if pack.engine != "qwen4":
            parser.error("--dense is for Swift Qwen4")
        check_overlay(source, pack, args.dense)
    excluded = {"qwen": qwen, "qwen4": qwen4, "inkling": inkling}[pack.engine](source, pack)
    prefixes = ("model.llm.",) if pack.engine == "inkling" else ("model.language_model.", "lm_head.")
    if args.draft_ids and pack.engine != "qwen":
        parser.error("--draft-ids is for Qwen3.8")
    if pack.engine != "inkling" and pack.has_mtp:
        if pack.engine == "qwen":
            path = args.draft_ids or args.source / "mtp_draft_vocab_ids.pt"
            qwen_mtp(source, pack, draft_ids(path))
        prefixes += ("mtp.",)
        excluded = ()
    unused = {k for k in source.files if k.startswith(prefixes)} - source.used
    if unused:
        raise ValueError(f"Unused source tensors: {sorted(unused)}")
    missing = {k for k in pack.entries if not k.startswith(excluded)} - pack.checked
    if missing:
        raise ValueError(f"Unchecked target entries: {sorted(missing)}")
    size = sum(len(pack.entries[k]) for k in pack.checked)
    print(f"{pack.engine}: {len(pack.checked)} entries, {size} bytes, "
          f"{len(source.used)} source tensors checked.")


if __name__ == "__main__":
    main()
