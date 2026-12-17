"""Read a Marlin v2 pack using original BF16 shapes and audit its provenance.

Cyber's calibrated W4 checkpoint is missing. The raw tensors, W8 tables and
draft are reproducible from the original source. For W4 only measure the
error against BF16. Never use inverted W4 bytes as their own reference.
"""

import numpy as np
import torch

from check_pack import (Pack, Source, bf16, draft_ids, equal, invert_marlin,
                        qwen_layer, qwen_mtp, qwen_w8, widen)
from dequant import decode

LANG = "model.language_model."


class Native:
    def __init__(self, source, path, vocab):
        self.src = Source(source)
        self.pack = Pack(path)
        if self.pack.engine != "qwen" or not self.pack.has_mtp:
            raise ValueError("Expected a Qwen3.8 pack with MTP")
        self.raw = {LANG + "norm.weight": "final_norm"}
        self.proj = {"lm_head.weight": ("lm_head", 0, 8),
                     LANG + "embed_tokens.weight": ("embed", 0, 8)}
        self.seen = set()
        self.w4 = set()
        self.count = self.changed = 0
        self.peak = 0.0
        for layer in range(64):
            src, dst = f"{LANG}layers.{layer}.", f"L{layer}."
            raw, proj = qwen_layer(layer)
            for key, name in raw.items():
                self.raw[src + name + ".weight"] = dst + key
            if (layer + 1) % 4:
                for name in ("A_log", "dt_bias"):
                    self.raw[src + "linear_attn." + name] = dst + name
            for key, names in proj.items():
                rows, cols, kind = self.pack.shapes[dst + key + ".packed"]
                row = 0
                for name in names:
                    full = src + name + ".weight"
                    n, k = self.src.meta(full)["shape"]
                    if n % 16 or k != cols or k % 128 or kind != 1:
                        raise ValueError(f"Invalid projection {full}")
                    self.proj[full] = (dst + key, row, 4)
                    row += n
                if row != rows:
                    raise ValueError(f"Wrong fused row count for {dst + key}")
        self.vocab = vocab

    def read(self, name):
        if name in self.seen:
            raise ValueError(f"Repeated tensor {name}")
        self.seen.add(name)
        meta = self.src.meta(name)
        shape = meta["shape"]
        if name in self.raw:
            key = self.raw[name]
            value = self.pack.entries[key]
            if key.endswith((".A_log", ".dt_bias")):
                self.pack.check(key, self.src.f32(name))
                mapped = torch.from_numpy(value.view("<f4").copy())
                if meta["dtype"] == "BF16":
                    mapped = mapped.bfloat16()
            else:
                self.pack.check(key, self.src.tensor(name, "BF16"))
                mapped = torch.from_numpy(value.view("<u2").copy()).view(torch.bfloat16)
            return mapped.reshape(shape)
        key, offset, bits = self.proj[name]
        n, k = shape
        original = self.src.tensor(name, "BF16").view("<u2").reshape(n, k)
        embed = key == "embed"
        if embed:
            entries = ("embed", "embed_scale")
            codes = self.pack.entries[entries[0]].reshape(n, k)
            scales = self.pack.entries[entries[1]].view("<u2").reshape(n, k//128)
        else:
            entries = (key + ".packed", key + ".scale")
            rows, cols, kind = self.pack.shapes[entries[0]]
            if (k != cols or offset+n > rows or kind != (1 if bits == 4 else 3)
                    or self.pack.shapes[entries[1]] != (rows, cols, kind+1)
                    or (bits == 8 and n != rows)):
                raise ValueError(f"Bad dimensions or type for {key}")
            codes = self.pack.entries[entries[0]].reshape(rows, k * bits//8)
            scales = self.pack.entries[entries[1]].view("<u2").reshape(rows//16, k//128, 16)
        result = torch.empty((n, k), dtype=torch.bfloat16)
        for start in range(0, n, 512):
            end = min(n, start+512)
            lo, hi = start+offset, end+offset
            packed = codes[lo:hi] if embed else invert_marlin(codes[lo:hi], k, bits)
            scale = scales[lo:hi] if embed else scales[lo//16:hi//16].transpose(0, 2, 1).copy()
            ref = widen(original[start:end])
            if bits == 8:
                expected, stored = qwen_w8(ref)
                equal(key, packed, expected)
                equal(key + " scales", scale, bf16(stored.astype("<f4")) if embed else stored)
            decoded = decode(packed, scale, bits, embed).reshape(end-start, k)
            result[start:end] = decoded
            if bits == 4:
                error = np.abs(decoded.float().numpy() - ref)
                if not np.isfinite(error).all():
                    raise ValueError(f"Invalid W4 values for {key}")
                self.changed += np.count_nonzero(error)
                self.count += error.size
                self.peak = max(self.peak, float(error.max()))
        if bits == 4:
            self.w4.update(entries)
        else:
            self.pack.checked.update(entries)
        return result

    def finish(self):
        if self.seen != self.raw.keys() | self.proj.keys():
            raise ValueError("Missing target tensors")
        qwen_mtp(self.src, self.pack, draft_ids(self.vocab))
        unused = {k for k in self.src.files if k.startswith((LANG, "lm_head.", "mtp."))} - self.src.used
        if unused or set(self.pack.entries) != self.w4 | self.pack.checked:
            raise ValueError(f"Incomplete pack coverage. Unused source tensors: {sorted(unused)}")
        print(f"{len(self.pack.checked)} raw/W8/MTP entries exact. {len(self.w4)} calibrated W4 "
              f"entries compared numerically. {self.changed}/{self.count} reconstructed BF16 "
              f"weights differ, max abs {self.peak:.9g}")
