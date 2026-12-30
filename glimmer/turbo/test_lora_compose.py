"""Unit tests for glimmer/turbo/lora_compose.py."""

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_compose as lc


def _f32_to_bf16_bytes(vals):
    u32 = struct.unpack(f"<{len(vals)}I", struct.pack(f"<{len(vals)}f", *vals))
    # Round-to-nearest-even BF16
    u16 = []
    for x in u32:
        lsb = (x >> 16) & 1
        u16.append(((x + 0x7FFF + lsb) >> 16) & 0xFFFF)
    return struct.pack(f"<{len(u16)}H", *u16)


def _write_safetensors(path: Path, tensors):
    """tensors: dict[name -> (dtype, shape, raw_bytes)]"""
    header = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(body)]}
    hbytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + bytes(body))


def _matmul_delta(pair: lc.LoraPair):
    """Compute B @ A in FP32 from a LoraPair's F16 bytes."""
    a = struct.unpack(f"<{pair.rank * pair.in_features}e", pair.a_bytes)
    b = struct.unpack(f"<{pair.out_features * pair.rank}e", pair.b_bytes)
    out = [0.0] * (pair.out_features * pair.in_features)
    for n in range(pair.out_features):
        for k in range(pair.in_features):
            s = 0.0
            for r in range(pair.rank):
                s += b[n * pair.rank + r] * a[r * pair.in_features + k]
            out[n * pair.in_features + k] = s
    return out


class LoraComposeTests(unittest.TestCase):
    def test_peft_scaling_options(self):
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "adapter.safetensors"
            cfg = sf.with_name("adapter_config.json")
            name = "base_model.model.language_model.layers.3.self_attn.o_proj"
            ones = struct.pack("<4f", 1, 1, 1, 1)
            _write_safetensors(sf, {
                name + ".lora_A.weight": ("F32", [4, 1], ones),
                name + ".lora_B.weight": ("F32", [1, 4], ones),
            })
            for rs, alpha, expected in [(False, 2, 2), (True, 2, 4), (False, 0, 0)]:
                cfg.write_text(json.dumps({"lora_alpha": alpha, "use_rslora": rs}))
                pairs, _ = lc.load_adapter(sf)
                self.assertEqual(_matmul_delta(pairs["blk.3.attn_output.weight"]), [expected])
            for key in ("alpha_pattern", "use_dora", "fan_in_fan_out"):
                cfg.write_text(json.dumps({key: True}))
                with self.assertRaisesRegex(ValueError, key):
                    lc.load_adapter(sf, alpha=2.0)

    def test_convert_rank1_bf16_pads_to_rank2_and_preserves_delta(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a_vals = [0.25, -0.5, 0.125, 0.75]
            b_vals = [0.5, -0.25, 1.0]
            sf = root / "think.safetensors"
            _write_safetensors(
                sf,
                {
                    "base_model.model.language_model.layers.3.self_attn.o_proj.lora_A.weight": (
                        "BF16",
                        [1, 4],
                        _f32_to_bf16_bytes(a_vals),
                    ),
                    "base_model.model.language_model.layers.3.self_attn.o_proj.lora_B.weight": (
                        "BF16",
                        [3, 1],
                        _f32_to_bf16_bytes(b_vals),
                    ),
                },
            )
            (root / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 1}))

            pairs, arch = lc.load_adapter(sf)
            self.assertEqual(arch, "muse-glimmer")
            composed = lc.compose_adapters([pairs])
            out = root / "think.gguf"
            lc.write_gguf_lora(out, composed, name="test-think")

            reloaded, arch2 = lc.load_adapter(out)
            self.assertEqual(arch2, "muse-glimmer")
            p = reloaded["blk.3.attn_output.weight"]
            self.assertEqual((p.in_features, p.out_features, p.rank), (4, 3, 2))
            got = _matmul_delta(p)
            expected = [b * a for b in b_vals for a in a_vals]
            for g, e in zip(got, expected):
                self.assertAlmostEqual(g, e, places=3)

    def test_compose_additive_and_harmonizes_fused_group_with_alpha_zero(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Base adapter: rank 2 on blk.51.attn_{q,k,v,gate} and blk.3.attn_output
            base_pairs = {}
            for mod, in_f, out_f, val_a, val_b in (
                ("blk.51.attn_q.weight", 4, 2, 0.5, 0.25),
                ("blk.51.attn_k.weight", 4, 2, -0.5, 0.5),
                ("blk.51.attn_v.weight", 4, 2, 0.25, -0.5),
                ("blk.51.attn_gate.weight", 4, 2, 1.0, 0.5),
                ("blk.3.attn_output.weight", 4, 3, 0.5, -0.25),
            ):
                a_raw = struct.pack(f"<{2 * in_f}e", *([val_a] * in_f + [val_a * 0.5] * in_f))
                b_raw = struct.pack(f"<{out_f * 2}e", *([val_b, -val_b] * out_f))
                base_pairs[mod] = lc.LoraPair(in_f, out_f, 2, a_raw, b_raw)
            base_gguf = root / "base.gguf"
            lc.write_gguf_lora(base_gguf, base_pairs, name="base-r2")

            # Rank-1 thinkingless-like adapter on blk.51.attn_gate only
            sf = root / "r1.safetensors"
            a1 = [0.25, -0.25, 0.5, -0.5]
            b1 = [0.75, -0.25]
            _write_safetensors(
                sf,
                {
                    "base_model.model.language_model.layers.51.self_attn.gate_proj.lora_A.weight": (
                        "F32",
                        [1, 4],
                        struct.pack("<4f", *a1),
                    ),
                    "base_model.model.language_model.layers.51.self_attn.gate_proj.lora_B.weight": (
                        "F32",
                        [2, 1],
                        struct.pack("<2f", *b1),
                    ),
                },
            )

            ad_base, _ = lc.load_adapter(base_gguf)
            ad_r1, _ = lc.load_adapter(sf, alpha=1.0)
            composed = lc.compose_adapters([ad_base, ad_r1])

            # All four layer-51 QKV+gate projections must be harmonized to rank 4;
            # untouched layer-3 attn_output stays rank 2.
            for m in ("attn_q", "attn_k", "attn_v", "attn_gate"):
                self.assertEqual(composed[f"blk.51.{m}.weight"].rank, 4)
            self.assertEqual(composed["blk.3.attn_output.weight"].rank, 2)

            out = root / "composed.gguf"
            lc.write_gguf_lora(out, composed, name="composed")

            # Mixed ranks => adapter.lora.alpha must be 0.0 so llama.cpp uses scale=1.0 per tensor.
            reloaded, _ = lc.load_adapter(out)
            for key in ("blk.51.attn_q.weight", "blk.3.attn_output.weight"):
                got = _matmul_delta(reloaded[key])
                exp = _matmul_delta(base_pairs[key])
                for g, e in zip(got, exp):
                    self.assertAlmostEqual(g, e, places=4)

            got_gate = _matmul_delta(reloaded["blk.51.attn_gate.weight"])
            exp_base = _matmul_delta(base_pairs["blk.51.attn_gate.weight"])
            exp_r1 = [b * a for b in b1 for a in a1]
            for g, eb, er in zip(got_gate, exp_base, exp_r1):
                self.assertAlmostEqual(g, eb + er, places=4)

    def test_rejects_rank_above_u4_limit(self):
        a = lc.LoraPair(4, 2, 20, b"\x00" * (2 * 4 * 20), b"\x00" * (2 * 2 * 20))
        b = lc.LoraPair(4, 2, 16, b"\x00" * (2 * 4 * 16), b"\x00" * (2 * 2 * 16))
        with self.assertRaises(ValueError):
            lc.compose_adapters([{"blk.3.attn_output.weight": a}, {"blk.3.attn_output.weight": b}])

    def test_parse_input_spec_with_scale(self):
        self.assertEqual(lc.parse_input_spec("/tmp/a.gguf"), (Path("/tmp/a.gguf"), 1.0))
        self.assertEqual(lc.parse_input_spec("/tmp/a.safetensors:0.75"), (Path("/tmp/a.safetensors"), 0.75))


if __name__ == "__main__":
    unittest.main()
