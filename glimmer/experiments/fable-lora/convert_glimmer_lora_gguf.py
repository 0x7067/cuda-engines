#!/usr/bin/env python3
"""Convert a PEFT LoRA adapter for Muse-Glimmer-1.5-30B / Amuse-Glummer-30B to GGUF F16.

Produces a GGUF v3 adapter file matching llama.cpp's `muse-glimmer` schema
(identical layout to Amuse-Glummer-30B-v1-LoRA-F16.gguf), ready to pass via
`--lora <out.gguf>` or `--lora-scaled <out.gguf> <scale>` to glimmer-cuda.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

GGUF_PY = Path(__file__).resolve().parents[2] / "build" / "llama-turbo" / "gguf-py"
if GGUF_PY.is_dir():
    sys.path.insert(0, str(GGUF_PY))
import gguf  # noqa: E402

PART_MAP = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.gate_proj": "attn_gate.weight",
    "self_attn.o_proj": "attn_output.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
}


def read_safetensors_f32(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        base = 8 + header_len
        out: dict[str, np.ndarray] = {}
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            shape = tuple(meta["shape"])
            dtype = meta["dtype"]
            f.seek(base + start)
            raw = f.read(end - start)
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype="<f4").copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            elif dtype == "BF16":
                arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).copy()
            else:
                raise ValueError(f"Unsupported dtype {dtype} for {key}")
            out[key] = arr.reshape(shape)
        return out


def convert(adapter_dir: Path, out_gguf: Path, name: str = "Muse Glimmer Fable 5.1 LoRA") -> int:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    alpha = float(cfg["lora_alpha"])
    raw = read_safetensors_f32(adapter_dir / "adapter_model.safetensors")

    entries: list[tuple[str, np.ndarray]] = []
    for key, arr in sorted(raw.items()):
        marker = "layers."
        pos = key.find(marker)
        if pos == -1:
            continue
        rest = key[pos + len(marker) :]
        dot = rest.find(".")
        if dot == -1:
            continue
        layer_idx = int(rest[:dot])
        tail = rest[dot + 1 :]
        if ".lora_A" in tail:
            part = tail.split(".lora_A", 1)[0]
            suffix = "lora_a"
        elif ".lora_B" in tail:
            part = tail.split(".lora_B", 1)[0]
            suffix = "lora_b"
        else:
            continue
        gguf_part = PART_MAP.get(part)
        if gguf_part is None:
            raise ValueError(f"Unmapped PEFT module {part!r} in {key}")
        # PEFT stores lora_A as (r, in) and lora_B as (out, r); GGUFWriter reverses dims
        # on write so C-order (r, in) -> GGUF [in, r], (out, r) -> GGUF [r, out].
        gguf_name = f"blk.{layer_idx}.{gguf_part}.{suffix}"
        entries.append((gguf_name, arr.astype(np.float16)))

    if not entries:
        raise ValueError(f"No LoRA tensors found in {adapter_dir}")

    tmp_out = out_gguf.with_suffix(out_gguf.suffix + ".tmp")
    writer = gguf.GGUFWriter(str(tmp_out), arch="muse-glimmer")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string("adapter.type", "lora")
    writer.add_name(name)
    writer.add_float32("adapter.lora.alpha", alpha)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    for gguf_name, tensor in entries:
        writer.add_tensor(gguf_name, tensor, raw_dtype=gguf.GGMLQuantizationType.F16)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tmp_out.replace(out_gguf)
    return len(entries)


def self_test() -> None:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as td:
        tmp = Path(td)
        adapter = tmp / "adapter"
        adapter.mkdir()
        out = tmp / "test.gguf"
        tensors = {
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": np.ones((16, 64), dtype=np.float32),
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": np.ones((32, 16), dtype=np.float32),
            "base_model.model.model.language_model.layers.0.self_attn.gate_proj.lora_A.weight": np.ones((16, 64), dtype=np.float32),
            "base_model.model.model.language_model.layers.0.self_attn.gate_proj.lora_B.weight": np.ones((32, 16), dtype=np.float32),
        }
        header = {}
        body = bytearray()
        for k, v in tensors.items():
            raw = v.astype("<f4").tobytes()
            header[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [len(body), len(body) + len(raw)]}
            body.extend(raw)
        hb = json.dumps(header).encode()
        with (adapter / "adapter_model.safetensors").open("wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            f.write(body)
        (adapter / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 16}))

        n = convert(adapter, out)
        assert n == 4
        r = gguf.GGUFReader(str(out))
        shapes = {t.name: t.shape.tolist() for t in r.tensors}
        assert shapes["blk.0.attn_q.weight.lora_a"] == [64, 16], shapes
        assert shapes["blk.0.attn_q.weight.lora_b"] == [16, 32], shapes
        assert shapes["blk.0.attn_gate.weight.lora_a"] == [64, 16], shapes
        assert shapes["blk.0.attn_gate.weight.lora_b"] == [16, 32], shapes
        print("convert_glimmer_lora_gguf self-test PASSED:", shapes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, help="PEFT LoRA adapter directory")
    ap.add_argument("--out", type=Path, help="Output GGUF F16 LoRA path")
    ap.add_argument("--name", default="Muse Glimmer Fable 5.1 LoRA")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.adapter and args.out):
        ap.error("--adapter and --out are required unless --self-test is passed")
    n = convert(args.adapter, args.out, name=args.name)
    print(f"Converted {n} LoRA tensors -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
