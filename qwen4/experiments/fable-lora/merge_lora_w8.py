"""Merge a PEFT LoRA adapter into a Qwen4 SWIFTW8 dense overlay.

Applies LoRA deltas (B @ A * scaling) directly onto an existing SWIFTW8\x01
overlay (e.g., heretic.w8) so qwen4-cuda can serve the fine-tuned dense
weights via --swift-dense-w8 without re-packing the 38 GB .qbin.
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "swift-gptq"))
import dense  # noqa: E402

MAGIC = b"SWIFTW8\x01"


def quantize_f32(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 tensor to SWIFTW8 uint8 + fp16 per-128-group scales."""
    groups = np.ascontiguousarray(matrix, dtype=np.float32).reshape(-1, 128)
    scales = np.maximum(np.abs(groups).max(axis=1) / 127.0, 1e-7).astype("<f2")
    values = groups * np.reciprocal(scales.astype(np.float32))[:, None]
    rounded = np.copysign(np.floor(np.abs(values) + 0.5), values)
    return (rounded.clip(-127, 127) + 128).astype("u1"), scales


def dequantize_f32(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize SWIFTW8 uint8 + fp16 scales to flat float32."""
    vals = packed.astype(np.float32).reshape(-1, 128) - 128.0
    return (vals * scales.astype(np.float32)[:, None]).reshape(-1)


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Read a safetensors file into float32 NumPy arrays without torch."""
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_base = 8 + header_len
        tensors: dict[str, np.ndarray] = {}
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            shape = tuple(meta["shape"])
            dtype = meta["dtype"]
            f.seek(data_base + start)
            raw = f.read(end - start)
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype="<f4").copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            elif dtype == "BF16":
                u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
                arr = u32.view(np.float32).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype} for {key}")
            tensors[key] = arr.reshape(shape)
        return tensors


def load_lora(adapter_dir: Path) -> tuple[dict[tuple[int, str], tuple[np.ndarray, np.ndarray]], float]:
    """Load PEFT LoRA A/B matrices keyed by (layer_idx, part_name) and scaling."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    r = cfg["r"]
    alpha = cfg["lora_alpha"]
    scaling = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r

    weights_path = adapter_dir / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing {weights_path}")
    raw = read_safetensors(weights_path)

    by_layer: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for key, arr in raw.items():
        # Match "...layers.<idx>.<part>.lora_A(.default)?.weight"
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
            by_layer.setdefault((layer_idx, part), {})["A"] = arr
        elif ".lora_B" in tail:
            part = tail.split(".lora_B", 1)[0]
            by_layer.setdefault((layer_idx, part), {})["B"] = arr

    pairs: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    for k, ab in by_layer.items():
        if "A" in ab and "B" in ab:
            pairs[k] = (ab["A"], ab["B"])
    return pairs, float(scaling)


def merge(base_w8: Path, adapter_dir: Path, out_w8: Path, scale_mult: float = 1.0) -> int:
    """Merge LoRA adapter onto base_w8 and write out_w8 atomically."""
    loras, base_scaling = load_lora(adapter_dir)
    scaling = base_scaling * scale_mult
    if not loras:
        raise ValueError(f"No LoRA layer weights found in {adapter_dir}")

    matched = 0
    tmp_out = out_w8.with_suffix(out_w8.suffix + ".tmp")
    with base_w8.open("rb") as fin, tmp_out.open("wb") as fout:
        magic = fin.read(8)
        if magic != MAGIC:
            raise ValueError(f"Expected {MAGIC!r}, got {magic!r}")
        fout.write(MAGIC)

        for i in range(40):
            for parts in dense.layer_parts(i):
                (count,) = struct.unpack("<I", fin.read(4))
                packed = np.frombuffer(fin.read(count), dtype="u1")
                scales = np.frombuffer(fin.read(2 * (count // 128)), dtype="<f2")

                has_any = any((i, p) in loras for p in parts)
                if not has_any:
                    fout.write(struct.pack("<I", count))
                    packed.tofile(fout)
                    scales.tofile(fout)
                    continue

                w = dequantize_f32(packed, scales)
                if len(parts) == 1:
                    lora_a, lora_b = loras[(i, parts[0])]
                    out_f, in_f = lora_b.shape[0], lora_a.shape[1]
                    if out_f * in_f != count:
                        raise ValueError(
                            f"Shape mismatch at layer {i} {parts[0]}: "
                            f"{out_f}x{in_f} != {count}"
                        )
                    delta = (lora_b @ lora_a) * scaling
                    w = w.reshape(out_f, in_f) + delta
                    matched += 1
                else:
                    # Concatenated parts (e.g., shared_expert gate_proj + up_proj)
                    # Both have identical size (count // len(parts)) when not all present.
                    sizes = []
                    for p in parts:
                        if (i, p) in loras:
                            la, lb = loras[(i, p)]
                            sizes.append(lb.shape[0] * la.shape[1])
                        else:
                            sizes.append(None)
                    known = [s for s in sizes if s is not None]
                    rem = count - sum(known)
                    unknown_n = sizes.count(None)
                    if unknown_n:
                        if rem % unknown_n != 0:
                            raise ValueError(f"Cannot infer split sizes for {parts}")
                        sizes = [rem // unknown_n if s is None else s for s in sizes]
                    if sum(sizes) != count:
                        raise ValueError(f"Split sizes {sizes} != {count} at layer {i} {parts}")

                    chunks = []
                    offset = 0
                    for p, sz in zip(parts, sizes):
                        chunk = w[offset : offset + sz]
                        offset += sz
                        if (i, p) in loras:
                            la, lb = loras[(i, p)]
                            delta = (lb @ la) * scaling
                            chunk = (chunk.reshape(lb.shape[0], la.shape[1]) + delta).reshape(-1)
                            matched += 1
                        chunks.append(chunk)
                    w = np.concatenate(chunks)

                new_packed, new_scales = quantize_f32(w)
                fout.write(struct.pack("<I", count))
                new_packed.tofile(fout)
                new_scales.tofile(fout)

        trailing = fin.read(1)
        if trailing:
            raise ValueError("Unexpected trailing bytes in base overlay")

    tmp_out.replace(out_w8)
    return matched


def self_test() -> None:
    """Round-trip test with synthetic SWIFTW8 + synthetic LoRA."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as td:
        tmp = Path(td)
        base = tmp / "base.w8"
        out = tmp / "merged.w8"
        adapter = tmp / "adapter"
        adapter.mkdir()

        # Build minimal 40-layer synthetic SWIFTW8 (small 16x16 matrices)
        rng = np.random.default_rng(42)
        with base.open("wb") as f:
            f.write(MAGIC)
            for i in range(40):
                for parts in dense.layer_parts(i):
                    w = rng.normal(0, 0.1, size=256 * len(parts)).astype(np.float32)
                    p, s = quantize_f32(w)
                    f.write(struct.pack("<I", w.size))
                    p.tofile(f)
                    s.tofile(f)

        # Create synthetic LoRA for layer 0 linear_attn.out_proj and layer 3 self_attn.q_proj
        # plus shared_expert gate_proj (concatenated pair)
        tensors = {
            "base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight": np.ones((4, 16), dtype=np.float32) * 0.1,
            "base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight": np.ones((16, 4), dtype=np.float32) * 0.2,
            "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight": np.ones((4, 16), dtype=np.float32) * 0.1,
            "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight": np.ones((16, 4), dtype=np.float32) * 0.2,
            "base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight": np.ones((4, 16), dtype=np.float32) * 0.1,
            "base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B.weight": np.ones((16, 4), dtype=np.float32) * 0.2,
        }
        # Write minimal safetensors file
        header = {}
        body = bytearray()
        for name, arr in tensors.items():
            raw = arr.astype("<f4").tobytes()
            header[name] = {
                "dtype": "F32",
                "shape": list(arr.shape),
                "data_offsets": [len(body), len(body) + len(raw)],
            }
            body.extend(raw)
        hb = json.dumps(header).encode()
        with (adapter / "adapter_model.safetensors").open("wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            f.write(body)
        (adapter / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}))

        matched = merge(base, adapter, out)
        assert matched == 3, f"expected 3 matched, got {matched}"
        assert out.stat().st_size == base.stat().st_size
        assert out.read_bytes() != base.read_bytes()
        print("merge_lora_w8 self-test PASSED (matched=3, exact byte size preserved)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, help="Base SWIFTW8 overlay (e.g., heretic.w8)")
    ap.add_argument("--adapter", type=Path, help="PEFT LoRA adapter directory")
    ap.add_argument("--out", type=Path, help="Output merged SWIFTW8 overlay")
    ap.add_argument("--scale", type=float, default=1.0, help="Optional LoRA strength multiplier")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic round-trip self-test")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    if not (args.base and args.adapter and args.out):
        ap.error("--base, --adapter, and --out are required unless --self-test is passed")
    matched = merge(args.base, args.adapter, args.out, scale_mult=args.scale)
    print(f"Merged {matched} LoRA tensors -> {args.out} ({args.out.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
