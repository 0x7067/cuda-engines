"""Build a Swift-only W8 overlay from BF16 without reading the routed experts."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

ROOT = Path("/data/development/model-cache/swift-qwen4")


# Exact output of the pinned Swift revision. Never reuse a shape-only match.
PINNED_SHA256 = "f6dc801cf73e8fb34dac46a5229885de4534427ae0486eef07f41bfb3d4268ca"


def cached(path):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == PINNED_SHA256


def quantize(matrix):
    import numpy as np

    groups = (matrix.astype(np.uint32) << 16).view(np.float32).reshape(-1, 128)
    scales = np.maximum(np.abs(groups).max(1) / 127, 1e-7).astype("<f2")
    values = groups * np.reciprocal(scales.astype(np.float32))[:, None]
    rounded = np.copysign(np.floor(np.abs(values) + 0.5), values)
    return (rounded.clip(-127, 127) + 128).astype("u1"), scales


def build(root, out):
    import numpy as np

    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(name):
        key = f"model.language_model.layers.{i}.{name}.weight"
        path = root / index[key]
        if not path.exists():
            # Individual BF16 range exports for the sparse outlying shards.
            return np.fromfile(root / (key + ".bf16"), dtype="<u2")
        with path.open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(size))[key]
            if meta["dtype"] != "BF16":
                raise ValueError(key)
            start, end = meta["data_offsets"]
            f.seek(8 + size + start)
            return np.fromfile(f, dtype="<u2", count=(end - start) // 2)

    with (out / "dense.tmp").open("wb") as f:
        f.write(b"SWIFTW8\x01")
        for i in range(40):
            names = (
                ["self_attn." + c + "_proj" for c in "qkvo"]
                if i % 4 == 3
                else [
                    "linear_attn." + c for c in ("in_proj_qkv", "in_proj_z", "out_proj")
                ]
            )
            for parts in [[n] for n in names] + [
                ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
                ["mlp.shared_expert.down_proj"],
            ]:
                weight = np.concatenate([read(n) for n in parts])
                f.write(struct.pack("<I", weight.size))
                packed, scale = quantize(weight)
                packed.tofile(f)
                scale.tofile(f)
            print("packed", i, flush=True)
    if root == ROOT and not cached(out / "dense.tmp"):
        raise ValueError("New overlay differs from the pinned Swift checksum")
    (out / "dense.tmp").replace(out / "dense.w8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the cached overlay without loading NumPy",
    )
    args = parser.parse_args()
    if args.check:
        raise SystemExit(0 if cached(args.out / "dense.w8") else 1)
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.rebuild and args.root == ROOT and cached(args.out / "dense.w8"):
        print("Reusing verified Swift W8 overlay")
    else:
        build(args.root, args.out)
