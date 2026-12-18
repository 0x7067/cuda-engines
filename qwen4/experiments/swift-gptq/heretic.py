"""Patch verified Swift W8 with the 44 BF16 tensors in OS-Software's NOTICE.txt."""

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import dense

REV = "957ef262b83d3512d6b193741c1046c667105d21"
URL = f"https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic/resolve/{REV}"
PINNED_SHA256 = "cc0f0f6d6d1028e37c5fdd44d9193ade3bc24a9b2b3f19dddd055fc705cedc00"


def fetch(shard, start, end):
    url = f"{URL}/model-{shard:05}-of-00033.safetensors"
    data = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--max-time",
            "120",
            "--range",
            f"{start}-{end - 1}",
            "--max-filesize",
            str(end - start),
            url,
        ]
    )
    if len(data) != end - start:
        raise ValueError(f"Short read from shard {shard}")
    return data


def header(shard):
    data = fetch(shard, 0, 1 << 20)
    base = 8 + struct.unpack_from("<Q", data)[0]
    result = {}
    for key, entry in json.loads(data[8:base]).items():
        if key != "__metadata__" and entry["dtype"] == "BF16":
            start, end = entry["data_offsets"]
            result[key] = (shard, base + start, base + end)
    return result


def edits(f):
    if f.read(8) != b"SWIFTW8\x01":
        raise ValueError("Unsupported overlay format")
    for i in range(40):
        for parts in dense.layer_parts(i):
            (count,) = struct.unpack("<I", f.read(4))
            if i >= 18 and parts[0] in (
                "linear_attn.out_proj",
                "self_attn.o_proj",
                "mlp.shared_expert.down_proj",
            ):
                yield (
                    f"model.language_model.layers.{i}.{parts[0]}.weight",
                    f.tell(),
                    count,
                )
            f.seek(count + 2 * (count // 128), 1)


def verified(path):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == PINNED_SHA256


def build(out):
    import numpy as np

    source = out / "dense.w8"
    if not dense.cached(source):
        raise ValueError("Prepare the pinned original Swift W8 overlay first")
    with source.open("rb") as f:
        changes = list(edits(f))
    if len(changes) != 44:
        raise ValueError("Unexpected Swift overlay layout")
    with ThreadPoolExecutor(6) as pool:
        ranges = {}
        for entries in pool.map(header, [20, 28, 31, 32, 33]):
            ranges.update(entries)
        with (
            TemporaryDirectory(dir=out) as temp,
            (Path(temp) / "overlay").open("wb") as f,
        ):
            with source.open("rb") as original:
                shutil.copyfileobj(original, f)
            keys = [k for k, _, _ in changes]
            for (_, offset, count), raw in zip(
                changes, pool.map(lambda k: fetch(*ranges[k]), keys)
            ):
                if len(raw) != 2 * count:
                    raise ValueError("Tensor size mismatch")
                packed, scales = dense.quantize(np.frombuffer(raw, dtype="<u2"))
                f.seek(offset)
                packed.tofile(f)
                scales.tofile(f)
            f.close()
            tmp = Path(f.name)
            if not verified(tmp):
                raise ValueError("Heretic W8 checksum mismatch")
            tmp.replace(out / "heretic.w8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not verified(args.out / "heretic.w8"):
        if args.check:
            raise SystemExit(1)
        build(args.out)
