"""Pack OpenUncensored's Glimmer edit as 52 pairs of little-endian FP32 rows."""

import hashlib
import http.client
import json
import math
import struct
import tempfile
import time
import urllib.request
from pathlib import Path

CACHE = Path("/data/development/model-cache/glimmer")
REVISION = "c3dfca9ffb812d77a89ea5976565de8da79242dc"
URL = ("https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/"
       f"resolve/{REVISION}/abliteration_edit.safetensors?download=true")
SOURCE = "75909a1e314cd9b379fbf9a9a6973b78fcfb25455551cf2d1df31442dc670888"
PACKED = "3dad515a57ddd8b48f3e862343430e660beecc5b963b0fff42ec316035110556"
WIDTH = 6656
LAYERS = 52


def verify(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch, expected {digest}")


def pack(data):
    size, = struct.unpack_from("<Q", data)
    header = json.loads(data[8:8 + size])
    body = memoryview(data)[8 + size:]

    def tensor(key, shape):
        entry = header[key]
        start, end = entry["data_offsets"]
        if (entry["dtype"] != "F32" or entry["shape"] != shape or
                not 0 <= start <= end <= len(body) or end - start != 4 * math.prod(shape)):
            raise ValueError(f"Unexpected tensor layout for {key}")
        return body[start:end]

    rows = []
    for layer in range(LAYERS):
        for writer in ("attn", "mlp"):
            key = f"V.layers.{layer}.{writer}"
            if struct.unpack("<f", tensor(key + ".s", [1])) != (1.0,):
                raise ValueError(f"Unsupported strength for {key}")
            row = tensor(key + ".V", [WIDTH, 1])
            norm2 = sum(x * x for x in struct.unpack(f"<{WIDTH}f", row))
            if not math.isclose(norm2, 1.0, rel_tol=1e-6):
                raise ValueError(f"Expected a unit vector for {key}")
            rows.append(row)
    return b"".join(rows)


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def download():
    for attempt in range(3):
        try:
            with urllib.request.urlopen(URL, timeout=30) as response:
                data = response.read(6_983_184 + 1)
            verify(data, SOURCE)
            return data
        except (OSError, http.client.IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    source = CACHE / f"edit-{SOURCE[:8]}.safetensors"
    dest = CACHE / f"edit-{PACKED[:12]}.f32"
    if source.exists():
        data = source.read_bytes()
        verify(data, SOURCE)
    else:
        data = download()
        save(source, data)
    rows = pack(data)
    verify(rows, PACKED)
    save(dest, rows)
    print(f"{PACKED}  {dest}")


if __name__ == "__main__":
    fetch()
