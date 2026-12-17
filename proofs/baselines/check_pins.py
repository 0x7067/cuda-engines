"""Require a checksum for every input consumed by a numerical fixture check."""

import argparse
import hashlib
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SWIFT = ("bf16", "dense8-k8v5", "reconstructed-dense")
FIXED = {
    "swift-row52": {s + ".row52" for s in SWIFT},
    "swift-witness": {"tokens.i32", *(s + ".f32" for s in SWIFT)},
    "target/sample": {"0.prefix", "0.panel"},
    "qsa-decode": {f"{length}/{file}" for length in (4096, 16384)
                   for file in ("prompt.i32", "binary.f32", "radix.f32")},
    "sparse": {f"{trial}/{side}/{file}" for trial in ("code", "json", "portuguese", "repeat")
               for side in ("before", "after") for file in ("prompt.i32", "rows.bin")},
}
INDEXED = {"first": 16, "continuation-first": 24, "repeats": None}


def required(name, base=HERE):
    if name in FIXED:
        return FIXED[name]
    size = INDEXED[name]
    paths = [line.partition("\t")[0] for line in (base / (name + ".tsv")).read_text().splitlines()]
    if not paths or len(paths) != len(set(paths)) or (size is not None and len(paths) != size):
        raise ValueError("Missing or duplicate score paths in " + name)
    return set(paths)


def verify(name, root, base=HERE):
    expected = required(name, base)
    pins = {}
    for line in (base / (name + ".sha256")).read_text().splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  ([\w./-]+)", line, flags=re.ASCII)
        if m is None:
            raise ValueError(f"Malformed {name} checksum")
        sha, path = m.groups()
        if path in pins or any(p in ("", ".", "..") for p in path.split("/")):
            raise ValueError(f"Invalid or duplicate {name} path {path}")
        pins[path] = sha
    if pins.keys() != expected:
        raise ValueError(f"Unexpected {name} checksum set: {sorted(pins.keys() ^ expected)}")
    for path, sha in pins.items():
        with (root / path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Changed {name} input {path}")
    print(f"Verified all {len(pins)} {name} inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(*FIXED, *INDEXED))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    verify(args.name, args.root)
