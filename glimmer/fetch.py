"""Fetch Meta's matched Muse Glimmer 1.5 QAT target and DFlash assistant."""

import hashlib
import subprocess
from pathlib import Path

CACHE = Path("/data/development/model-cache/glimmer")
REVISION = "916bf4e6737f6e99751310a7d4c569f21da516aa"
BASE = f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/{REVISION}"
TARGET = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
# SHA-256 from the Git LFS pointers at REVISION.
FILES = {
    TARGET: "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
    "dflash-" + TARGET: "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch for {path}. Move it aside and retry.")
    print(f"{expected}  {path.name.removesuffix('.part')}", flush=True)


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        final = CACHE / name
        if final.exists():
            verify(final, expected)
            continue
        part = CACHE / (name + ".part")
        if not part.exists() or (CACHE / (part.name + ".aria2")).exists():
            subprocess.run([
                "aria2c", "--disable-ipv6=true", "--continue=true",
                "--auto-file-renaming=false", "--file-allocation=none",
                "-x8", "-s8", "-k16M", "-o", part.name, f"{BASE}/{name}",
            ], cwd=CACHE, check=True)
        verify(part, expected)
        part.replace(final)


if __name__ == "__main__":
    fetch()
