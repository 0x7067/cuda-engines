"""Fetch pinned Muse Marlin checkpoints and verify each file before publishing."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path('/data/development/model-cache/glimmer/vllm')
PINS = {
    "target": ("GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-vLLM", "746ae417c1bf74be37e356311e832d87fe8d1967"),
    "assistant": ("GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-assistant-vLLM", "a1902fe681e3a827df540a378397a084a41fa1aa"),
}


def fetch(task):
    name, repo, rev, f = task
    filename = f["rfilename"]
    if Path(filename).name != filename or filename in ("", ".", ".."):
        raise ValueError(filename)
    dest = ROOT / (name + "-" + rev[:8]) / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(filename + ".part")
    if not dest.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "5", "--max-time", "600",
                        "-o", str(temp), f"https://huggingface.co/{repo}/resolve/{rev}/{filename}"],check=True)
    src = dest if dest.exists() else temp
    size = src.stat().st_size
    if size != f["size"]:
        raise ValueError(filename)
    if "lfs" in f:
        with src.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = f["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {size}\0".encode() + src.read_bytes()).hexdigest()
        expected = f["blobId"]
    if digest != expected:
        raise ValueError(filename)
    if src == temp:
        temp.replace(dest)
    return size


if __name__ == "__main__":
    tasks = []
    for name, (repo, rev) in PINS.items():
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",timeout=30) as response:
            meta = json.load(response)
        if meta["sha"] != rev:
            raise ValueError(repo)
        tasks.extend((name,repo,rev,f) for f in meta["siblings"])
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        sizes = list(pool.map(fetch, tasks))
    print(f"Verified {len(sizes)} files, {sum(sizes)} bytes")
