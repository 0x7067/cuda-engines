"""Create an isolated import tree for the SM86 attention experiment."""
from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess

FILES = {
    "ops/triton_reshape_and_cache_flash.py": "b8b868ef6b2d4a9e4afb1adbe14b7b9779ae2c5aa13c89217f8f8f8254528c16",
    "ops/triton_unified_attention.py": "c67b40f3f5f5ea99164ca8d9d6614ce6b5bd685035e087e8f9a9f052966ff9f4",
    "backends/triton_attn.py": "ae6c210e37bbdacaf0f8ea2e6e3fdfd21bc175273a9fd09d61dc41aeb6ccb0bc",
}


def overlay(source, dest, int4=False):
    base = Path("v1/core" if int4 else "v1/attention")
    files = ({"kv_cache_planning.py":
              "ddeed87450a928665d3b04dca5d8787287af577a39be69152c4aa876cdd91a6e"}
             if int4 else FILES)
    targets = {base / f for f in files}
    dirs = {parent for target in targets for parent in target.parents}
    for name, digest in files.items():
        if hashlib.sha256((source / base / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected vLLM source: {name}")
    dest.mkdir()
    for directory in sorted(dirs):
        for child in (source / directory).iterdir():
            rel = directory / child.name
            if rel in dirs:
                (dest / rel).mkdir()
            elif rel in targets:
                shutil.copyfile(child, dest / rel)
            elif child.name != "__pycache__":
                (dest / rel).symlink_to(child.resolve())
    if int4:
        shutil.copyfile(Path(__file__).with_name("muse_pages.py"), dest / base / "muse_pages.py")
    filename = "int4.patch" if int4 else "sm86.patch"
    with Path(__file__).with_name(filename).open("rb") as patch:
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1"], cwd=dest / base,
                       stdin=patch, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="installed vllm package directory")
    parser.add_argument("dest", type=Path, help="empty parent directory for the shadow package")
    parser.add_argument("--int4", action="store_true", help="install only the Muse INT4 planner")
    args = parser.parse_args()
    overlay(args.source.resolve(), args.dest / "vllm", args.int4)
