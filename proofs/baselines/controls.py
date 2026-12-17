"""Record or verify a complete set of pinned logit files and proposed winners."""

import argparse
import hashlib
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qwen4/experiments/swift-gptq"))
from baseline import verify_inputs

QWEN3_KV = ("int8", "wht4")
QWEN4_KV = (*QWEN3_KV, "k8v4", "k8v5")
QWEN4 = ("bf16", "reconstructed", "kv-bf16", *("kv-" + mode for mode in QWEN4_KV))
COMPRESSED = tuple("kv-" + mode for mode in QWEN3_KV)
MODELS = {
    "swift": QWEN4 + ("reconstructed-dense", "dense8-bf16",
                      *("dense8-" + mode for mode in QWEN4_KV)),
    "unbound": QWEN4,
    "qwen4": QWEN4,
    "pi": ("bf16", "autoround", "native", *COMPRESSED),
    "terminal": ("bf16", "autoround", "native", *COMPRESSED),
    "cyber": ("bf16", "reconstructed", "native", *COMPRESSED),
    "inkling": ("source", "head8", "native"),
}

def prepare_trace(root):
    """Seed a new Qwen replay without a tokenizer or a previous model run."""
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    ids = list(map(int, (HERE / "trace.i32.txt").read_text().split()))
    if len(ids) != 128 or min(ids) < 0 or max(ids) >= 248320:
        raise ValueError("Bad held-out trace")
    root.mkdir(exist_ok=True, parents=True)
    path = root / "tokens.i32"
    if not path.exists():
        with path.open("xb") as file:
            file.write(np.array(ids, dtype="<i4").tobytes())
    verify_inputs(root, {"tokens.i32"})
    return ids


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    for model in MODELS:
        if model == "inkling":
            (root / model).mkdir(exist_ok=True)
        else:
            prepare_trace(root / model)


def dimensions(path):
    inkling = path.parts[0] == "inkling"
    if path.suffix == ".panel":
        return 128, 200058 if inkling else 248320
    if path.suffix == ".f32" and not inkling:
        return 127, 248320
    raise ValueError(f"Unknown logit format for {path}")


def outputs(model):
    for name in MODELS[model]:
        for suffix in ((".panel",) if model == "inkling" else (".f32", ".panel")):
            path = Path(model) / (name + suffix)
            n, width = dimensions(path)
            yield path, n, width


def check_space(root, reserve_percent=0):
    """Budget pending logit writes per filesystem, excluding model files."""
    if not 0 <= reserve_percent < 100:
        raise ValueError("Reserve must be a percentage from 0 to 99")
    pending = {}
    for model in MODELS:
        directory = root / model
        key = directory.stat().st_dev
        path, remaining = pending.get(key, (directory, 0))
        for name, n, width in outputs(model):
            file = root / name
            expected = 4 * n * width
            if file.exists():
                if not file.is_file() or file.stat().st_size != expected:
                    raise ValueError(f"Incomplete capture at {name}")
            else:
                if file.is_symlink():
                    raise ValueError(f"Dangling output link at {name}")
                remaining += expected
        pending[key] = path, remaining
    for path, needed in pending.values():
        usage = shutil.disk_usage(path)
        if (usage.free - needed) * 100 < usage.total * reserve_percent:
            raise ValueError(f"{path} needs {needed} bytes plus {reserve_percent}% free after capture")
    return sum(n for _, n in pending.values())


def proposals(data, rows, width):
    if data.shape != (rows, width) or data.dtype != np.dtype("<f4"):
        raise ValueError("Bad logit shape or data type")
    if any(not np.isfinite(row).all() for row in data):
        raise ValueError("Non-finite logits")
    return data.argmax(1).tolist()


def capture(root, models):
    checksums, rows = [], []
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    for model in models:
        if model != "inkling":
            verify_inputs(root / model, {"tokens.i32"})
        if model == "swift":
            verify_inputs(root / model, manifest=HERE / "swift-witness.sha256")
            verify_inputs(root / model, {"dense.w8"}, HERE / "swift-native.sha256")
        for path, n, width in outputs(model):
            file = root / path
            if file.stat().st_size != 4 * n * width:
                raise ValueError(f"Wrong size for {path}")
            data = np.memmap(file, mode="r", dtype="<f4", shape=(n, width))
            sha = hashlib.sha256(data).hexdigest()
            checksums.append(f"{sha}  {path}\n")
            ids = proposals(data, n, width)
            rows.append("\t".join(map(str, (path, width, *ids))) + "\n")
        print(f"{model} read {len(MODELS[model])} configurations", flush=True)
    return {"controls.sha256": "".join(checksums), "winners.tsv": "".join(rows)}


def verify(actual, directory):
    for name, generated in actual.items():
        expected = (directory / name).read_text()
        if generated != expected:
            a, b = generated.splitlines(), expected.splitlines()
            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            raise ValueError(f"{name} differs at line {i+1}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Create replay directories and pinned token IDs")
    mode.add_argument("--record", type=Path, help="Write proposals in a new directory instead of verifying")
    p.add_argument("--reserve-percent", type=int, help="Keep this much filesystem space free after --prepare and capture")
    p.add_argument("--models", nargs="+", choices=list(MODELS), help="Subset for a new recording")
    args = p.parse_args()
    if args.models and (not args.record or len(args.models) != len(set(args.models))):
        p.error("A subset is only supported with --record and distinct model names")
    if args.reserve_percent is not None and not args.prepare:
        p.error("--reserve-percent requires --prepare")
    if args.prepare:
        prepare(args.root)
        print(f"Remaining logit data requires {check_space(args.root, args.reserve_percent or 0)} bytes")
        raise SystemExit(0)
    actual = capture(args.root, args.models or list(MODELS))
    if args.record:
        args.record.mkdir(exist_ok=False)
        for name, data in actual.items():
            (args.record / name).write_text(data)
    else:
        verify(actual, HERE)
        print("All file hashes and proposed IDs match")
