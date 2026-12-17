"""Alternate resident vision probes on an exclusive GPU. Save outputs, never weights."""

import argparse
from pathlib import Path
import re
from statistics import median
import subprocess

import numpy as np

SHAPES = {"qwen": (64, 5120), "qwen4": (64, 2048), "inkling": (256, 2304)}


def embedding(path, engine):
    shape = SHAPES[engine]
    if path.stat().st_size != np.prod(shape) * 2:
        raise ValueError(f"Wrong embedding size for {path}")
    bits = np.fromfile(path, dtype="<u2").astype("<u4") << 16
    values = bits.view("<f4").reshape(shape)
    if not np.isfinite(values).all():
        raise ValueError(f"Bad embedding {path}")
    return values.astype(np.float64)


def metrics(a, b):
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Inconsistent embedding shapes")
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("Invalid row norm")
    cosine = np.sum(a*b, axis=1) / norm
    rmse = np.mean((a - b)**2)**0.5
    return cosine.min(), cosine.mean(), rmse


def compare(a, b):
    low, mean, rmse = metrics(a, b)
    return f"min_cos={low:.7f} mean_cos={mean:.7f} RMSE={rmse:.7f}"


def run(engine, pack, builds, output, fixture):
    shape = SHAPES[engine]
    times = [[], []]
    files = [output / f"{engine}-{tag}.bf16" for tag in ("before", "after")]
    for i in range(5):
        for order in range(2):
            mode = order ^ (i % 2)
            path = files[mode] if i == 0 else output / f"{engine}-{i}-{mode}.bf16"
            result = subprocess.run([builds[mode] / engine, pack, path],
                                    check=True, capture_output=True, text=True)
            found = re.fullmatch(r"(\d+) x (\d+) repeat EXACT ns((?: \d+){5})", result.stdout.strip())
            if not found or tuple(map(int, found.groups()[:2])) != shape:
                raise ValueError(f"Unexpected {engine} output {result.stdout!r}")
            ns = list(map(int, found[3].split()))
            if min(ns) <= 0:
                raise ValueError("Invalid timing")
            if i and path.read_bytes() != files[mode].read_bytes():
                raise ValueError(f"Inconsistent {engine} output")
            times[mode].append(median(ns))
            print(f"{engine} pair={i+1} order={order} mode={mode} {result.stdout.strip()}", flush=True)
    a, b = (embedding(f, engine) for f in files)
    ref = embedding(fixture / f"{engine}.bf16", engine)
    exact = files[0].read_bytes() == files[1].read_bytes()
    before, after = (median(ns) / 1e6 for ns in times)
    print(f"{engine} {before:.6f} -> {after:.6f} ms speedup={before/after:.4f}x")
    print(f"{engine} before -> after identical={exact} {compare(a, b)}")
    print(f"{engine} source -> before {compare(ref, a)}")
    print(f"{engine} source -> after {compare(ref, b)}", flush=True)
    return exact


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "output", "fixtures", *SHAPES):
        p.add_argument(key, type=Path)
    p.add_argument("--require-exact", nargs="+", choices=list(SHAPES), default=[])
    args = p.parse_args()
    if args.before.resolve() == args.after.resolve():
        p.error("Expected separate builds")
    args.output.mkdir(exist_ok=False)
    for key in SHAPES:
        same = run(key, getattr(args, key), (args.before, args.after), args.output, args.fixtures)
        if key in args.require_exact and not same:
            raise SystemExit(f"Changed {key} output")
