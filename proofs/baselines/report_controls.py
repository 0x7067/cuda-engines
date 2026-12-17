"""Compare full vocabulary rows across inference controls on fixed input IDs."""

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qwen4/experiments/swift-gptq"))
from baseline import check_witness, verify_inputs
from compare import metrics
from report import read


def score(label, source, candidate, next_ids):
    if (len(next_ids) != len(source) or next_ids.min() < 0
            or next_ids.max() >= source.shape[1]):
        raise ValueError("Invalid forced targets")
    same = int(np.count_nonzero(source.argmax(1) == candidate.argmax(1)))
    numbers = metrics(source, candidate, next_ids)
    print(f"{label:24} {same:3}/{len(source)} top-1  "
          f"KL {numbers['kl']:.7f} nats  PPL ratio {numbers['ratio']:.5f}")


def read_panel(root, name, width):
    path = root / (name + ".panel")
    if path.stat().st_size != 128 * width * 4:
        raise ValueError(f"Invalid panel size for {name}")
    return np.memmap(path, dtype="<f4", mode="r", shape=(128, width))


def compare(root, base, names, inkling=False):
    if not inkling:
        verify_inputs(root, {"tokens.i32"})
        ids = np.fromfile(root / "tokens.i32", dtype="<i4")
        a = read(root, base)
    width = 200058 if inkling else 248320
    panel = HERE / ("inkling.i32.txt" if inkling else "panel.i32.txt")
    rows = [[int(x) for x in line.split()] for line in panel.read_text().splitlines()]
    if len(rows) != 4 or any(not 33 < len(t) <= 128 or min(t) < 0 or max(t) >= width for t in rows):
        raise ValueError("Expected four panel questions with 32 forced tokens")
    panel_ids = np.array([t[-32:] for t in rows])
    b = read_panel(root, base, width)
    for name in names:
        print(f"{base} vs {name}")
        if not inkling:
            x = read(root, name)
            score("Original trace", a, x, ids[1:])
            score("Assistant", a[49:], x[49:], ids[50:])
        y = read_panel(root, name, width)
        score("Panel", b, y, panel_ids.reshape(-1))
        for i, label in enumerate(("Python", "JSON", "Portuguese", "Math")):
            rows = slice(i*32, (i+1)*32)
            score(label, b[rows], y[rows], panel_ids[i])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("candidates", nargs="+")
    p.add_argument("--base")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--swift", action="store_true", help="Check both strict Swift counterexamples")
    group.add_argument("--inkling", action="store_true", help="Score the 200058-token Inkling panel")
    args = p.parse_args()
    if args.swift:
        verify_inputs(args.root, {"tokens.i32", "bf16.f32", "dense8-k8v5.f32"})
        check_witness(*(read(args.root, name)[52] for name in
                        ("bf16", "dense8-k8v5", "reconstructed-dense")))
    compare(args.root, args.base or ("source" if args.inkling else "bf16"), args.candidates, args.inkling)
