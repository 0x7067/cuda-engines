"""Report the same fixed-token comparisons on every supported pack."""

import argparse
from pathlib import Path

import numpy as np

import controls
from report_controls import HERE, metrics, read, read_panel


def pairs(model):
    """Change one variable per step. Always compare codecs with the same BF16 KV."""
    src, weights, native = controls.MODELS[model][:3]
    yield src, native
    yield src, weights
    yield weights, native
    if model == "inkling":
        return
    if model in {"swift", "unbound", "qwen4"}:
        modes = controls.QWEN4_KV
    else:
        modes = controls.QWEN3_KV
    for mode in modes:
        yield native, "kv-" + mode
        yield src, "kv-" + mode
    if model == "swift":
        yield src, "reconstructed-dense"
        yield "reconstructed-dense", "dense8-bf16"
        yield src, "dense8-bf16"
        for mode in modes:
            yield "dense8-bf16", "dense8-" + mode
            yield src, "dense8-" + mode
        yield "kv-k8v5", "dense8-k8v5"


def format_row(model, ref, test, group, a, b, targets):
    if targets.shape != (len(a),) or targets.min() < 0 or targets.max() >= a.shape[1]:
        raise ValueError("Out-of-range forced token")
    values = metrics(a, b, targets)
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Non-finite result")
    matches = int((a.argmax(1) == b.argmax(1)).sum())
    identical = int((a.view("<u4") == b.view("<u4")).all(1).sum())
    return (f"| {model} | {ref} | {test} | {group} | {matches}/{len(a)} | {identical}/{len(a)} "
            f"| {values['kl']:.7f} | {values['ratio']:.5f} |\n")


def report(root):
    yield """# Matched input controls

Every row compares the same input prefix and forced next token. The trace
has 127 positions. The panel has 32 positions each for Python, JSON,
Portuguese and arithmetic. Inkling has its own tokenizer and panel.
A match uses the lowest-index maximum. Byte equality covers the whole
vocabulary in the captured binary32 arrays, including the sign of zero.
KL is mean KL(reference ‖ candidate) in nats. The perplexity ratio is
candidate divided by reference on the forced targets. Small panels
cannot establish task accuracy or production quality. See the
[reproduction guide](README.md) for the precise checkpoints and controls.

| Pack | Reference | Candidate | Input | Top-1 | Identical rows | KL | PPL ratio |
|---|---|---|---|---:|---:|---:|---:|
"""
    for model in controls.MODELS:
        inkling = model == "inkling"
        width = 200058 if inkling else 248320
        directory = root / model
        panel = HERE / ("inkling.i32.txt" if inkling else "panel.i32.txt")
        rows = [[int(x) for x in line.split()] for line in panel.read_text().splitlines()]
        ids = np.array([t[-32:] for t in rows]).reshape(-1)
        if not inkling:
            trace = np.fromfile(directory / "tokens.i32", dtype="<i4")[1:]
        for ref, test in pairs(model):
            if not inkling:
                yield format_row(model, ref, test, "trace", read(directory, ref),
                                 read(directory, test), trace)
            yield format_row(model, ref, test, "panel", read_panel(directory, ref, width),
                             read_panel(directory, test, width), ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--record", type=Path, help="Write proposed files to a new directory")
    args = p.parse_args()
    result = controls.capture(args.root, controls.MODELS)
    if not args.record:
        controls.verify(result, HERE)
    result["COMPARISONS.md"] = "".join(report(args.root))
    if args.record:
        args.record.mkdir(exist_ok=False)
        for name, data in result.items():
            (args.record / name).write_text(data)
    else:
        controls.verify(result, HERE)
        print("Hashes, proposed winners and measured comparisons match")
