"""Compare captured embeddings offline. No model weights or GPU needed."""

import argparse
from pathlib import Path

from controls import HERE, verify, verify_inputs
from timing import vision
from vision_pair import SHAPES, compare, embedding, metrics


def report(cpu, cuda, pair):
    names = {f"{engine}.bf16" for engine in SHAPES}
    outputs = {f"{engine}-{tag}.bf16" for engine in SHAPES for tag in ("before", "after")}
    verify_inputs(cpu, names, HERE / "vision.sha256")
    verify_inputs(cuda, names, HERE / "vision-cuda.sha256")
    verify_inputs(pair, outputs, HERE / "vision-pair.sha256")
    lines = (HERE / "timings/vision.txt").read_text().splitlines()
    runs = list(vision(lines))
    yield """# Vision controls

The same synthetic gradient and BF16 weights are used by both upstream
Transformers runs and both resident SM86 encoders. Before is `ce87479`.
After includes the `a55a69c` tiling changes. The 0.995 threshold applies
to the minimum row cosine. The byte comparison is independent. Reproducing
this report confirms the measurements, including failures. It does not
waive the threshold.

| Encoder | Reference | Candidate | Byte equal | Min cosine | Mean cosine | RMSE | ≥ 0.995 |
|---|---|---|---|---:|---:|---:|---|
"""
    for i, engine in enumerate(SHAPES):
        paths = {"CPU": cpu / f"{engine}.bf16", "CUDA": cuda / f"{engine}.bf16",
                 "before": pair / f"{engine}-before.bf16", "after": pair / f"{engine}-after.bf16"}
        values = {k: embedding(p, engine) for k, p in paths.items()}
        for a, b in (("before", "after"), ("CPU", "before"), ("CPU", "after"),
                     ("CUDA", "before"), ("CUDA", "after"), ("CPU", "CUDA")):
            same = paths[a].read_bytes() == paths[b].read_bytes()
            numbers = compare(values[a], values[b])
            if a == "before":
                if same != runs[i].label.endswith(" exact") or not lines[14*i+11].endswith(numbers):
                    raise ValueError("Different before/after result")
            elif a == "CPU" and b != "CUDA":
                if f"{engine} source -> {b} {numbers}" not in lines[14*i+12:14*i+14]:
                    raise ValueError("Different upstream comparison")
            low, mean, rmse = metrics(values[a], values[b])
            status = "pass" if low >= .995 else "FAIL"
            yield (f"| {engine} | {a} | {b} | {'yes' if same else 'no'} | {low:.7f} | {mean:.7f} "
                   f"| {rmse:.7f} | {status} |\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "cuda", "pair"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--print", action="store_true", help="Preview a new report")
    args = parser.parse_args()
    text = "".join(report(args.cpu, args.cuda, args.pair))
    if not args.print:
        verify({"VISION.md": text}, HERE)
    print(text, end="")
