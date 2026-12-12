"""Score identical teacher-forced positions under reference and candidate."""

import argparse
from pathlib import Path

import numpy as np


def metrics(reference, candidate, targets=None):
    def log_probs(logits):
        x = logits.astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite logits")
        x -= x.max()
        return x - np.log(np.exp(x).sum())

    if (
        reference.shape != candidate.shape
        or not len(reference)
        or (targets is not None and len(reference) != len(targets))
    ):
        raise ValueError("Mismatched positions or vocabulary")
    kl, nll, baseline = [], [], []
    for i, (a, b) in enumerate(zip(reference, candidate)):
        p, q = log_probs(a), log_probs(b)
        kl.append((np.exp(p) * (p - q)).sum())
        if targets is not None:
            baseline.append(-p[targets[i]])
            nll.append(-q[targets[i]])
    scores = {
        "kl": np.mean(kl),
        "top1": np.mean(reference.argmax(1) == candidate.argmax(1)),
    }
    if targets is None:
        return scores
    return scores | {
        "perplexity": np.exp(np.mean(nll)),
        "ratio": np.exp(np.mean(nll) - np.mean(baseline)),
    }


def compare(root, routed):
    ids = np.fromfile(root / "tokens.i32", dtype="<i4")
    shape = (127, 248320)
    if len(ids) != 128 or ids.min() < 0 or ids.max() >= shape[1]:
        raise ValueError("Invalid token file")

    def read(name):
        path = root / (name + ".f32")
        if path.stat().st_size != np.prod(shape) * 4:
            raise ValueError(f"Invalid size for {path}")
        return np.memmap(path, dtype="<f4", mode="r", shape=shape)

    ref = read("bf16")
    for name in ["bf16", "rtn", "gptq"] + (["combined"] if routed else []):
        data = read(name)
        for start in (0, 49):  # Position 49 is the opening <think> token.
            result = metrics(ref[start:], data[start:], ids[start + 1 :])
            print(
                name,
                len(data) - start,
                "positions",
                *(f"{k}={v:.7g}" for k, v in result.items()),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--routed", action="store_true")
    args = parser.parse_args()
    compare(args.out, args.routed)
