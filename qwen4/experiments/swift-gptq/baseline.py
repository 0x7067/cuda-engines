"""Recheck the held-out Swift BF16 witness, independently of GPU parity."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from compare import metrics
from report import read

PINS = Path(__file__).resolve().parents[3] / "proofs/baselines/swift-eval.sha256"


def verify_inputs(root, names=None, manifest=PINS):
    seen = set()
    for line in manifest.read_text().splitlines():
        sha, name = line.split()
        if names is not None and name not in names:
            continue
        if name in seen:
            raise ValueError(f"Duplicate digest for {name}")
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Unexpected digest for {name}")
        seen.add(name)
    if not seen or (names is not None and seen != set(names)):
        raise ValueError("Missing required digests")


def exact_units(logits):
    # All pinned logits have exact dyadic representations on this grid.
    # The bound also keeps all differences and spans within signed int64.
    scaled = np.ldexp(logits.astype(np.float64), 32)
    if not np.all(np.abs(scaled) < 2**60) or not np.array_equal(scaled, np.trunc(scaled)):
        raise ValueError("Non-finite or out-of-grid logits")
    return scaled.astype(np.int64)


def check_witness(source, candidate, reconstructed=None):
    # Check the data premises of both witnesses in Reference.lean. A strict
    # runner-up bound is checked over the entire vocabulary in both rows.
    rows = [(source, 1698, 149, 144), (candidate, 6851, 148, 147)]
    if reconstructed is not None:
        rows.append((reconstructed, 6851, 145, 142))
    for row, token, peak, rest in rows:
        unit = 2**29
        values = exact_units(row)
        if values.shape != (248320,) or values[token] != peak * unit:
            raise ValueError(f"Wrong winner score for token {token}")
        if max(values[:token].max(), values[token + 1 :].max()) > rest * unit:
            raise ValueError(f"Wrong runner-up bound for token {token}")


def stable(a, b):
    # Reference.stable_span is sufficient, not necessary. A false result
    # means the margin test is inconclusive, even for identical tied rows.
    x = exact_units(a)
    error = exact_units(b) - x
    runner, best = np.partition(x, -2)[-2:]
    return best - runner > error.max() - error.min()


def report(root, fresh=None):
    verify_inputs(root)
    if fresh is not None:
        verify_inputs(fresh, {"tokens.i32", "bf16.f32"})
    ids = np.fromfile(root / "tokens.i32", dtype="<i4")
    source = read(fresh or root, "bf16")
    check_witness(source[52], read(root, "dense8-k8v5")[52])
    print("Swift BF16 vs mixed W8/K8V5 at row 52: token 1698 vs 6851")
    for name in ("kv-wht4", "dense8-k8v5"):
        native = read(root, name)
        certificates = np.array([stable(a, b) for a, b in zip(source, native)])
        same = source.argmax(1) == native.argmax(1)
        if (certificates & ~same).any():
            raise AssertionError("Margin check contradicts measured argmax")
        for start in (0, 49):
            score = metrics(source[start:], native[start:], ids[start+1:])
            print(f"{name} rows {start}..126: {same[start:].sum()}/{len(same)-start} "
                  f"top-1 matches, {certificates[start:].sum()} by margin, "
                  f"KL={score['kl']:.7f} nats, PPL/BF16={score['ratio']:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fresh", type=Path, help="Independent reference.py output to verify")
    args = parser.parse_args()
    report(args.root, args.fresh)
