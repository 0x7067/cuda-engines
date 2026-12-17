"""Record and audit the full-score replays of Qwen4 and Inkling generations."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np

from continuations import HERE, MODES, TRIALS, histories, width
from controls import proposals, verify
from greedy import save_pair, shared

HEADER = """# Greedy continuations on the original Qwen4 and Inkling checkpoints

The serial engine generated each history. Each accelerated method had
to reproduce those IDs. An independent instrumented serial replay had
to supply all scores and reproduce every winner. Counts below compare
those winners to CPU controls on the same history. A prefix of zero
means the first prediction differed. The CPU scored the forced CUDA
history. Interpreting the common prefix as a free-running CPU result
assumes causal evaluation with stable arithmetic across batch shapes
and prefix lengths. Ties use the lowest ID. This comparison measures prediction
agreement and says nothing about which choice is better.

- **Qwen4 base and Unbound v1.4** use greedy MTP depths 0–4, with
  K8V5, radix QSA and capacity 8192. The serial histories also match the
  recorded sequence hashes in the base and all three Unbound sweeps.
- **Swift** uses K8V5, capacity 262144 and the dense W8 overlay. The
  comparison checks target, suffix and DFlash on the six greedy workloads.
  The Qwen4 captures are separate from the [timings](PERFORMANCE.md).
  The BF16 and reconstructed controls use the same CPU implementation.
  Reconstruction rounds the decoded packed weights to BF16.
- **Inkling Unbound v3** uses WHT4 global and BF16 sliding-window caches
  at capacity 4096. The IDs come from all five [timed pairs](timings/final/inkling.txt).
  The original source contains NVFP4 and MXFP8 experts. The second control
  keeps the CPU hidden states and changes just the output head to the
  reconstructed INT8 values. CUDA also changes rounding, applies the
  global expert scales after reduction and weights the routed activation
  before W2. A difference from the head-only control cannot be attributed
  solely to the KV cache. The arithmetic stop is included.

The [runs](continuations.tokens) give prompts and complete generated IDs.
The [first-difference index](continuation-first.tsv) references both
score rows in the portable kit, with zero-based prompt and step indices.
See also [Qwen3.8](GREEDY.md) and [the shared fixed inputs](COMPARISONS.md).

| Pack | CPU control | Prompt | Common prefix | CPU / CUDA at first difference | Top-1 on CUDA history | Identical score rows |
|---|---|---|---:|---|---:|---:|
"""


def methods(name):
    if name == "inkling":
        return ("source", "head8")
    return ("bf16", "reconstructed-dense" if name == "swift" else "reconstructed")


def scan_scores(path, methods, rows, vocab, output):
    """Hash, compare and select from the same bytes, one block per input."""
    modes = ("serial", *methods)
    digests = {m: sha256() for m in modes}
    picks = {m: [] for m in modes}
    identical, first = {}, {}
    with ExitStack() as stack:
        files = {m: stack.enter_context((path / f"{m}.decode").open("rb")) for m in modes}
        for i, (_, generated) in enumerate(rows):
            for m in methods:
                identical[m, i] = 0
            for start in range(0, len(generated), 8):
                expected = generated[start:start+8]
                n = len(expected)
                size = n * vocab * 4
                for m, f in files.items():
                    raw = f.read(size)
                    if len(raw) != size:
                        raise ValueError(f"Truncated scores in {f.name}")
                    digests[m].update(raw)
                    scores = np.frombuffer(raw, "<f4").reshape(n, vocab)
                    ids = proposals(scores, n, vocab)
                    picks[m].extend(ids)
                    if m == "serial":
                        if ids != list(expected):
                            raise ValueError(f"Instrumented serial choices differ in {path.name}")
                        serial = scores
                        continue
                    # Compare the bits, including the sign of a zero.
                    same = np.all(scores.view("<u4") == serial.view("<u4"), axis=1)
                    identical[m, i] += int(same.sum())
                    if (m, i) not in first:
                        j = shared(ids, expected)
                        if j < n:
                            file = f"{path.name}/{m}-{i}-{start+j}.first"
                            first[m, i] = save_pair(file, vocab, scores[j], serial[j], output)
        for f in files.values():
            if f.read(1):
                raise ValueError(f"Trailing data in {f.name}")
    return picks, digests, identical, first


def capture(root, output=None):
    table = [HEADER]
    runs, winners, hashes, pairs, pins = [], [], [], [], []
    for name, trials in TRIALS.items():
        path = root / name
        raw = (path / "runs.txt").read_bytes()
        text = raw.decode("ascii")
        if not text.endswith("\n") or "\r" in text:
            raise ValueError(f"Noncanonical line endings in {name}/runs.txt")
        rows = histories(name, text)
        runs.extend(f"{name} {line}\n" for line in text.splitlines())
        hashes.append(f"{sha256(raw).hexdigest()}  {name}/runs.txt\n")
        ids = [t for _, answer in rows for t in answer]
        vocab = width(name)
        if output:
            (output / name).mkdir()
        choices, digests, same, differences = scan_scores(path, methods(name), rows, vocab, output)
        for mode, picks in choices.items():
            file = f"{name}/{mode}.decode"
            hashes.append(f"{digests[mode].hexdigest()}  {file}\n")
            winners.append("\t".join(map(str, (file, vocab, *picks))) + "\n")
            if mode == "serial":
                continue
            start = 0
            for i, (trial, (_, generated)) in enumerate(zip(trials, rows, strict=True)):
                size = len(generated)
                ix = slice(start, start + size)
                common = shared(picks[ix], generated)
                hits = sum(a == b for a, b in zip(picks[ix], generated, strict=True))
                identical = same[mode, i]
                first = "—"
                if common < size:
                    at = start + common
                    first = f"{picks[at]} / {ids[at]}"
                    entry, pin = differences[mode, i]
                    pairs.append(entry)
                    pins.append(pin)
                table.append(f"| {name} | {mode} | {trial} | {common}/{size} | {first} | "
                             f"{hits}/{size} | {identical}/{size} |\n")
                start += size
        print(f"{name} verified {len(ids)*len(MODES[name])} generated IDs and {len(ids)*3} rows", flush=True)
    return {"continuations.tokens": "".join(runs), "continuations.tsv": "".join(winners),
            "continuations.sha256": "".join(hashes), "CONTINUATIONS.md": "".join(table),
            "continuation-first.tsv": "".join(pairs), "continuation-first.sha256": "".join(pins)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    if args.record:
        args.record.mkdir()
        (args.record / "first").mkdir()
        for key, value in capture(args.root, args.record / "first").items():
            with (args.record / key).open("x") as out:
                out.write(value)
    else:
        verify(capture(args.root), HERE)
