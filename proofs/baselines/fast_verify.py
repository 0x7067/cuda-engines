"""Check the opt-in Swift DFlash verifier against default and serial decoding."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
import re

from continuations import HERE, TRIALS, check_record, histories
from timing import require

TRIAL = TRIALS["swift"]
V = 248320
LIMIT = 128
LOG = HERE / "timings/fast-verify.txt"


def parse(log, records):
    ref = histories("swift", "".join(row[6:] for row in records.splitlines(keepends=True)
                                      if row.startswith("swift ")))
    lines = log.splitlines()
    require(len(lines) == 16, "Expected six traces and ten samples")
    cases = {}
    for i, name in enumerate(TRIAL):
        m = re.fullmatch(rf"fast_ids name={name} common=(\d+) same_history=(\d+) "
                         r"identical=1 first_score=1 ids=([0-9,]+)", lines[i])
        require(m, "Missing trial or changed score drift")
        fast = list(map(int, m[3].split(",")))
        serial = ref[i][1][:LIMIT]
        require(len(fast) == LIMIT and max(fast) < V and
                {248044, 248046}.isdisjoint(serial + fast),
                "Invalid or stopped trace")
        n = next((k for k, (x, y) in enumerate(zip(serial, fast)) if x != y), LIMIT)
        require(n > 0 and int(m[1]) == n and int(m[2]) == min(n + 1, LIMIT),
                "Incorrect common prefix")
        if n < LIMIT:
            cases[name] = (n, serial[n], fast[n])
    require(list(cases) == ["chat", "math", "pt", "json"], "Unexpected counterexamples")
    times = [[], []]
    for j, line in enumerate(lines[6:]):
        pair, order = j // 2 + 1, j % 2
        fast = (pair + order + 1) % 2
        m = re.fullmatch(rf"fast_verify pair={pair} order={order} fast={fast} "
                         rf"tokens=762 steps={239+fast} ns=([1-9][0-9]*)", line)
        require(m, "Malformed duration, step count or run order")
        times[fast].append(int(m[1]))
    return cases, times


def artifacts(root, serial, cases):
    import numpy as np
    from disagreements import top_two

    hashes, index = [], []
    if serial:
        require(serial.stat().st_size == 6*192*V*4, "Wrong serial capture size")
    for name, (n, x, y) in cases.items():
        path = root / f"{name}.first"
        buf = path.read_bytes()
        require(len(buf) == 8*V, "Partial first-difference pair")
        if serial:
            with serial.open("rb") as f:
                f.seek((TRIAL.index(name)*192 + n)*4*V)
                require(f.read(V*4) == buf[:V*4], "Default row differs from serial")
        ranks = []
        for row, winner in zip(np.frombuffer(buf, "<f4").reshape(2, V), (x, y)):
            require(not (row.view("<u4") & 65535).any(), "Not BF16 expanded to F32")
            top = top_two(row, winner)
            require(top is not None, "Tied winner")
            ranks.extend(top)
        index.append("\t".join(map(str, [path.name, "swift", "default", "fast", n, V, *ranks])))
        hashes.append(f"{sha256(buf).hexdigest()}  {path.name}")
    return {"fast-verify.tsv": "\n".join(index) + "\n", "fast-verify.sha256": "\n".join(hashes) + "\n"}


def report(log, cases, times):
    old, new = map(median, times)
    data = "\n".join(f"| {name} | {n+1} | {x} | {y} |" for name, (n, x, y) in cases.items())
    return f"""# Swift's optional fast verifier changes predictions

On the RTX 3090, `--fast-verify` changed 4 of 6 greedy continuations.
The first 128 default IDs on each prompt agreed with [serial greedy
decoding](continuations.tokens). Code and counting also kept their IDs
with the option enabled. All six first decode score rows changed, including
those two. The prefill rows were identical.

| Prompt | First change, counting prefill as 1 | Default ID | Fast ID |
|---|---:|---:|---:|
{data}

Each pair uses identical input IDs through the previous decision. Both
winners are strict. For each first mismatch the default row also matched the
independently captured serial row byte for byte. The portable check verifies
all 248,320 scores on both sides of each mismatch. The full serial file
is required to repeat the third comparison.

With Swift W4, W8 PLE and the W8 dense overlay, K8V5 KV, radix QSA,
context 8,192, chunk 512, no MTP and four DFlash 2 proposals from a
98,304-ID shortlist, median throughput changed from **{762e9/old:.2f}
to {762e9/new:.2f} tokens/s** ({old/new:.3f}×). The inputs match but the
generated histories and verification counts differ, so this comparison
is ineligible for an exact speedup claim.

[test_fast_verify](../../qwen4/tests/test_fast_verify.cpp) warmed separate
CUDA graphs and checked the greedy winners of every returned row. Five
alternating pairs timed six prompts each, excluding prefill, graph capture
and full vocabulary readback. Each sample emitted 762 timed tokens and
reproduced that mode's own warm-up IDs. Default used 239 decode steps and
fast used 240. The [log](timings/fast-verify.txt) has SHA-256
`{sha256(log.encode()).hexdigest()}`.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path)
    p.add_argument("--serial", type=Path)
    p.add_argument("--record", type=Path, help="Save results to a fresh directory")
    args = p.parse_args()
    if args.record and not (args.rows and args.serial) or args.serial and not args.rows:
        p.error("--record needs both --rows and --serial, --serial needs --rows")
    log = LOG.read_bytes().decode("ascii")
    records = (HERE / "continuations.tokens").read_bytes().decode("ascii")
    check_record(records, (HERE / "continuations.sha256").read_text())
    cases, times = parse(log, records)
    out = {"FAST-VERIFY.md": report(log, cases, times)}
    if args.rows:
        out.update(artifacts(args.rows, args.serial, cases))
    if args.record:
        args.record.mkdir()
        for name, data in out.items():
            (args.record / name).write_text(data)
    else:
        for name, data in out.items():
            require((HERE / name).read_text() == data, f"Stale {name}")


if __name__ == "__main__":
    main()
