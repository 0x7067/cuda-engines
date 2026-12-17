"""Greedy Qwen3.8 suffix/DFlash timings and top-k=1 sampling controls."""

import argparse
from fractions import Fraction
from pathlib import Path

from controls import HERE
from revisions import bounds
from timing import require

PACKS = ("pi", "terminal", "cyber")
MODES = ("Serial", "Suffix", "DFlash", "DFlash + suffix")


def run(lines, direction, ids):
    """Check a pair of fresh engines loaded in the specified order."""
    require(len(ids) == 256 and len(lines) == 70 and direction in ("forward", "reverse"),
            "Missing prompts or draft trials")
    times = [[] for _ in MODES]
    counts = [[0, 0, 0, 0] for _ in MODES]
    reverse = int(direction == "reverse")
    for index in range(14):
        draft = index // 7 ^ reverse
        r = (index % 7) // 2
        suffix = 0 if r == 3 else index % 7 % 2 ^ reverse ^ (r % 2)
        for i in range(4):
            tag, row, *observed = lines[5*index+i].split()
            require(tag == "choices" and row == str(i) and list(map(int, observed)) == ids[64*i:64*i+64],
                    "Different IDs than the saved serial target")
        fields = lines[5*index+4].split()
        require(fields[:6] == ["draft", direction, str(r), str(draft), str(suffix), str(int(r == 3))],
                "Unexpected mode or order")
        ns, proposed, accepted, copied, kept = map(int, fields[6:])
        # This pack always proposes seven tokens. Long enough suffix
        # matches replace a whole draft with four to seven copied tokens.
        # Each block emits its accepted prefix and a target token, except
        # for at most one length-truncated final block per prompt.
        blocks = proposed // 7
        minimum = blocks + (copied + 6) // 7
        maximum = blocks + copied // 4
        require(ns > 2 and 0 <= accepted <= proposed and 0 <= kept <= copied and
                (proposed > 0) == bool(draft) and (suffix or not copied) and
                proposed % 7 == 0 and proposed + copied <= 7 * 252 and minimum <= maximum and
                accepted + kept <= 252 and minimum + accepted + kept <= 256 and
                (not draft or maximum + accepted + kept >= 252), "Invalid draft statistics")
        if r in (1, 2):
            mode = 2*draft + suffix
            times[mode].append(ns)
            counts[mode] = [x + y for x, y in zip(counts[mode], (proposed, accepted, copied, kept))]
    return times, counts


def median2(x):
    require(len(x) == 4, "Missing repeat")
    return sum(sorted(x)[1:3])


def report(folder=HERE / "draft"):
    ids = {a: list(map(int, choices)) for a, _, *choices in
           (s.split() for s in (HERE / "greedy.tsv").read_text().splitlines())}
    table = []
    for pack in PACKS:
        observations = []
        for direction in ("forward", "reverse"):
            lines = (folder / f"{pack}-{direction}.txt").read_text().splitlines()
            observations.append(run(lines, direction, ids[pack + "/serial.greedy"]))
        (a, ca), (b, cb) = observations
        for i, label in enumerate(MODES):
            times = a[i] + b[i]
            rate = round(Fraction(252 * 2 * 100 * 10**9, median2(times)))
            p, n, q, m = (x+y for x, y in zip(ca[i], cb[i]))
            if i:
                serial = a[0] + b[0]
                ratio = round(Fraction(1000*median2(serial), median2(times)))
                lo, hi = bounds(serial, times, 4)
                speed = f"{ratio/1000:.3f}× | ({lo/1000:.3f}, {hi/1000:.3f})"
            else:
                speed = "— | —"
            draft = f"{n}/{p}" if p else "—"
            suffix = f"{m}/{q}" if q else "—"
            table.append(f"| {pack} | {label} | {rate/100:.2f} | {speed} | {draft} | {suffix} |")
    return """# Qwen3.8 DFlash and suffix generation

One 300 W RTX 3090, context 4,096, BF16 KV, host-mapped embeddings,
no MTP weights, prefix reuse off. The [driver](../../qwen/tests/bench_draft.cpp)
uses the four prompts in the [checkpoint replay](GREEDY.md) for each pack.
Both the target and the optional W4 DFlash weights are [pinned](packs.sha256).
All choices are compared with the saved serial CUDA histories.

In each [recording](draft/) the serial and DFlash engines run in separate
processes. This prevents CUDA graphs captured with one configuration
from entering the other. Both process orders are tested. Suffix lookup
alternates on and off inside each process. After one warm-up per
configuration, each trial generates 64 greedy IDs per prompt. It times
the last 63, for 252 tokens per trial. Rates use the median duration
of four trials per configuration. Bounds cover all 16 ratios per
comparison and include half a nanosecond of rounding per prompt.
The last two columns show accepted/proposed counts in timed trials.
A dash means no such proposals occurred.

| Pack | Path | Tokens/s | Median speedup | Strict bounds | DFlash | Suffix |
|---|---|---:|---:|---|---:|---:|
""" + "\n".join(table) + """

Each process also generates four untimed continuations with temperature
0.6 and top-k 1. This exercises sampling while forcing the target to
assign all probability to its first choice. No stochastic parity or
throughput guarantee for larger top-k follows. Across the three packs,
all 12,288 greedy IDs from the measured trials, 6,144 warm-up IDs and
3,072 sampled IDs match the serial target. Of the 12,288 greedy IDs,
192 came from prefill and 12,096 entered the decode timers.
See the [sampling contracts](../COVERAGE.md#sampling)
for the strict rejection comparison and the role of rounding.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--data", type=Path, help="Report on a fresh directory of six logs")
    args = parser.parse_args()
    if args.report or args.data:
        print(report(args.data or HERE / "draft"), end="")
    else:
        require((HERE / "DRAFT.md").read_text() == report(), "Stale DFlash generation report")
        print("Checked 21,504 Qwen3.8 DFlash and suffix control IDs")
