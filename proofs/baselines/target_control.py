"""Check fixed Qwen3.8 input, output digests and two independent decode switches."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from controls import HERE
import panels
from record_change import digest
from revisions import bounds
from timing import require

ROOT = HERE / "target"
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
DIRECTIONS = ("forward", "reverse")
PAIRS = [(0, 1), (0, 2), (1, 3), (2, 3), (0, 3)]


def reference():
    ref = HERE / "candidate/terminal/forward"
    info = json.loads((ref / "capture.json").read_text())
    logs = (ref / "qwen/after.txt").read_text().splitlines()
    ids = panels.parse(logs, "qwen", "bf16").predictions
    pins = {ext: info["outputs"]["qwen/after." + ext] for ext in ("prefix", "panel")}
    return ids, pins


def check_log(text, direction, expected):
    require(direction in DIRECTIONS and len(expected) == 132, "Invalid reference")
    order = ORDERS if direction == "forward" else tuple(r[::-1] for r in ORDERS[::-1])
    schedule = ((0, 1, 2, 3) if direction == "forward" else (3, 2, 1, 0), *order)
    rows = text.splitlines()
    require(len(rows) == 20, "Incomplete dispatch sweep")
    times = [[] for _ in range(4)]
    for i, line in enumerate(rows):
        fields = line.split()
        r, col = divmod(i, 4)
        mask = schedule[r][col]
        require(len(fields) == 140 and fields[:6] ==
                ["target", "round", str(r), "mask", str(mask), "decode_ns"]
                and fields[7] == "ids" and list(map(int, fields[8:])) == expected,
                "Wrong run order, ID or workload")
        ns = int(fields[6])
        require(ns > 2 if r else ns == 0, "Invalid warmup or elapsed time")
        if r:
            times[mask].append(ns)
    return times


def raw_checks(raw):
    """Every prefix and panel must reproduce the unmodified observer bytes."""
    _, pins = reference()
    lines = []
    for direction in DIRECTIONS:
        for mask in range(4):
            for ext, sha in pins.items():
                name = f"{direction}/{mask}.{ext}"
                require(sha == digest(raw / name), "Different score bytes at " + name)
                lines.append(f"{sha}  {name}\n")
    return "".join(lines)


def twice_median(times):
    require(len(times) == 8, "Missing observations")
    x = sorted(times)
    return x[3] + x[4]


def fixtures(source=ROOT):
    expected, pins = reference()
    logs = {f"target/{d}.txt": (source / (d + ".txt")).read_text() for d in DIRECTIONS}
    reports = [check_log(logs[f"target/{d}.txt"], d, expected) for d in DIRECTIONS]
    times = [a + b for a, b in zip(*reports, strict=True)]
    rows = []
    for a, b in PAIRS:
        x, y = times[a], times[b]
        ratio = round(1000 * Fraction(twice_median(x), twice_median(y)))
        lo, hi = bounds(x, y, 4)
        wins = sum(i-2 > j+2 for i, j in zip(x, y, strict=True))
        rows.append(f"| {a} → {b} | {ratio/1000:.3f}× | ({lo/1000:.3f}, {hi/1000:.3f}) | {wins}/8 |")
    rates = [round(Fraction(128 * 2 * 100 * 10**9, twice_median(x))) for x in times]
    descriptions = ("Generic RMSNorm and separate projections", "Cached RMSNorm only",
                    "Paired projections only", "Both changes")
    rates_text = "\n".join(f"| {mask} | {label} | {rates[mask]/100:.2f} |"
                           for mask, label in enumerate(descriptions))
    files = {"0.prefix": expected[::33], "0.panel": [x for i, x in enumerate(expected) if i % 33]}
    index = "".join("\t".join([p, "248320", *map(str, v)]) + "\n" for p, v in files.items())
    sample = "".join(f"{h}  0.{ext}\n" for ext, h in pins.items())
    full = "".join(f"{h}  {d}/{i}.{ext}\n" for d in DIRECTIONS for i in range(4)
                   for ext, h in pins.items())
    text = """# Isolating Qwen3.8 target decode at 3f00280

The [whole revision](README.md#checking-a-new-change) changed several
paths together. This experiment switches only two launch decisions at
one token. All four configurations use one [instrumented build](target-control.patch)
per run. The control keeps the same allocator and paired-capable kernel.
Only the generic single-token dispatches are restored in configuration 0.

RTX 3090, 300 W, Terminal W4, BF16 KV, context 4,096. The [driver](target_control.cpp)
loads the target once in each of two windows and uses the same device
addresses in each window. It warms each configuration with a full score
capture. Each timing covers 128 forced decode steps with greedy selection
and return to the host, without drafting, graph replay or prefill.

| Configuration | Enabled optimizations | Median tokens/s |
|---|---|---:|
""" + rates_text + """

| Change | Median ratio | Strict bounds on all 64 ratios | Faster in same round |
|---|---:|---:|---:|
""" + "\n".join(rows) + """

Each configuration occupies every position once per window. Every ordered
pair occurs once consecutively within a round across the four rounds.
The second window reverses the entire order. The last column counts
rounds where the new duration is strictly smaller, allowing for timer
rounding. The ratio divides median durations. Its bounds compare every
old duration with every new one. These ratios reuse measurements.

All 40 sets of 132 IDs match the unmodified target. The eight warm-ups
also reproduce its four prefix and 128 decode score rows byte for byte.
The [Lean model](../Target5120.lean) proves preservation of the arithmetic
order under its assumptions and counts source reads and launches. A
source-level saving cannot guarantee a timing improvement. See the
[recordings](target/) and [reproduction guide](README.md#isolating-target-decode).
"""
    return {**logs, "TARGET.md": text, "target/sample.sha256": sample, "target/sample.tsv": index,
            "target/scores.sha256": full}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    files = fixtures(args.raw or ROOT)
    if args.raw:
        require(raw_checks(args.raw) == files["target/scores.sha256"], "Incorrect checksums")
    if args.record:
        require(args.raw, "Recording needs all raw captures")
        (args.record / "target").mkdir(parents=True, exist_ok=False)
        for path, text in files.items():
            (args.record / path).write_text(text)
    else:
        for path, text in files.items():
            require((HERE / path).read_text() == text, f"Stale {path}")
        print("Checked four dispatch choices and 32 timed panels")


if __name__ == "__main__":
    main()
