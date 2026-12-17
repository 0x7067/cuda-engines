"""Check balanced measurements of the Swift GDN and MoE dispatches."""

import argparse
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import median

import numpy as np

from controls import HERE, verify, verify_inputs
from revisions import WIDTH, bounds

TAGS = ("both", "recurrent", "routes", "latest")
LENGTHS = (31, 32, 44, 64, 128)
MODES = ("bf16", "k8v5")
NAMES = {"recurrent": "MMA experts", "routes": "chunkwise GDN", "latest": "both"}
HEADER = """# Swift prefill in a single executable

The control runs recurrent GDN and scalar expert routes. The candidate
column names which of the two optimizations are enabled. The model
is the Swift W4 and PLE W8 pack without the additional dense overlay.
One RTX 3090 at 300 W, CUDA 13.2, radix QSA, context 512, chunk 128.
Each length uses the first N tokens of the [fixed trace](trace.i32.txt).
A length of 31 is below both dispatch thresholds.

Times in milliseconds include the final head and greedy pick. Reset,
weight load, logit capture and file writes are outside the timer. All
four cases share one model and the same state allocations. After a
warm-up with full score capture, eight rounds rotate the order, reversing
it halfway through. Each policy runs twice in each slot. All eight
choices must match the saved row. The ratios compare median times. The
open bounds cover all 64 pairings, including a half nanosecond of rounding
per reading. Below one is slower. An interval spanning one does not
establish a direction. No statistical confidence level is implied.

The byte column compares all 248,320 scores for the **last** token.
See [historical comparisons](SWIFT-HISTORY.md) for subsequent forced
decode. The full check requires identical hashes to the corresponding
four historical builds on all 16 trace and panel files. The portable
check verifies the 40 prefix rows and [all 320 times](prefill.txt).

| Cache | N | Candidate | Control ID | Test ID | Same bytes | Control ms | Test ms | Ratio and bounds |
|---|---:|---|---:|---:|---|---:|---:|---:|
"""


def parse(mode, lines, winners):
    """Require every measured choice to match the corresponding saved row."""
    if len(lines) != 32 * len(LENGTHS):
        raise ValueError("Expected 8 balanced rounds per length")
    result = {(n, tag): [] for n in LENGTHS for tag in TAGS}
    for i, line in enumerate(lines):
        n = LENGTHS[i // 32]
        run, slot = divmod(i % 32, 4)
        tag = TAGS[(run + (slot if run < 4 else 3 - slot)) % 4]
        head = [mode, str(n), str(run), str(slot), tag, str(winners[n, tag])]
        fields = line.split()
        if (len(fields) != 8 or fields[:6] != head or fields[7] != "EXACT"
                or not fields[6].isdecimal() or int(fields[6]) < 2):
            raise ValueError(f"Invalid workload, time or parity at {mode}/{i}")
        result[n, tag].append(int(fields[6]))
    return result


def audit(root, *, small=False):
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    verify_inputs(root, {"tokens.i32"})
    pins = {name: h for h, name in
            (line.split() for line in (HERE / "swift-history.sha256").read_text().splitlines())}
    table = [HEADER]
    indices, times, limits, rows = [], [], [], []
    for mode in MODES:
        directory = root / mode
        if not small:
            for tag in TAGS:
                for ext in (".f32", ".panel"):
                    name = f"{tag}/kv-{mode}{ext}"
                    with (directory / name).open("rb") as f:
                        if file_digest(f, "sha256").hexdigest() != pins[name]:
                            raise ValueError(f"Does not reproduce the archived build for {name}")
        winners = {}
        data = {}
        for n in LENGTHS:
            for tag in TAGS:
                path = Path(mode) / tag / f"{n}.prefix"
                raw = (root / path).read_bytes()
                row = np.frombuffer(raw, dtype="<f4")
                if len(row) != WIDTH or not np.isfinite(row).all():
                    raise ValueError(f"Invalid prefill scores at {path}")
                data[n, tag] = raw
                id_ = winners[n, tag] = int(row.argmax())
                rows.append(f"{sha256(raw).hexdigest()}  {path}\n")
                indices.append(f"{path}\t{WIDTH}\t{id_}\n")
                if n == 31 and raw != data[n, "both"]:
                    raise ValueError("Unexpected dispatch below threshold")
        text = (directory / "times.txt").read_text()
        if not text.endswith("\n"):
            raise ValueError("Truncated timing record")
        durations = parse(mode, text.splitlines(), winners)
        times.append(text)
        for n in LENGTHS:
            old = durations[n, "both"]
            for tag in TAGS[1:]:
                new = durations[n, tag]
                lo, hi = bounds(old, new)
                limits.append(f"{mode} {n} {tag} {lo} {hi}\n")
                same = "yes" if data[n, tag] == data[n, "both"] else "no"
                a, b = median(old), median(new)
                table.append(f"| {mode} | {n} | {NAMES[tag]} | {winners[n, 'both']} | "
                             f"{winners[n, tag]} | {same} | {a/1e6:.3f} | {b/1e6:.3f} | "
                             f"{a/b:.3f} ({lo/1000:.3f}, {hi/1000:.3f}) |\n")
    return {"PREFILL.md": "".join(table), "prefill-prefix.sha256": "".join(rows),
            "prefill.tsv": "".join(indices), "prefill.txt": "".join(times),
            "prefill.bounds": "".join(limits)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--small", action="store_true",
                      help="Verify the portable prefix rows and timings only")
    mode.add_argument("--record", type=Path)
    args = p.parse_args()
    result = audit(args.root, small=args.small)
    if args.record:
        args.record.mkdir(exist_ok=False)
        for name, content in result.items():
            (args.record / name).write_text(content)
    else:
        verify(result, HERE)
        print("Verified all Swift prefill times and rows" +
              ("" if args.small else " and matched 16 archived trace and panel hashes"))
