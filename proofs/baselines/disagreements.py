"""Extract the first strict top-1 disagreement per controlled comparison."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from controls import HERE, MODELS, dimensions, verify, verify_inputs
from results import pairs
from revisions import COMMITS, MODES, SNAPSHOTS
import swift_history

INDEX = "disagreements.tsv"
DIGESTS = "disagreements.sha256"
REPORT = "DISAGREEMENTS.md"
SOURCES = {"controls": "winners.tsv", "history": "revisions.tsv", "targets": "panels.tsv",
           "prefill": "swift-history.tsv"}


def comparisons():
    for model in MODELS:
        for a, b in pairs(model):
            yield "controls", f"{model}/{a}", f"{model}/{b}"
    for mode in MODES:
        for a, b in [*zip(COMMITS, COMMITS[1:]), (COMMITS[0], COMMITS[-1])]:
            yield "history", f"{a}/{mode}", f"{b}/{mode}"
    for engine in ("qwen", "inkling"):
        names = SNAPSHOTS[engine]
        for a, b in [*zip(names, names[1:]), (names[0], names[-1])]:
            yield "targets", f"{engine}/{a}", f"{engine}/{b}"
    fixed = [name + "-fixed" for name in SNAPSHOTS["qwen"][:4]]
    for name in SNAPSHOTS["qwen"][:4]:
        yield "targets", f"qwen/{name}", f"qwen/{name}-fixed"
    for a, b in [*zip(fixed, fixed[1:]), (fixed[0], SNAPSHOTS["qwen"][-1])]:
        yield "targets", f"qwen/{a}", f"qwen/{b}"
    for mode in swift_history.MODES:
        for a, b in swift_history.PAIRS:
            yield "prefill", f"{swift_history.BUILDS[a]}/{mode}", f"{swift_history.BUILDS[b]}/{mode}"


def read_index(path):
    rows = {}
    for line in path.read_text().splitlines():
        name, width, *ids = line.split("\t")
        n, vocab = dimensions(Path(name))
        values = list(map(int, ids))
        if (name in rows or int(width) != vocab or len(ids) != n
                or min(values) < 0 or max(values) >= vocab):
            raise ValueError(f"Invalid index for {name}")
        rows[name] = values
    return rows


def top_two(row, proposal):
    if not np.isfinite(row).all() or proposal != row.argmax():
        raise ValueError("Non-finite row or bad nominee")
    other = row.copy()
    other[proposal] = -np.inf
    runner = int(other.argmax())
    if row[proposal] == row[runner]:
        return None
    return proposal, runner


def find(root, index, left, right):
    """Only touch rows where previously proposed winners differ."""
    for suffix in ([".panel"] if left.startswith(("inkling/", "qwen/")) else [".f32", ".panel"]):
        a, b = left + suffix, right + suffix
        n, width = dimensions(Path(a))
        for i, (x, y) in enumerate(zip(index[a], index[b], strict=True)):
            if x == y:
                continue
            values = []
            for name, pick in [(a, x), (b, y)]:
                path = root / name
                if path.stat().st_size != 4 * n * width:
                    raise ValueError(f"Bad size for {name}")
                row = np.fromfile(path, "<f4", count=width, offset=i * width * 4)
                pair = top_two(row, pick)
                if pair is None:
                    break
                values.append((row, *pair))
            if len(values) == 2:
                return suffix, i, width, values
    return None


def summary(data):
    row, best, other = data
    return f"{best} ({float(row[best]):g} vs {float(row[other]):g})"


HEADER = """# Strict changes of winner

The first disagreement with a unique winner on both sides is shown for
each listed pair. Search order is the 127 trace rows then the 128 panel
rows, with zero-based indices. Inkling and the Qwen3.8 historical
builds have only the panel. Each winner
is followed by its score and the highest score of *any other* token.
Displayed scores are rounded for readability. The checker reads all
binary32 values, rejects infinities, NaNs and top ties, and checks the
runner-up as well. The examples disprove universal top-1 parity on the
recorded inputs. For counts including ties and matches, see the
[source controls](COMPARISONS.md), [Qwen4 builds](REVISIONS.md),
[Qwen3.8 and Inkling builds](PANEL-HISTORY.md) and [Swift prefill](SWIFT-HISTORY.md).

| Pair | Reference | Candidate | Row | Reference top two | Candidate top two |
|---|---|---|---|---|---|
"""


def example(name, a, b, suffix, pos, values):
    label = "trace" if suffix == ".f32" else "panel"
    return (f"| {name} | {a} | {b} | {label} {pos} | "
            f"{summary(values[0])} | {summary(values[1])} |\n")


def record(roots, rows):
    indices = {group: read_index(HERE / src) for group, src in SOURCES.items()}
    lines = [HEADER]
    hashes, records = [], []
    for group, a, b in comparisons():
        hit = find(roots[group], indices[group], a, b)
        if hit is None:
            continue
        suffix, pos, width, values = hit
        name = f"{len(hashes)+1:03}.rows"
        data = b"".join(r.tobytes() for r, _, _ in values)
        with (rows / name).open("xb") as output:
            output.write(data)
        hashes.append(f"{sha256(data).hexdigest()}  {name}\n")
        fields = [name, group, a+suffix, b+suffix, pos, width,
                  *(i for _, x, y in values for i in (x, y))]
        records.append("\t".join(map(str, fields)) + "\n")
        lines.append(example(name, a, b, suffix, pos, values))
    if not hashes:
        raise ValueError("No disagreements")
    return {INDEX: "".join(records), DIGESTS: "".join(hashes), REPORT: "".join(lines)}


def check(rows):
    indices = {group: read_index(HERE / src) for group, src in SOURCES.items()}
    allowed = set(comparisons())
    lines = [HEADER]
    names = set()
    for line in (HERE / INDEX).read_text().splitlines():
        name, group, left, right, pos, raw, x, u, y, v = line.split("\t")
        n, width = dimensions(Path(left))
        suffix = Path(left).suffix
        key = group, left.removesuffix(suffix), right.removesuffix(suffix)
        if (name != f"{len(names)+1:03}.rows" or key not in allowed
                or int(raw) != width or not 0 <= int(pos) < n or dimensions(Path(right)) != (n, width)
                or indices[group][left][int(pos)] != int(x)
                or indices[group][right][int(pos)] != int(y)):
            raise ValueError("Invalid witness description")
        allowed.remove(key)
        names.add(name)
        a, b = np.fromfile(rows / name, "<f4").reshape(2, width)
        if (int(x) == int(y) or top_two(a, int(x)) != (int(x), int(u))
                or top_two(b, int(y)) != (int(y), int(v))):
            raise ValueError("Wrong witness")
        lines.append(example(name, *key[1:], suffix, pos, [(a, int(x), int(u)), (b, int(y), int(v))]))
    verify_inputs(rows, names, HERE / DIGESTS)
    verify({REPORT: "".join(lines)}, HERE)
    print(f"Checked {len(names)} pairs of strict winners")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path)
    p.add_argument("--extract", nargs=4, metavar=("CONTROLS", "REVISIONS", "TARGETS", "PREFILL"), type=Path)
    p.add_argument("--record", type=Path, help="Write proposed index, digests and table for review")
    args = p.parse_args()
    if args.extract:
        args.rows.mkdir(exist_ok=False)
        result = record(dict(zip(SOURCES, args.extract, strict=True)), args.rows)
        if args.record:
            args.record.mkdir(exist_ok=False)
            for name, text in result.items():
                (args.record / name).write_text(text)
            raise SystemExit(0)
        verify(result, HERE)
    elif args.record:
        p.error("--record requires --extract")
    check(args.rows)
