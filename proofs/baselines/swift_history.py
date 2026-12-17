"""Recheck Swift prefill across a pinned parent, change and isolated controls."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from controls import HERE, proposals, verify, verify_inputs
from results import format_row
from revisions import capture

BUILDS = ("ad3ce4f", "ce87479", "recurrent", "routes", "both", "latest")
MODES = ("kv-k8v5", "kv-bf16")
PAIRS = ((0, 1), (0, 2), (0, 3), (0, 4), (2, 1), (3, 1), (1, 5))


def compare(root):
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    for name in BUILDS:
        verify_inputs(root / name, {"tokens.i32"})
    verify_inputs(root / BUILDS[0], {mode + ext for mode in MODES for ext in (".f32", ".panel")},
                  HERE / "swift-archive.sha256")
    pins = {name.split("/", 1)[1]: h for h, name in
            (line.split() for line in (HERE / "controls.sha256").read_text().splitlines())
            if name.startswith("swift/")}
    panel = [row.split()[-32:] for row in (HERE / "panel.i32.txt").read_text().splitlines()]
    targets = {".panel": np.array(panel, dtype="<i4").reshape(-1),
               ".f32": np.fromfile(root / "latest/tokens.i32", dtype="<i4")[1:]}
    hashes, ids = [], []
    table = ["""# Swift prefill isolation

All runs use the same Swift W4 and PLE W8 pack, without the extra W8
dense weights or speculation. The same driver runs with radix QSA, a
512-token context and a chunk limit of 128 on one RTX 3090, CUDA 13.2.

- `ad3ce4f` is the parent. Its files reproduce the [December 12 scores](swift-archive.sha256).
- `ce87479` changed both GDN and expert computation at 32 or more tokens.
- `recurrent` is the same build with just the [GDN dispatch changed](recurrent.patch).
- `routes` changes just the [expert dispatch](routes.patch) to use the previous kernels.
- `both` applies the two changes together. All other kernels stay at `ce87479`.
- `latest` uses the target at `92f52f2`. Its bytes reproduce the [current Swift controls](controls.sha256).

The trace runs one input at a time. The panel uses prefixes of 32, 44,
32 and 36 tokens then measures 32 forced steps per prompt. All builds
generated the same input IDs. KL is mean KL(reference ‖ candidate) in nats.
The perplexity ratio uses the same forced targets. These are measurements
on one small test set.

| Cache | Reference | Candidate | Input | Top-1 | Identical rows | KL | PPL ratio |
|---|---|---|---|---:|---:|---:|---:|
"""]
    for mode in MODES:
        for ext in (".f32", ".panel"):
            arrays = []
            for build in BUILDS:
                path = Path(build) / (mode + ext)
                scores = capture(root / path)
                digest = sha256(scores).hexdigest()
                if build == "latest" and pins[path.name] != digest:
                    raise ValueError(f"Swift control changed for {path}")
                hashes.append(f"{digest}  {path}\n")
                ids.append("\t".join(map(str, (path, scores.shape[1], *proposals(scores, *scores.shape)))) + "\n")
                arrays.append(scores)
            for a, b in PAIRS:
                group = "trace" if ext == ".f32" else "panel"
                table.append(format_row(mode, BUILDS[a], BUILDS[b], group,
                                        arrays[a], arrays[b], targets[ext]))
    return {"swift-history.sha256": "".join(hashes), "swift-history.tsv": "".join(ids),
            "SWIFT-HISTORY.md": "".join(table)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    result = compare(args.root)
    if args.record:
        args.record.mkdir(exist_ok=False)
        for name, contents in result.items():
            (args.record / name).write_text(contents)
    else:
        verify(result, HERE)
        print("All Swift prefill controls match")
