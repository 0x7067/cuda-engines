"""Compare 7849555 and bd7e938 in both orders, including the prefill scores."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median

from controls import HERE, verify, verify_inputs
from panels import ENGINES, check_prefixes, difference, metrics, predictions

ORDERS = ("paired", "paired-reverse")
BUILDS = ("before", "after")
MODES = {"qwen": "bf16", "inkling": "wht4-swa-bf16"}


def audit(root):
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    times, hashes, ranges, ids = [], [], [], []
    lines = ["""# Paired reductions in the target model

The baseline is [the scalar fix](../Reduction.lean) at
`7849555`. The candidate at `bd7e938` sums two quantities in the same
warp and block reductions. Each component keeps its original addition
order. Both builds use separate output storage, avoiding an earlier race.

These runs used the same RTX 3090 at 300 W, CUDA 13.2, context 4096,
Terminal AutoRound and Inkling Unbound v3, fixed inputs, fresh state and
no speculative decoding. Each model ran once to warm up and five times
for timing, then once to save scores. See [the panel protocol](PANEL-HISTORY.md).
We ran scalar then paired and repeated with the order reversed. The
indices `before` and `after` always denote scalar and paired respectively.

Each comparison requires all four end-of-prefill and 128 decode rows
to match byte for byte across both builds and both orders. This includes
all 248320 scores per Qwen position and all 200058 per Inkling position.
Hashes, per-row predictions, all times and strict bounds are stored
alongside this table. Ratios use baseline over candidate median times.
Parentheses bound every combination of the five repetitions per side,
allowing half a nanosecond of rounding per prompt.

| Engine | KV | Order | Prefill tok/s | Decode tok/s | Prefill ratio | Decode ratio |
|---|---|---|---:|---:|---:|---:|
"""]
    for engine, mode in MODES.items():
        pp, width = ENGINES[engine]
        reference = {}
        for order in ORDERS:
            samples = []
            records = []
            for side in BUILDS:
                path, data, trial, text = metrics(root / order, side, engine, mode)
                times.append(f"run {engine} {order} {side}\n{text}")
                ids.append("\t".join(map(str, (Path(order) / path, width, *predictions(trial)))) + "\n")
                samples.append((side, data, trial))
                records.append((path.with_suffix(".prefix"), trial.predictions[::33]))
                for p in [path, path.with_suffix(".prefix")]:
                    digest = sha256(data if p == path else (root / order / p).read_bytes()).hexdigest()
                    if reference.setdefault(p.suffix, digest) != digest:
                        raise ValueError(f"Different {engine} scores for {order}/{p}")
                    hashes.append(f"{digest}  {order}/{p}\n")
            for record in check_prefixes(root / order, records, width, "prefill", "bytes").splitlines():
                ids.append(f"{order}/{record}\n")
            intervals = []
            _, ratios = difference(engine, *samples, intervals)
            ranges.extend(f"{order} {line}" for line in intervals)
            pre = " → ".join(f"{pp*1e9/median(t.prefill):.2f}" for _, _, t in samples)
            dec = " → ".join(f"{128e9/median(t.decode):.2f}" for _, _, t in samples)
            label = "scalar first" if order == ORDERS[0] else "paired first"
            lines.append(f"| {engine} | {mode} | {label} | {pre} | {dec} | {ratios} |\n")
    return {"paired-data.sha256": "".join(hashes), "paired.tsv": "".join(ids),
            "paired.txt": "".join(times), "paired.bounds": "".join(ranges),
            "PAIRED.md": "".join(lines)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--record", type=Path)
    options = parser.parse_args()
    result = audit(options.root)
    if options.record:
        options.record.mkdir(exist_ok=False)
        for name, text in result.items():
            (options.record / name).write_text(text)
    else:
        verify(result, HERE)
        print("All paired reduction measurements match")
