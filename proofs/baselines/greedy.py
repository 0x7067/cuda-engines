"""Audit serial logits, IDs from benchmark trials and matched-prefix CPU replays."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from controls import HERE, proposals, verify, verify_inputs
from revisions import WIDTH

PACKS = ("pi", "terminal", "cyber")
PROMPTS = ("Python", "JSON", "Portuguese", "arithmetic")
TOKENS = 64
COUNT = len(PROMPTS) * TOKENS


def scores(root, name):
    path = root / (name + ".greedy")
    if path.stat().st_size != COUNT * WIDTH * 4:
        raise ValueError(f"Wrong greedy capture length for {path}")
    return np.memmap(path, "<f4", "r", shape=(COUNT, WIDTH))


def serial_ids(root):
    return proposals(scores(root, "serial"), COUNT, WIDTH)


def timed(lines, expected):
    if len(lines) != 40 or len(expected) != COUNT:
        raise ValueError("Incomplete greedy capture")
    for index, line in enumerate(lines):
        group, prompt = divmod(index, 4)
        pair, order = divmod(group, 2)
        depth = (pair + 1 + order) % 2 * 4
        header = ["generated", str(pair+1), str(order), str(depth), str(prompt)]
        row = line.split()
        if (row[:5] != header or list(map(int, row[5:])) !=
                expected[prompt*TOKENS:(prompt+1)*TOKENS]):
            raise ValueError(f"Wrong order or output for pair {pair+1}, order {order}, prompt {prompt}")


def shared(reference, candidate):
    return next((i for i, (a, b) in enumerate(zip(reference, candidate, strict=True))
                 if a != b), len(reference))


HEADER = """# Greedy generation against the checkpoint

The serial CUDA run feeds each selected ID back into the one-token graph.
It exports all 248,320 scores at each step. Across the five alternating
pairs on the same pack, every timed serial and MTP-4 sequence must equal
the independent serial run, one token at a time. See [timings](PERFORMANCE.md).

For each prompt, the CPU control sees that same prompt and the CUDA
continuation. It runs a full causal forward pass. The common prefix is
the number of consecutive matching choices from the start. On the first
difference the two implementations have still seen identical inputs.
After that, the scores compare forced histories. They do not predict
how the CPU sequence would continue on its own. This interpretation
assumes causal execution and consistent arithmetic between evaluations
of a prefix. Ties go to the lowest index. Positions start at zero.

Pi's BF16 control uses a reconstructed adapter merge. The additional
CPU paths use the AutoRound tensors for Pi and Terminal and decoded
Marlin tensors for Cyber v3. These comparisons measure agreement.
Task quality needs a separate evaluation. None of the CPU controls uses a draft or a KV codec.

The portable kit contains the CPU and serial CUDA scores for every first
disagreement. Each [entry](first.tsv) names the pack, control, zero-based
prompt number and position. The Lean checker compares the nominated IDs
with all 248,320 scores in each row using the lowest-ID tie rule. Some
differences may involve tied scores. See also the independently checked
[strict disagreements](DISAGREEMENTS.md).

| Pack | CPU control | Prompt | Common prefix | CPU / CUDA at first difference | Top-1 on CUDA history | Identical score rows |
|---|---|---|---:|---|---:|---:|
"""


def first_pair(name, control, i, prefix, cpu, serial, output=None):
    """Both rows saw the same history. Keep ties, in contrast to the strict suite."""
    file = f"{name}-{control}-{i}-{prefix}.first"
    if not 0 <= prefix < TOKENS or not 0 <= i < len(PROMPTS):
        raise ValueError("Invalid first disagreement")
    return save_pair(file, WIDTH, cpu, serial, output)


def save_pair(file, width, cpu, serial, output):
    a, b = (proposals(row.reshape(1, -1), 1, width)[0] for row in (cpu, serial))
    if a == b:
        raise ValueError("Expected distinct decisions on this history")
    data = cpu.astype("<f4", copy=False).tobytes() + serial.astype("<f4", copy=False).tobytes()
    if output is not None:
        with (output / file).open("xb") as stream:
            stream.write(data)
    return f"{file}\t{width}\t{a}\t{b}\n", f"{sha256(data).hexdigest()}  {file}\n"


def audit(root, timings, output=None):
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    ids, digests, table = [], [], [HEADER]
    decisions, pins, boundaries = [], [], []
    for name in PACKS:
        path = root / name
        verify_inputs(path, {"tokens.i32"})
        serial = scores(path, "serial")
        picks = proposals(serial, COUNT, WIDTH)
        timed((timings / (name + ".tokens")).read_text().splitlines(), picks)
        # In the panel, prefill stops one token early and a decode call
        # processes that last prompt token. Both paths see identical IDs.
        panel = np.memmap(path / "native.panel", "<f4", "r").reshape(-1, WIDTH)
        split = proposals(panel, 128, WIDTH)
        digests.append(f"{sha256(panel).hexdigest()}  {name}/native.panel\n")
        for i, prompt in enumerate(PROMPTS):
            x, y = split[32*i], picks[TOKENS*i]
            if x == y:
                continue
            a, b = panel[32*i], serial[TOKENS*i]
            entry, pin = first_pair(name, "prefill", i, 0, a, b, output)
            decisions.append(entry)
            pins.append(pin)
            boundaries.append(f"- {name} {prompt} split chose {x} ({a[x]:g} vs {a[y]:g} for {y}). "
                              f"Full prefill chose {y} ({b[y]:g} vs {b[x]:g} for {x}).\n")
        for control in ("serial", "bf16", "reconstructed" if name == "cyber" else "autoround"):
            data = scores(path, control)
            observed = proposals(data, COUNT, WIDTH)
            key = f"{name}/{control}.greedy"
            ids.append("\t".join(map(str, (key, WIDTH, *observed))) + "\n")
            digests.append(f"{sha256(data).hexdigest()}  {key}\n")
            if control == "serial":
                continue
            for i, prompt in enumerate(PROMPTS):
                ix = slice(i*TOKENS, (i+1)*TOKENS)
                a, b = observed[ix], picks[ix]
                prefix = shared(a, b)
                match = sum(x == y for x, y in zip(a, b, strict=True))
                identical = int((serial[ix].view("<u4") == data[ix].view("<u4")).all(axis=1).sum())
                first = "—" if prefix == TOKENS else f"{a[prefix]} / {b[prefix]}"
                if prefix < TOKENS:
                    pos = i * TOKENS + prefix
                    entry, pin = first_pair(name, control, i, prefix, data[pos], serial[pos], output)
                    decisions.append(entry)
                    pins.append(pin)
                table.append(f"| {name} | {control} | {prompt} | {prefix}/64 | {first} | "
                             f"{match}/64 | {identical}/64 |\n")
    n = len(PROMPTS) * len(PACKS)
    table.append(f"""
## Same pack, different prefill boundary

The [panel](COMPARISONS.md) processes the last prompt token with a
separate decode call. Generation includes that token in the prompt pass.
The first predictions matched on {n-len(boundaries)}/{n} prompts with the same BF16 KV
format and identical prompt IDs. This isolates the choice of execution
path before any draft or generated token. Files with `prefill` in the
first-difference index compare split with full prefill.

""")
    table.extend(boundaries)
    return {"greedy.tsv": "".join(ids), "greedy.sha256": "".join(digests), "GREEDY.md": "".join(table),
            "first.tsv": "".join(decisions), "first.sha256": "".join(pins)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--record", type=Path)
    p.add_argument("--timings", type=Path, help="directory containing the three --audit .tokens files")
    args = p.parse_args()
    if args.record and not args.timings:
        p.error("recording a new run requires --timings with that run's token captures")
    if args.record:
        args.record.mkdir(exist_ok=False)
        (args.record / "first").mkdir()
    result = audit(args.root, args.timings or HERE / "timings/recheck",
                   args.record / "first" if args.record else None)
    if args.record:
        for name, content in result.items():
            with (args.record / name).open("x") as stream:
                stream.write(content)
    else:
        verify(result, HERE)
        print("Checked 2304 full-vocabulary rows and 7680 token choices from measured trials")
