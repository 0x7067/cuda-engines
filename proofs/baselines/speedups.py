"""Recompute the matched-build table from the original driver observations."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import check_pins
import panels
import record_change
import revisions
from revisions import bounds
from timing import inkling, qsa_trials, qwen, require
import unbound_suffix as suffix

HERE = Path(__file__).resolve().parent
ROOT = HERE / "speedups"
# report label, two policies, decode transitions, half-ns uncertainty
CASES = {
    "inkling": ("Inkling", ("Serial", "DSpark"), 164, 3),
    "unbound": ("Unbound v1.4", ("Serial", "Suffix"), 381, 6),
    "pi-gdn": ("Pi GDN only", ("Serial", "MTP4"), 252, 1),
    "pi": ("Pi", ("Serial", "MTP4"), 252, 1),
    "terminal": ("Terminal", ("Serial", "MTP4"), 252, 1),
    "pi-draft": ("Pi", ("DFlash", "DFlash + suffix"), 252, 4),
    "terminal-draft": ("Terminal", ("DFlash", "DFlash + suffix"), 252, 4),
}
FORCED = {
    "inkling": ("inkling", "7674193", ("wht4-swa-bf16",)),
    "unbound": ("qwen4", "c8c3f80", ("bf16", "wht4")),
    "pi": ("qwen", "0e42715", ("bf16",)),
    "terminal": ("qwen", "0e42715", ("bf16",)),
}


def ns(field):
    match = re.fullmatch(r"(?:plain_ms|spec_ms|ms)=([0-9]+)\.([0-9]{6})", field)
    require(match is not None, "Wrong millisecond precision")
    duration = int(match[1]) * 10**6 + int(match[2])
    require(duration > 1, "Invalid millisecond reading")
    return duration


def read(pack, lines, order="forward"):
    if pack == "inkling":
        require(len(lines) == 53, "Incomplete Inkling capture")
        controls = (("python", 64, "41/154", "length"), ("portuguese", 49, "31/119", "length"),
                    ("arithmetic", 24, "17/42", "length"), ("short budget", 6, "3/14", "length"),
                    ("stop in block", 5, "3/7", "stop"))
        for row, (name, n, accepted, reason) in zip(lines[:5], controls, strict=True):
            header, plain, spec = row.rsplit(" ", 2)
            require(header == (f"{name} EXACT greedy={n} DSpark={n} accepted={accepted} "
                               f"finish={reason}/{reason} pair=0") and plain.startswith("plain_ms=")
                    and spec.startswith("spec_ms="), f"Changed Inkling {name} control")
            ns(plain)
            ns(spec)
        # The first 20 lines are stdout. runs.txt follows them verbatim.
        raw = "".join(line + "\n" for line in lines[20:]).encode("ascii")
        pin = sha256(raw).hexdigest() + "  inkling/runs.txt"
        require(pin in (HERE / "continuations.sha256").read_text().splitlines(), "Inkling drift")
        list(inkling(lines[5:20]))
        for j, row in enumerate(lines[5:20]):
            prompt, accepted = (("python", "41/154"), ("portuguese", "37/182"),
                                ("arithmetic", "29/70"))[j % 3]
            fields = row.split()
            require(fields[0] == prompt and fields[4] == f"accepted={accepted}" and
                    fields[6] == f"pair={1+j//3}", "Inkling order or acceptance changed")
        return [[sum(ns(row.split()[i]) for row in lines[j:j+3]) for j in range(5, 20, 3)]
                for i in (-2, -1)]
    if pack == "unbound":
        times, _ = suffix.replay(lines, suffix.controls())
        for a, b in zip(lines[:-1], suffix.LOG.read_text().splitlines()[:-1], strict=True):
            require(a.split()[6:] == b.split()[6:], "Seeded suffix control changed")
        return times
    if pack.endswith("-draft"):
        ref = (HERE / "draft" / f"{pack[:-6]}-{order}.txt").read_text().splitlines()
        # bench_draft puts the DFlash process second in the forward control.
        start = 35 if order == "forward" else 0
        require(len(lines) == 35 and len(ref) == 70, "Incomplete DFlash capture")
        times = [[], []]
        for i, line in enumerate(lines):
            original = ref[start+i]
            if i % 5 != 4:
                require(line == original, "DFlash generation changed")
                continue
            fields, expected = line.split(), original.split()
            require(len(fields) == 11 and fields[:6] == expected[:6] and fields[3] == "1"
                    and fields[7:] == expected[7:], "DFlash order or acceptance changed")
            duration = int(fields[6])
            require(duration > 2, "Invalid DFlash duration")
            if fields[2] in ("1", "2"):
                times[int(fields[4])].append(duration)
        require(len(times[0]) == len(times[1]) == 2, "Missing DFlash trial")
        return times
    pack = pack.split("-")[0]
    ref = (HERE / "timings/recheck" / (pack + ".tokens")).read_text().splitlines()
    accepted = {"pi": "795/1920", "terminal": "875/1620"}[pack]
    audit = "Verifier widths 2..8, keep 1..8, two continuation rows EXACT cases=56 rows=364 vocab=248320"
    require(len(lines) == 53 and lines[0] == audit
            and lines[51].endswith(f"MTP accepted {accepted}"), "Qwen verifier or acceptance changed")
    require([s for s in lines if s.startswith("generated ")] == ref,
            "Qwen token mismatch")
    trials = lines[5:51:5]
    list(qwen(trials + lines[-2:], pack))
    for i, line in enumerate(trials):
        require(line.startswith(f"Qwen pair={i//2+1} order={i%2} "), "Qwen trial reordered")
    return [[ns(s.split()[5]) for s in trials if f"mtp={depth} " in s] for depth in (0, 4)]


def middle(times):
    xs = sorted(times)
    return Fraction(xs[(len(xs)-1)//2] + xs[len(xs)//2], 2)


def fixed(value, digits):
    """Same nearest, ties up rule as Timing.rounded. Avoid a float round trip."""
    unit = 10**digits
    whole, part = divmod(int(value * unit + Fraction(1, 2)), unit)
    return f"{whole}.{part:0{digits}}"


def interval(low, high):
    return f"({fixed(Fraction(low, 1000), 3)}, {fixed(Fraction(high, 1000), 3)})"


def rate_row(title, policy, times, tokens, rounding):
    a, b, c, d = times
    require(a != c and b != d, "Duplicated timing vector across orders")
    old, new = a+c, b+d
    low, high = bounds(old, new, rounding)
    rates = [fixed(tokens * 10**9 / middle(t), 2) for t in (a, b, c, d, old, new)]
    change = fixed(middle(old) / middle(new), 3)
    return (f"| {title} | {policy} | {rates[0]} → {rates[1]} | "
            f"{rates[2]} → {rates[3]} | {rates[4]} → {rates[5]} | {change}× | "
            f"{interval(low, high)} |")


def table():
    for pack, (title, policies, tokens, rounding) in CASES.items():
        def window(order, side):
            path = ROOT / pack / f"{order}-{side}.txt"
            return read(pack, path.read_text().splitlines(), order)
        runs = {(order, side): window(order, side)
                for order in ("forward", "reverse") for side in ("before", "after")}
        for i, policy in enumerate(policies):
            yield rate_row(title, policy, (trials[i] for trials in runs.values()), tokens, rounding)


def long_table():
    def load(path):
        return list(qsa_trials(path.read_text().splitlines()))
    original = load(HERE / "timings/qsa-decode.txt")
    runs = [load(ROOT / "long" / f"{order}-{side}.txt")
            for order in check_pins.ORDERS for side in ("before", "after")]
    for i, (length, ids, _) in enumerate(original):
        require(all(rows[i][:2] == (length, ids) for rows in runs), "Long-context ID drift")
        for mode, selector in enumerate(("Binary", "Radix")):
            yield rate_row(f"{length:,}", selector, (rows[i][2][mode] for rows in runs), 64, 2)


def panel_trials(pack, engine, commit, modes):
    """Check the archived metadata. Separate raw replay checks use the score files."""
    attempts = {mode: ([], []) for mode in modes}
    first = None
    for order in check_pins.ORDERS:
        folder = ROOT / "panels" / pack / order
        info = json.loads((folder / "capture.json").read_text())
        sides = ("before", "after")
        require(info["order"] == list(sides if order == "forward" else reversed(sides))
                and info["engine"] == engine and info["commits"]["before"].startswith("e6c575f")
                and info["commits"]["after"].startswith(commit), "Wrong revision or order")
        require(info["inputs"]["before"] != info["inputs"]["after"], "Same binary")
        if first is None:
            first = info
        for key in ("gpu", "inputs", "commits"):
            require(info[key] == first[key], f"Different {key} between orders")
        digests = info["outputs"]
        require(set(digests) == {str(p) for p in record_change.outputs(engine)}, "Incomplete panel")
        for path, digest in digests.items():
            if path.endswith(".txt"):
                require(digest == sha256((folder / path).read_bytes()).hexdigest(), "Timing log drift")
            else:
                require(digest == digests[path.replace("before", "after")]
                        == first["outputs"][path], f"Changed score or history digest {path}")
        for side, log in enumerate(check_pins.PANEL_LOGS[pack]):
            text = (folder / log).read_text()
            if engine == "qwen4":
                trials = revisions.parse(text)
                for mode in modes:
                    attempts[mode][side].append(trials[mode])
            else:
                mode, = modes
                attempts[mode][side].append(panels.parse(text.splitlines(), engine, mode))
    return attempts


def panel_table():
    for pack, (engine, commit, modes) in FORCED.items():
        pp, td, rounding = (128, 127, 1) if engine == "qwen4" else (panels.ENGINES[engine][0], 128, 4)
        for mode, (before, after) in panel_trials(pack, engine, commit, modes).items():
            require(all(t.predictions == before[0].predictions for t in before + after),
                    "Different forced predictions")
            for stage, tokens in (("prefill", pp), ("decode", td)):
                a, b = ([x for t in runs for x in getattr(t, stage)] for runs in (before, after))
                rates = [fixed(tokens * 10**9 / middle(t), 2) for t in (a, b)]
                change = fixed(middle(a) / middle(b), 3)
                yield (f"| {CASES[pack][0]} | {mode} | {stage} | {rates[0]} → {rates[1]} | "
                       f"{change}× | {interval(*bounds(a, b, rounding))} |")


def verify_rows(root, checker):
    """Replay full-vocabulary files against both archived capture manifests."""
    for pack, (engine, commit, modes) in FORCED.items():
        panel_trials(pack, engine, commit, modes)
        source = ROOT / "panels" / pack
        for order in check_pins.ORDERS:
            folder = root / pack / order
            saved = json.loads((source / order / "capture.json").read_text())
            actual = record_change.verify_capture(folder, engine, saved["commits"], saved["inputs"],
                                                  order == "reverse")
            require(actual == saved, "Mismatched capture manifest")
            mode = "both" if engine == "qwen4" else modes[0]
            subprocess.run([checker, folder, source / f"{order}.tsv", "--candidate",
                            engine, mode, "prefill", "bytes"], check=True)
    serial = root / "generated"
    with TemporaryDirectory() as tmp:
        index = Path(tmp) / "serial.tsv"
        with index.open("w") as out:
            for group, names in (("continuations", ("inkling/serial.decode", "unbound/serial.decode")),
                                 ("greedy", ("pi/serial.greedy", "terminal/serial.greedy"))):
                records = (HERE / f"{group}.sha256").read_text().splitlines()
                pins = {path: digest for digest, path in map(str.split, records)}
                for path in names:
                    for side in record_change.SIDES:
                        require(record_change.digest(serial / side / path) == pins[path],
                                f"Different {side} serial scores for {path}")
                out.write((HERE / f"{group}.tsv").read_text())
        subprocess.run([checker, serial, index, "--serial-pair"], check=True)
    for order in check_pins.ORDERS:
        for side in record_change.SIDES:
            name = f"{order}-{side}"
            folder = root / "long" / name
            check_pins.verify("qsa-decode", folder)
            subprocess.run([checker, folder, ROOT / "long" / f"{name}.txt", "--long"], check=True)
    boundary = root / "boundary"
    check_pins.verify("speedups/boundary", boundary)
    prompt = record_change.digest(boundary / "prompt.i32")
    require(f"{prompt}  code/after/prompt.i32" in (HERE / "sparse.sha256").read_text().splitlines(),
            "Sparse verifier prompt drift")
    subprocess.run([checker, boundary, HERE, "--boundary"], check=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--scores":
        check_pins.verify("speedups", ROOT)
        verify_rows(Path(sys.argv[2]), Path(sys.argv[3]))
        sys.exit(0)
    if sys.argv[1:] == ["--check"]:
        check_pins.verify("speedups", ROOT)
    rows = [*table(), *long_table(), *panel_table()]
    if sys.argv[1:] == ["--check"]:
        doc = (HERE / "SPEEDUPS.md").read_text().splitlines()
        require([s for s in doc if " → " in s and s.startswith("| ")] == rows, "Stale speedup table")
    elif len(sys.argv) != 1:
        raise SystemExit("usage: speedups.py [--check]")
    print("\n".join(rows))
