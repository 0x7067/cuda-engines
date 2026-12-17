"""Cross-check the published historical tables using only portable records.

Whole-file digests determine complete matches. For unequal files the ID
lists only bound how many rows can be identical. Exact partial counts
still require the raw captures and check-revisions or check-panels.
"""

from collections import deque
from itertools import islice, pairwise
import re
from statistics import median
import unittest

from controls import HERE
from history_results import score_files
import paired
import panels
import revisions
from timing import require


def matches(a, b):
    return sum(x == y for x, y in zip(a, b, strict=True))


def score_counts(files, pairs, printed):
    """Check each component separately, e.g. 127 trace rows plus 128 panel rows."""
    hashes, ids = files
    size = hits = low = high = 0
    for a, b in pairs:
        n = len(ids[a])
        agree = matches(ids[a], ids[b])
        size += n
        hits += agree
        if hashes[a] == hashes[b]:
            require(agree == n, f"Same digest with different winners for {a} and {b}")
            low += n
            high += n
        else:
            high += min(agree, n - 1)
    same = int(printed.partition("/")[0])
    require(printed == f"{same}/{size}" and low <= same <= high,
            f"Impossible identical-row count {printed} for {pairs}")
    return hits, printed


class Report:
    def __init__(self, text):
        self.lines = deque(s.strip() for s in text.splitlines()
                           if s.strip().startswith(("|", "- ", "## Cumulative change")))

    def expect(self, line):
        actual = self.lines.popleft() if self.lines else ""
        require(actual == line, f"Expected {line}, found {actual}")

    def header(self, columns):
        self.expect(f"| {columns} |")
        rule = self.lines.popleft() if self.lines else ""
        require(re.fullmatch(r"\|(?:---:?\|)+", rule)
                and rule.count("|") == columns.count("|") + 2, "Bad table header")

    def row(self, *cells):
        self.expect("| " + " | ".join(cells) + " |")

    def byte_field(self, column):
        fields = self.lines[0].split(" | ") if self.lines else []
        require(len(fields) > column, "Missing byte count")
        return fields[column]

    def cumulative_bytes(self):
        match = self.lines and re.search(r" and (\d+/255) complete rows\.", self.lines[0])
        require(match, "Missing cumulative byte count")
        return match[1]

    def finish(self):
        require(not self.lines, "Extra historical rows")


def rates(trial, prefill, decode=128):
    return (f"{prefill * 1e9 / median(trial.prefill):.2f}",
            f"{decode * 1e9 / median(trial.decode):.2f}")


def ratios(old, new, terms, *, bounds=None, key="", parity=""):
    for stage in ("prefill", "decode"):
        x, y = getattr(old, stage), getattr(new, stage)
        lo, hi = revisions.bounds(x, y, terms)
        if bounds is not None:
            bounds.append(f"{key} {stage} {lo} {hi} {parity}")
        yield f"{float(revisions.speed(x, y)):.3f} ({lo/1000:.3f}, {hi/1000:.3f})"


def check_revisions(text):
    report = Report(text)
    report.header("Build | KV | Top-1 | Byte equal | Prefill ID equal | Prefill tok/s | "
                  "Decode tok/s | Prefill ratio | Decode ratio")
    files = score_files("revisions", 104)
    log = iter((HERE / "revisions.txt").read_text().splitlines())
    runs = {}
    for name in revisions.COMMITS:
        require(next(log, None) == f"revision {name}", "Wrong revision order")
        runs[name] = revisions.parse("\n".join(islice(log, 14)))
    require(next(log, None) is None and "".join(revisions.intervals(runs)) ==
            (HERE / "revisions.bounds").read_text(), "Wrong revision intervals")

    def counts(a, b, mode, field):
        pairs = [(f"{a}/{mode}.{ext}", f"{b}/{mode}.{ext}") for ext in ("f32", "panel")]
        hits, same = score_counts(files, pairs, field)
        return f"{hits}/255", same

    for mode in revisions.MODES:
        previous = None
        for name, run in runs.items():
            trial = run[mode]
            require(files[1][f"{name}/{mode}.f32"] == trial.predictions[:-1], "Wrong trace IDs")
            parity, speed = ("—", "—", "—"), ("—", "—")
            if previous:
                old = runs[previous][mode]
                prefill = "yes" if old.predictions[-1] == trial.predictions[-1] else "no"
                parity = (*counts(previous, name, mode, report.byte_field(3)), prefill)
                speed = ratios(old, trial, 1)
            report.row(f"`{name}`", mode, *parity, *rates(trial, 128, 127), *speed)
            previous = name
    a, b = revisions.COMMITS[0], revisions.COMMITS[-1]
    report.expect(f"## Cumulative change from `{a}` to `{b}`")
    for mode in revisions.MODES:
        old, new = runs[a][mode], runs[b][mode]
        hits, same = counts(a, b, mode, report.cumulative_bytes())
        report.expect(f"- **{mode}** matched {hits} winners and {same} complete rows. "
                      f"Median prefill speed changed by {float(revisions.speed(old.prefill, new.prefill)):.3f}× "
                      f"and decode speed by {float(revisions.speed(old.decode, new.decode)):.3f}×.")
    report.finish()


def read_panel(log, title, engine, mode, archive=False):
    require(next(log, None) == title, f"Expected {title}")
    return panels.parse(list(islice(log, 7)), engine, mode, archive=archive)


def check_panels(text):
    report = Report(text)
    columns = "Repeats | Prefix IDs | Decode IDs | Byte equal | Pre tok/s | Decode tok/s | Pre ratio | Decode ratio"
    report.header("Engine | Build | KV | " + columns)
    files = score_files("panels", 37)
    log = iter((HERE / "panels.txt").read_text().splitlines())
    fixed = iter((HERE / "isolated.txt").read_text().splitlines())
    runs, failures, intervals = {}, [], []

    def comparison(engine, a, b, column):
        old, new = runs[engine, a], runs[engine, b]
        p = matches(old.predictions[::33], new.predictions[::33])
        pairs = [(f"{engine}/{a}.panel", f"{engine}/{b}.panel")]
        hits, same = score_counts(files, pairs, report.byte_field(column))
        speed = ratios(old, new, 4, bounds=intervals, key=f"{engine} {a} {b}", parity=f"{p} {hits}")
        return (f"{p}/4", f"{hits}/128", same), speed

    for engine, (n, _) in panels.ENGINES.items():
        previous = None
        for name in revisions.SNAPSHOTS[engine]:
            mode = panels.cache(engine, name)
            trial = read_panel(log, f"revision {engine} {name}", engine, mode, True)
            runs[engine, name] = trial
            if trial.stable < 6:
                failures.append(f"- {engine} `{name}` changed at {', '.join(panels.disagreements(trial))}.")
            parity, speed = comparison(engine, previous, name, 6) if previous else (("—",) * 3, ("—",) * 2)
            report.row(engine, f"`{name}`", mode, f"{trial.stable}/6", *parity, *rates(trial, n), *speed)
            previous = name
    report.expect("## Cumulative change")
    report.header("Engine | Builds | Prefix IDs | Decode IDs | Byte equal | Pre ratio | Decode ratio")
    for engine in panels.ENGINES:
        names = revisions.SNAPSHOTS[engine]
        a, b = names[0], names[-1]
        parity, speed = comparison(engine, a, b, 4)
        report.row(engine, f"`{a}` → `{b}`", *parity, *speed)
    for failure in failures:
        report.expect(failure)
    report.header("Control | Reference | Candidate | " + columns)
    corrected = [a + "-fixed" for a in revisions.SNAPSHOTS["qwen"][:4]]
    for name in corrected:
        runs["qwen", name] = read_panel(fixed, f"revision qwen {name}", "qwen", "bf16")
    for a, b in [*pairwise(corrected), (corrected[0], revisions.SNAPSHOTS["qwen"][-1])]:
        parity, speed = comparison("qwen", a, b, 6)
        report.row("isolated", f"`{a}`", f"`{b}`", "6/6", *parity, *rates(runs["qwen", b], 144), *speed)
    require(next(log, None) is None and next(fixed, None) is None, "Extra panel runs")
    for (engine, name), trial in runs.items():
        require(panels.predictions(trial) == files[1][f"{engine}/{name}.panel"], "Wrong panel IDs")
    # The report groups the two cumulative rows together, unlike panels.bounds.
    require(sorted(intervals) == sorted((HERE / "panels.bounds").read_text().splitlines()),
            "Wrong panel intervals")
    report.finish()


def check_paired(text, manifest):
    report = Report(text)
    report.header("Engine | KV | Order | Prefill tok/s | Decode tok/s | Prefill ratio | Decode ratio")
    log = iter((HERE / "paired.txt").read_text().splitlines())
    pins = iter(manifest.splitlines())
    intervals, winners = [], []
    for engine, mode in paired.MODES.items():
        n, width = panels.ENGINES[engine]
        reference = {}
        for order, label in zip(paired.ORDERS, ("scalar first", "paired first"), strict=True):
            trials, prefixes = [], []
            for side in paired.BUILDS:
                trial = read_panel(log, f"run {engine} {order} {side}", engine, mode)
                trials.append(trial)
                for ext, ids, index in (("panel", panels.predictions(trial), winners),
                                        ("prefix", trial.predictions[::33], prefixes)):
                    name = f"{order}/{engine}/{side}.{ext}"
                    sha, path = next(pins, "").split("  ")
                    require(path == name and re.fullmatch("[0-9a-f]{64}", sha)
                            and reference.setdefault(ext, (sha, ids)) == (sha, ids),
                            f"Wrong paired digest or winners for {name}")
                    index.append("\t".join(map(str, (name, width, *ids))))
            winners.extend(prefixes)
            speed = ratios(*trials, 4, bounds=intervals, key=f"{order} {engine} before after", parity="4 128")
            pre, dec = zip(*(rates(t, n) for t in trials))
            report.row(engine, mode, label, " → ".join(pre), " → ".join(dec), *speed)
    require(next(log, None) is None and next(pins, None) is None, "Extra paired records")
    require(winners == (HERE / "paired.tsv").read_text().splitlines(), "Wrong paired predictions")
    require(intervals == (HERE / "paired.bounds").read_text().splitlines(), "Wrong paired intervals")
    report.finish()


class HistoricalReports(unittest.TestCase):
    def reject_edits(self, check, name, edits, *args):
        text = (HERE / name).read_text()
        check(text, *args)
        last = next(s for s in reversed(text.splitlines()) if s.startswith("| "))
        for edited in (text.replace(last, "", 1), text + last + "\n"):
            self.assertRaises(ValueError, check, edited, *args)
        for old, new in edits:
            with self.subTest(report=name, edit=new):
                self.assertIn(old, text)
                self.assertRaises(ValueError, check, text.replace(old, new, 1), *args)

    def test_qwen4(self):
        self.reject_edits(check_revisions, "REVISIONS.md", [
            ("232/255 | 0/255", "232/255 | 255/255"),
            ("255/255 | 255/255", "255/255 | 254/255"),
            ("249/255 | 127/255", "249/255 | 126/255"),
            ("1.336 (1.332, 1.338)", "1.336 (1.333, 1.338)"),
            ("decode speed by 1.636×", "decode speed by 2.636×"),
        ])

    def test_panels(self):
        self.reject_edits(check_panels, "PANEL-HISTORY.md", [
            ("127/128 | 0/128", "127/128 | 128/128"),
            ("128/128 | 64/128", "128/128 | 128/128"),
            ("1.075 (1.068, 1.083)", "9.999 (1.068, 1.083)"),
            ("`86796fa` → `1a90a20`", "`1a90a20` → `86796fa`"),
            ("127/128 | 109/128", "128/128 | 109/128"),
        ])

    def test_paired(self):
        pins = (HERE / "paired-data.sha256").read_text()
        self.reject_edits(check_paired, "PAIRED.md", [
            ("scalar first", "paired first"),
            ("548.32 → 543.16", "543.16 → 548.32"),
            ("0.993 (0.985, 1.000)", "1.993 (1.985, 2.000)"),
        ], pins)
        for index in (2, 7):
            rows = pins.splitlines()
            rows[index] = "0" * 64 + rows[index][64:]
            with self.assertRaisesRegex(ValueError, "Wrong paired digest"):
                check_paired((HERE / "PAIRED.md").read_text(), "\n".join(rows))


if __name__ == "__main__":
    unittest.main()
