"""Regression checks for the optional Swift verifier capture and score witnesses."""

from hashlib import sha256
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import fast_verify as fv


LOG = fv.LOG.read_text()
RECORDS = (fv.HERE / "continuations.tokens").read_text()


class FastCapture(unittest.TestCase):
    def test_recorded_run(self):
        cases, times = fv.parse(LOG, RECORDS)
        self.assertEqual(cases, {"chat": (57, 1892, 13), "math": (61, 1104, 11),
                                 "pt": (17, 3825, 55822), "json": (63, 16, 17)})
        samples = [int(line.split(" ns=")[1]) for line in LOG.splitlines()[6:]]
        self.assertEqual(times, [[samples[i] for i in order]
                                 for order in ((0, 3, 4, 7, 8), (1, 2, 5, 6, 9))])
        report = fv.report(LOG, cases, times)
        self.assertEqual(report, (fv.HERE / "FAST-VERIFY.md").read_text())
        self.assertIn("ineligible for an exact speedup claim", report)

    def corrupt(self, *edits):
        for old, new in edits:
            with self.subTest(old=old, new=new):
                self.assertIn(old, LOG)
                self.assertRaises(ValueError, fv.parse, LOG.replace(old, new, 1), RECORDS)

    def test_timing_work_and_order(self):
        self.corrupt(("pair=5", "pair=4"), ("order=1", "order=0"),
                     ("pair=2 order=0 fast=1", "pair=2 order=0 fast=0"),
                     ("tokens=762", "tokens=768"), ("steps=239", "steps=240"),
                     ("steps=240", "steps=239"), ("ns=3802319686", "ns=0"),
                     ("ns=3802319686", "ns=-1"), ("ns=3802319686", "ns=1.5"))
        lines = LOG.splitlines(keepends=True)
        for changed in (lines[:-1], lines + lines[-1:]):
            self.assertRaises(ValueError, fv.parse, "".join(changed), RECORDS)
        # Reverse pair 2 while preserving each mode's workload and the order labels.
        fixed = [lines[9].replace("order=1", "order=0"), lines[8].replace("order=0", "order=1")]
        self.assertRaises(ValueError, fv.parse, "".join(lines[:8] + fixed + lines[10:]), RECORDS)

    def test_trace_shape_score_drift_and_common_inputs(self):
        self.corrupt(("name=code", "name=chat"), ("common=57", "common=56"),
                     ("same_history=58", "same_history=57"), ("same_history=128", "same_history=129"),
                     ("identical=1", "identical=2"), ("first_score=1", "first_score=2"),
                     ("ids=760,1156,", "ids=760,"), ("ids=760,", "ids=760,760,"),
                     ("ids=760,1156,", "ids=760,1157,"))
        first, rest = LOG.split("\n", 1)
        start, ids = first.split(" ids=")
        tokens = ids.split(",")
        for bad in ("248044", "248046", "248320", "-1"):
            with self.subTest(token=bad):
                tokens[-1] = bad
                self.assertRaises(ValueError, fv.parse, f"{start} ids={','.join(tokens)}\n{rest}", RECORDS)
        # An accurately reported first-token mismatch would contradict identical prefill.
        changed = first.replace("common=57 same_history=58", "common=0 same_history=1")
        self.assertRaises(ValueError, fv.parse, changed.replace("ids=760,", "ids=761,") + "\n" + rest, RECORDS)

    def test_unexpected_counterexample(self):
        lines = LOG.splitlines()
        # A new disagreement at the very last code token still has 128 comparable rows.
        prefix, last = lines[1].rsplit(",", 1)
        lines[1] = prefix.replace("common=128", "common=127") + f",{int(last) ^ 1}"
        with self.assertRaisesRegex(ValueError, "Unexpected counterexamples"):
            fv.parse("\n".join(lines), RECORDS)

    def test_reference_histories(self):
        for mode in ("serial", "suffix", "dflash"):
            prefix = f"swift chat {mode} "
            changed = RECORDS.replace(prefix + "760 ", prefix + "761 ", 1)
            with self.subTest(mode=mode):
                self.assertNotEqual(changed, RECORDS)
                self.assertRaises(ValueError, fv.parse, LOG, changed)
        prompt = next(row for row in RECORDS.splitlines(True) if row.startswith("swift chat prompt "))
        for changed in (RECORDS.replace(prompt, ""), RECORDS + prompt):
            self.assertRaises(ValueError, fv.parse, LOG, changed)

    def test_stop_in_default_history_after_divergence(self):
        for stop in ("248044", "248046"):
            rows = RECORDS.splitlines()
            for i, row in enumerate(rows):
                if row.startswith(("swift chat serial ", "swift chat suffix ", "swift chat dflash ")):
                    fields = row.split()
                    fields[3 + 100] = stop
                    rows[i] = " ".join(fields)
            with self.subTest(stop=stop), self.assertRaisesRegex(ValueError, "Invalid or stopped trace"):
                fv.parse(LOG, "\n".join(rows) + "\n")


class FastReport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "log"
        self.log.write_text(LOG)
        self.records = self.root / "continuations.tokens"
        self.records.write_text(RECORDS)
        for name in ("FAST-VERIFY.md", "fast-verify.tsv", "fast-verify.sha256"):
            (self.root / name).write_bytes((fv.HERE / name).read_bytes())
        pins = ""
        for name in fv.TRIALS:
            raw = "".join(line.split(" ", 1)[1] for line in RECORDS.splitlines(True)
                          if line.startswith(name + " "))
            pins += f"{sha256(raw.encode()).hexdigest()}  {name}/runs.txt\n"
        (self.root / "continuations.sha256").write_text(pins)

    def verify(self, *args):
        with patch("sys.argv", ["fast_verify.py", *args]), patch.object(fv, "HERE", self.root), \
                patch.object(fv, "LOG", self.log):
            fv.main()

    def test_report_binds_the_full_log_and_reference(self):
        self.verify()
        first, rest = LOG.split("\n", 1)
        stem, last = first.rsplit(",", 1)
        changed = f"{stem},{int(last) ^ 1}\n{rest}"
        self.assertEqual(fv.parse(changed, RECORDS), fv.parse(LOG, RECORDS))
        for edited in (changed, LOG.replace("ns=3802319686", "ns=3802319687")):
            self.log.write_text(edited)
            with self.assertRaisesRegex(ValueError, "Stale FAST-VERIFY"):
                self.verify()
        self.log.write_text(LOG)
        self.records.write_text(RECORDS.replace("swift chat prompt ", "swift chat prompt 5 ", 1))
        with self.assertRaisesRegex(ValueError, "Changed prompt"):
            self.verify()

    def test_matching_first_two_ranks_do_not_authenticate_the_score_rows(self):
        # Synthetic rows reproduce every reported rank. The original hashes must still reject them.
        cases, _ = fv.parse(LOG, RECORDS)
        for name, (_, x, y) in cases.items():
            pair = bytearray(fv.V * 8)
            for offset, score in ((x, 2), (y, 1), (fv.V + y, 2), (fv.V + x, 1)):
                struct.pack_into("<f", pair, 4 * offset, score)
            (self.root / f"{name}.first").write_bytes(pair)
        with self.assertRaisesRegex(ValueError, "Stale fast-verify.sha256"):
            self.verify("--rows", str(self.root))


@patch.object(fv, "V", 8)
class FastEvidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.serial = self.root / "serial"
        self.pair = self.root / "math.first"
        self.cases = {"math": (61, 2, 5)}
        self.default = struct.pack("<8f", 0, 2, 3, 0, 0, 0, 0, 0)
        self.fast = struct.pack("<8f", 0, 0, 0, 0, 0, 3, 0, 2)
        self.pair.write_bytes(self.default + self.fast)
        # Math is prompt 2 (zero-based) in the independent 192-row serial capture.
        with self.serial.open("wb") as f:
            f.truncate(6 * 192 * 8 * 4)
            f.seek((2 * 192 + 61) * 8 * 4)
            f.write(self.default)

    def test_strict_winners_runners_and_digest(self):
        expected = {"fast-verify.tsv": "math.first\tswift\tdefault\tfast\t61\t8\t2\t1\t5\t7\n",
                    "fast-verify.sha256": sha256(self.default + self.fast).hexdigest() + "  math.first\n"}
        for serial in (None, self.serial):
            self.assertEqual(fv.artifacts(self.root, serial, self.cases), expected)

    def test_serial_checks_every_byte_at_the_right_prompt_and_position(self):
        initial = fv.artifacts(self.root, None, self.cases)
        # Changing +0 to -0 leaves every score comparison unchanged.
        self.pair.write_bytes(struct.pack("<f", -0.0) + self.default[4:] + self.fast)
        changed = fv.artifacts(self.root, None, self.cases)
        self.assertEqual(initial["fast-verify.tsv"], changed["fast-verify.tsv"])
        self.assertNotEqual(initial["fast-verify.sha256"], changed["fast-verify.sha256"])
        with self.assertRaisesRegex(ValueError, "Default row differs"):
            fv.artifacts(self.root, self.serial, self.cases)
        self.pair.write_bytes(self.default + self.fast)
        self.serial.write_bytes(self.default)
        with self.assertRaisesRegex(ValueError, "Wrong serial capture size"):
            fv.artifacts(self.root, self.serial, self.cases)

    def test_incomplete_swapped_or_invalid_rows(self):
        pair = self.default + self.fast
        for bad in (pair[:-1], pair + b"\0", self.fast + self.default):
            self.pair.write_bytes(bad)
            self.assertRaises(ValueError, fv.artifacts, self.root, None, self.cases)
        for offset in (0, len(self.default)):
            for word in (0x00000001, 0x7FC00000, 0xFF800000, 0x40800000, 0x40400000):
                # A low F32 bit, NaN, -inf, a wrong winner, or a tied higher-index winner.
                with self.subTest(offset=offset, word=hex(word)):
                    data = bytearray(pair)
                    struct.pack_into("<I", data, offset + 6 * 4, word)
                    self.pair.write_bytes(data)
                    self.assertRaises(ValueError, fv.artifacts, self.root, None, self.cases)


if __name__ == "__main__":
    unittest.main()
