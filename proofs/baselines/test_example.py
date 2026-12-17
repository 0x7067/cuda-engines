"""Portable provenance, rounding and run order checks, without a GPU."""

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase

import repeats
import target_control as control


@contextmanager
def recording(first):
    _, engine, a, b, ref = next(row for row in repeats.scenarios() if row[2] == first)
    with TemporaryDirectory() as temp:
        dest = Path(temp) / "copy"
        shutil.copytree(repeats.directory(a, b), dest, ignore=shutil.ignore_patterns(
            "terminal", "???????-???????"))
        yield dest, lambda: repeats.verify_pair(engine, a, b, ref, dest)


class CandidateExample(TestCase):
    def test_orders(self):
        for first, bound in (("9b4d3db", 1004), ("ffc24ed", 1050)):
            with recording(first) as (_, verify):
                before, after, same, distinct = verify()
                self.assertTrue(same and distinct)
                self.assertGreaterEqual(repeats.ratio(before, after), bound)

    def test_pack_binary_log_and_order_are_pinned(self):
        for first in ("9b4d3db", "ffc24ed"):
            with recording(first) as (root, verify):
                file = root / "reverse/capture.json"
                original = file.read_text()
                recorded = json.loads(original)
                for section, key in (("inputs", "pack"), ("inputs", "before"),
                                     ("outputs", next(k for k in recorded["outputs"]
                                                        if k.endswith(".txt"))),
                                     ("outputs", next(k for k in recorded["outputs"]
                                                        if k.endswith(".prefix")))):
                    altered = json.loads(original)
                    altered[section][key] = "0" * 64
                    file.write_text(json.dumps(altered))
                    with self.assertRaises(ValueError):
                        verify()
                recorded["order"].reverse()
                file.write_text(json.dumps(recorded))
                with self.assertRaises(ValueError):
                    verify()

    def test_changed_prefill_kept_separate_from_decode(self):
        with recording("ffc24ed") as (root, verify):
            for direction in control.DIRECTIONS:
                file = root / direction / "capture.json"
                data = json.loads(file.read_text())
                data["outputs"]["qwen/after.prefix"] = "a" * 64
                file.write_text(json.dumps(data))
            self.assertFalse(verify()[2])

    def test_relabeling_a_copy_does_not_make_a_second_measurement(self):
        for first in ("9b4d3db", "ffc24ed"):
            with recording(first) as (root, verify):
                shutil.copytree(root / "forward", root / "reverse", dirs_exist_ok=True)
                manifest = root / "reverse/capture.json"
                info = json.loads(manifest.read_text())
                info["order"].reverse()
                manifest.write_text(json.dumps(info))
                self.assertRaisesRegex(ValueError, "Repeated five-sample", verify)

    def test_median_rounds_ties_to_even(self):
        self.assertEqual(repeats.ratio([2001]*10, [2000]*10), 1000)
        self.assertEqual(repeats.ratio([2003]*10, [2000]*10), 1002)
        with self.assertRaises(ValueError):
            repeats.ratio([50]*9, [10]*10)

    def test_reject_broken_dispatch_record(self):
        ids, _ = control.reference()
        rows = []
        for r, masks in enumerate(((0, 1, 2, 3), *control.ORDERS)):
            for mask in masks:
                rows.append(f"target round {r} mask {mask} decode_ns {100 if r else 0} ids " +
                            " ".join(map(str, ids)))
        text = "\n".join(rows)
        self.assertEqual(control.check_log(text, "forward", ids), [[100]*4]*4)
        for bad in ("\n".join(rows[:-1]), text.replace("mask 0", "mask 1", 1),
                    text.replace("ns 100", "ns 0", 1), text.replace("ns 0", "ns 100", 1),
                    text.replace("ids ", "ids 9 ", 1)):
            with self.assertRaises(ValueError):
                control.check_log(bad, "forward", ids)
        with self.assertRaises(ValueError):
            control.check_log(text, "reverse", ids)
