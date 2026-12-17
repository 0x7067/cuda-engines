"""A report must fail on changed controls even when all times are plausible."""

from fractions import Fraction
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_pins
import speedups as s


def capture(pack):
    return (s.ROOT / pack / "forward-before.txt").read_text().splitlines()


class Speedups(unittest.TestCase):
    def test_every_experiment_is_pinned(self):
        self.assertEqual(set(check_pins.EXPERIMENTS), set(s.CASES))
        self.assertEqual(set(check_pins.PANEL_LOGS), set(s.FORCED))
        for name in s.CASES:
            for order in check_pins.ORDERS:
                for side in ("before", "after"):
                    self.assertIn(f"{name}/{order}-{side}.txt", check_pins.required("speedups"))

    def test_median_same_rounding_as_lean(self):
        self.assertEqual(s.middle([2, 1, 1, 4]), Fraction(3, 2))
        self.assertEqual(s.middle([12, 4, 1]), 4)
        self.assertEqual(s.fixed(Fraction(2001, 2000), 3), "1.001")
        self.assertEqual(s.fixed(Fraction(1999, 2000), 3), "1.000")
        for field in ("ms=3.12", "ms=1e2", "ms=0.000001", "ms=-1.000000"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                s.ns(field)

    def test_long_context_requires_distinct_orders_and_the_original_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(s.ROOT / "long", root / "long")
            with patch.object(s, "ROOT", root):
                self.assertEqual(len(list(s.long_table())), 4)
                before = root / "long/forward-before.txt"
                other = root / "long/reverse-before.txt"
                original = other.read_text()
                other.write_text(before.read_text())
                with self.assertRaisesRegex(ValueError, "Duplicated timing"):
                    list(s.long_table())
                # Both selectors can agree with each other while disagreeing
                # with the original winner on this same 16K prompt.
                lines = original.splitlines()
                for i in [12, 13]:
                    fields = lines[i].split()
                    fields[2] = str(int(fields[2]) + 1)
                    lines[i] = " ".join(fields)
                other.write_text("\n".join(lines) + "\n")
                with self.assertRaisesRegex(ValueError, "Long-context ID drift"):
                    list(s.long_table())

    def test_inkling_controls_must_pass_but_do_not_contribute_time(self):
        rows = capture("inkling")
        expected = s.read("inkling", rows)
        for i in range(5):
            with self.subTest(control=i), self.assertRaises(ValueError):
                s.read("inkling", rows[:i] + [rows[i].replace("EXACT", "FAIL")] + rows[i+1:])
        for last in (rows[3], rows[4].replace("stop/stop", "length/length"),
                     rows[4].replace("3/7", "4/7"), rows[4].replace("pair=0", "pair=1"),
                     rows[4].replace("plain_ms=", "spec_ms="), rows[4] + "0"):
            with self.subTest(last=last), self.assertRaises(ValueError):
                s.read("inkling", rows[:4] + [last] + rows[5:])
        rows[4] = rows[4].rsplit(" ", 1)[0] + " spec_ms=1.000000"
        self.assertEqual(s.read("inkling", rows), expected)

    def test_inkling_keeps_all_three_prompts_per_trial(self):
        rows = capture("inkling")
        rows[6], rows[9] = rows[9], rows[6]
        self.assertRaises(ValueError, s.read, "inkling", rows)
        rows = capture("inkling")
        rows[-1] += " 0"
        self.assertRaises(ValueError, s.read, "inkling", rows)

    def test_qwen_verifier_acceptance_and_order(self):
        rows = capture("pi")
        for index, replacement in [(0, "EXACT"), (0, rows[0].replace("2..8", "3..8")),
                                   (0, "FAIL " + rows[0]), (1, rows[1] + " 0"), (5, rows[10]),
                                   (51, rows[51].replace("795/", "796/"))]:
            with self.subTest(index=index), self.assertRaises(ValueError):
                s.read("pi", rows[:index] + [replacement] + rows[index+1:])
        self.assertRaises(ValueError, s.read, "pi", rows[:-1])

    def test_dflash_checks_untimed_and_timed_trials(self):
        rows = capture("pi-draft")
        for index in (0, 10, 30):
            with self.subTest(index=index), self.assertRaises(ValueError):
                s.read("pi-draft", rows[:index] + [rows[index] + " 0"] + rows[index+1:])
        self.assertRaises(ValueError, s.read, "pi-draft", rows, "reverse")
        fields = rows[14].split()
        fields[8] = str(int(fields[8]) + 1)
        rows[14] = " ".join(fields)
        self.assertRaises(ValueError, s.read, "pi-draft", rows)

    def test_suffix_seeded_control(self):
        for field in (6, -1):
            rows = capture("unbound")
            fields = rows[42].split()
            fields[field] = str(int(fields[field]) + 1)
            rows[42] = " ".join(fields)
            with self.subTest(field=field), self.assertRaises(ValueError):
                s.read("unbound", rows)

    def test_digests_bind_unrounded_observations(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for file in check_pins.required("speedups"):
                (root / file).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(s.ROOT / file, root / file)
            p = root / "unbound/forward-after.txt"
            rows = p.read_text().splitlines()
            fields = rows[6].split()
            fields[5] = str(int(fields[5]) + 1)
            rows[6] = " ".join(fields)
            p.write_text("\n".join(rows) + "\n")
            self.assertRaisesRegex(ValueError, "Changed", check_pins.verify, "speedups", root)
            log = root / "panels/inkling/reverse/inkling/before.txt"
            log.write_text(log.read_text() + "\n")
            with patch.object(s, "ROOT", root), self.assertRaisesRegex(ValueError, "log drift"):
                s.panel_trials("inkling", *s.FORCED["inkling"])
