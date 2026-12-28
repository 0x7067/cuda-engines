"""Exercise both orders against the checked-in full-model captures."""

from argparse import Namespace
from pathlib import Path
from subprocess import CompletedProcess
import unittest
from unittest.mock import patch

import compare_inkling

FIXTURES = Path(__file__).resolve().parents[1] / "proofs/baselines/speedups/inkling"


class Comparison(unittest.TestCase):
    def replay(self, corrupt=False, drift=False):
        def execute(command, **kwargs):
            binary, _, _, _, _, tmp = command
            order = "forward" if run.call_count <= 2 else "reverse"
            lines = (FIXTURES / f"{order}-{binary.name}.txt").read_text().splitlines()
            ids = "\n".join(lines[20:])
            if corrupt and binary.name == "after":
                # Both policies and every round agree inside the candidate.
                ids = ids.replace(" 200001 ", " 123 ")
            (Path(tmp) / "runs.txt").write_text(ids)
            with (Path(tmp) / "serial.decode").open("wb") as scores:
                scores.truncate(4 * 167 * 200058)
                if drift and binary.name == "after":
                    scores.write(b"x")
            return CompletedProcess(command, 0, "\n".join(lines[:20]))

        with patch.object(compare_inkling.subprocess, "run", side_effect=execute) as run:
            return compare_inkling.compare(Namespace(baseline=Path("before"), candidate=Path("after"),
                                                      model="pack", tokenizer="tokenizer"))

    def test_paired_orders(self):
        report = self.replay()
        self.assertEqual([r["role"] for r in report["runs"]],
                         ["baseline", "candidate", "candidate", "baseline"])
        self.assertEqual(report["ids"], "EXACT")
        self.assertTrue(report["faster_in_both_orders"]["serial"])
        self.assertAlmostEqual(report["speedups"][0]["serial"], 1.13545, places=4)

    def test_changed_logits_block_promotion(self):
        report = self.replay(drift=True)
        self.assertEqual(report["ids"], "EXACT")
        self.assertFalse(report["passed"])

    def test_cross_build_drift(self):
        with self.assertRaisesRegex(ValueError, "IDs differ"):
            self.replay(corrupt=True)


if __name__ == "__main__":
    unittest.main()
