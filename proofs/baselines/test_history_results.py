"""Make sure every drift type stays outside the equal-score group."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import history_results as history


class HistoryResults(unittest.TestCase):
    def test_precedence_and_both_digests(self):
        ref = history.Run("bf16", True, [42, 1], ("trace", "panel"), [10] * 5, 1)
        self.assertEqual(history.category(ref, ref), "Same captured scores")
        for changes, label in (
            (dict(stable=False, mode="wht4", winners=[45, 1]), "Unstable IDs"),
            (dict(mode="wht4", winners=[45, 1]), "KV changed"),
            (dict(winners=[45, 1], digests=("other", "panel")), "ID changed"),
            (dict(digests=("trace", "other")), "Scores changed"),
            (dict(digests=("other", "panel")), "Scores changed"),
        ):
            changed = replace(ref, **changes)
            for pair in ((ref, changed), (changed, ref)):
                self.assertEqual(history.category(*pair), label)

    def test_reject_incomplete_or_ambiguous_score_index(self):
        digest = "1" * 64 + "  a.panel\n"
        ids = "a.panel\t248320" + "\t1" * 128 + "\n"
        with tempfile.TemporaryDirectory() as directory, patch.object(history, "HERE", Path(directory)):
            for manifest, index in (
                (digest, ids[:-3] + "\n"),
                (digest, ids.replace("\t1", "\t248320", 1)),
                (digest, ids.replace("a.panel", "b.panel")),
                (digest * 2, ids),
                (digest, ids * 2),
                ("", ids),
            ):
                (history.HERE / "panel-data.sha256").write_text(manifest)
                (history.HERE / "panels.tsv").write_text(index)
                with self.assertRaises(ValueError):
                    history.score_files("panels", 1)

    def test_checked_report(self):
        self.assertEqual(history.report(), (history.HERE / "HISTORY-RESULTS.md").read_text())


if __name__ == "__main__":
    unittest.main()
