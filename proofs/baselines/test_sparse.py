import unittest

import sparse


BEFORE = (sparse.HERE / "sparse/before.txt").read_text()
AFTER = (sparse.HERE / "sparse/after.txt").read_text()
MANIFEST = (sparse.HERE / "sparse.sha256").read_text()


class SparseTests(unittest.TestCase):
    def corrupt(self, text, *edits):
        for original, replacement in edits:
            with self.subTest(original=original, replacement=replacement):
                self.assertIn(original, text)
                edited = text.replace(original, replacement, 1)
                args = [BEFORE, AFTER, MANIFEST]
                args[args.index(text)] = edited
                self.assertRaises(ValueError, sparse.report, *args)

    def test_report(self):
        report = sparse.report(BEFORE, AFTER, MANIFEST)
        self.assertEqual(report, (sparse.HERE / "SPARSE.md").read_text())
        self.assertIn("1,527 rows", report)
        self.assertIn("decision 10 in the serial warm-up", report)

    def test_manifest(self):
        line = MANIFEST.splitlines(keepends=True)[0]
        self.corrupt(MANIFEST, (line, ""), (line, line + line), (line[:64], "0" * 64),
                     ("rows.bin", "other.bin"))

    def test_sparse_modes(self):
        runs = (sparse.HERE / "sparse/verifier.txt").read_text()
        control = sparse.parse(AFTER, True)["code"]
        for key, value in [("resumed=122", "resumed=121"), (" EXACT", " DIFF"),
                           ("pending=760", "pending=248046"), ("widths=2..8", "widths=2..7"),
                           ("pack=swift", "pack=dense8"), ("cold_tied_rows=0", "cold_tied_rows=12"),
                           ("26555,37780,11", "26555,795,11")]:
            with self.subTest(key=key):
                self.assertIn(key, runs)
                self.assertRaises(ValueError, sparse.verify_modes, runs.replace(key, value), control)
        self.assertRaises(ValueError, sparse.verify_modes, runs + runs, control)

    def test_shape_and_replay(self):
        self.corrupt(AFTER, ("case=json", "case=code"), ("scored=130", "scored=129"),
                     ("QSA restored", "QSA cold"), ("reject2 committed=3", "reject2 committed=2"),
                     ("order_only=0", "order_only=1"), ("vs_cold_scores=0", "vs_cold_scores=1"),
                     ("vs_cold_ids=0", "vs_cold_ids=1"), ("vs_cold_bf16=0", "vs_cold_bf16=1"),
                     ("sparse_replay=EXACT", "sparse_replay=DIFF"),
                     ("sparse_replay=EXACT", "sparse_replay=EXACT\nextra"))
        self.corrupt(BEFORE, ("bf16_elements=161", "bf16_elements=1"),
                     ("bf16[1906]=3a67/3a66", "bf16[1906]=7f80/3a66"),
                     ("vs_cold_scores=77", "vs_cold_scores=131"))

    def test_stop_and_greedy_controls(self):
        self.corrupt(BEFORE, ("case=code stop_check=1", "case=code stop_check=0"),
                     ("pending=760", "pending=248044"), ("26555,795", "26555,248046"),
                     ("26555,795", "26555,248320"), ("26555,795", "26555,37780"),
                     ("binary accept7 vs_serial=DIFF", "binary accept7 vs_serial=EXACT"),
                     ("radix reject2 vs_serial=EXACT", "radix reject2 vs_serial=DIFF"),
                     ("restored greedy=24342", "restored greedy=24343"))
        self.corrupt(AFTER, ("restored greedy=1156", "restored greedy=1157"),
                     ("pending=760", "pending=761"))

    def test_timing_consistency(self):
        self.corrupt(BEFORE, ("median_ms=64.759", "median_ms=64.758"),
                     ("tok_s=216.187", "tok_s=220.187"), ("repeat_drift=3", "repeat_drift=4"),
                     ("binary_time5", "binary_time4"), ("vs_cold=DIFF", "vs_cold=EXACT"))


if __name__ == "__main__":
    unittest.main()
