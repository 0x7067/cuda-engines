"""Regression checks for serial, suffix and sampled DFlash controls."""

import unittest

import draft


class DraftTrials(unittest.TestCase):
    def fixture(self, reverse=False):
        rows = []
        directions = ("forward", "reverse")
        for engine in ((1, 0) if reverse else (0, 1)):
            for index, suffix in enumerate((0, 1, 1, 0, 0, 1, 0)):
                if reverse and index < 6:
                    suffix = 1 - suffix
                for p in range(4):
                    tokens = " ".join(str(i) for i in range(64*p, 64*p + 64))
                    rows.append(f"choices {p} {tokens}")
                ns = 100 * engine + 10 * suffix + index + 10
                rows.append(f"draft {directions[reverse]} {index//2} {engine} {suffix} "
                            f"{int(index == 6)} {ns} {420*engine} {192*engine} {7*suffix} {2*suffix}")
        return rows

    def test_measurements_exclude_warmup_and_sampling(self):
        ids = list(range(256))
        a, counts = draft.run(self.fixture(), "forward", ids)
        b, reverse = draft.run(self.fixture(True), "reverse", ids)
        self.assertEqual(a, [[13, 14], [22, 25], [113, 114], [122, 125]])
        self.assertEqual(b, [[12, 15], [23, 24], [112, 115], [123, 124]])
        self.assertEqual(counts, [[0]*4, [0, 0, 14, 4], [840, 384, 0, 0], [840, 384, 14, 4]])
        self.assertEqual(counts, reverse)
        self.assertEqual(draft.median2(a[0]+b[0]), 27)

    def test_every_id_matters(self):
        rows = self.fixture()
        ids = list(range(256))
        for i in (0, 13, 33, 35, 68):
            changed = rows.copy()
            changed[i] = changed[i].rsplit(" ", 1)[0] + " 256"
            self.assertRaises(ValueError, draft.run, changed, "forward", ids)
        self.assertRaises(ValueError, draft.run, rows, "reverse", ids)
        self.assertRaises(ValueError, draft.run, rows[:-1], "forward", ids)

    def test_counters_and_order(self):
        rows = self.fixture()
        for row, field, value in [(4, 6, 0), (4, 7, 1), (4, 9, 2), (9, 4, 0),
                                  (34, 5, 0), (39, 7, 0), (39, 8, 6), (39, 8, -1),
                                  (39, 7, 421), (39, 8, 191), (39, 8, 197), (9, 9, 3),
                                  (44, 10, 8), (44, 9, 1800), (69, 2, 2)]:
            changed = rows.copy()
            fields = rows[row].split()
            fields[field] = str(value)
            changed[row] = " ".join(fields)
            self.assertRaises(ValueError, draft.run, changed, "forward", list(range(256)))


if __name__ == "__main__":
    unittest.main()
