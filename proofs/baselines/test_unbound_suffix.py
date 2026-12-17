import unittest

import unbound_suffix as suffix


class UnboundSuffix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = suffix.controls()
        cls.lines = suffix.LOG.read_text().splitlines()

    def changed(self, row, field, replacement):
        lines = self.lines.copy()
        fields = lines[row].split()
        fields[field] = replacement
        lines[row] = " ".join(fields)
        return lines

    def test_replay(self):
        (a, b), counts = suffix.replay(self.lines, self.refs)
        self.assertEqual([len(a), len(b)], [6, 6])
        self.assertEqual(counts, [[6, 42, 6], [18, 120, 48], [18, 126, 66]])
        self.assertEqual(suffix.final_state(), 7370993500602300764)
        # Exclude the warm-up and sampled times from both series.
        for idx in (0, 3, 42, 45):
            self.assertEqual(suffix.replay(self.changed(idx, 5, "100"), self.refs), ([a, b], counts))

    def test_missing_or_altered(self):
        for lines in (self.lines[:-1], self.lines[1:], self.lines + self.lines[:1],
                      self.changed(0, -1, "248044"), self.changed(6, 3, "0"),
                      self.changed(9, 5, "0"), self.changed(10, 6, "43"),
                      self.changed(6, 8, "111,7,2"), self.changed(7, 8, "8,7,7"),
                      self.changed(11, -1, "240000"), self.changed(46, -1, "240000"),
                      self.changed(42, 6, "42"), self.changed(47, 6, "43")):
            self.assertRaises(ValueError, suffix.replay, lines, self.refs)

    def test_reserve_and_stop(self):
        prefix = [1, 2, 3, 4]
        history = prefix + [5, 6, 7, 8, 248046] + prefix
        self.assertEqual(suffix.proposals(history, 7), [5, 6, 7, 8])
        self.assertEqual(suffix.proposals(history, 3), [])
        self.assertEqual(suffix.proposals(prefix + [5, 6, 7, 248044] + prefix, 7), [])
