"""The full-score replay must keep row offsets and byte identity across blocks."""

from hashlib import sha256
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest

from compare_continuations import scan_scores


class ScoreBlocks(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "tiny"
        self.path.mkdir()
        self.rows = [([], [0] * 10), ([], [1])]
        zero, one = pack("<ff", 1., 0.), pack("<ff", 0., 1.)
        self.data = {"serial": zero * 10 + one, "source": zero * 8 + one * 2 + zero,
                     "packed": pack("<ff", 1., -0.) + zero * 9 + one}
        for mode, data in self.data.items():
            (self.path / (mode + ".decode")).write_bytes(data)

    def scan(self, output=None):
        return scan_scores(self.path, ("source", "packed"), self.rows, 2, output)

    def test_first_difference_resets_per_prompt(self):
        ids, hashes, same, first = self.scan(self.path.parent)
        self.assertEqual(ids["serial"], ids["packed"])
        self.assertEqual(same, {("source", 0): 8, ("source", 1): 0,
                                ("packed", 0): 9, ("packed", 1): 1})
        for mode, data in self.data.items():
            self.assertEqual(hashes[mode].digest(), sha256(data).digest())
        self.assertEqual(set(first), {("source", 0), ("source", 1)})
        for i, j, pos in [(0, 8, 8), (1, 0, 10)]:
            file = f"source-{i}-{j}.first"
            pair = (self.path / file).read_bytes()
            self.assertEqual(pair, b"".join(self.data[k][8*pos:8*pos+8] for k in ("source", "serial")))
            self.assertIn(sha256(pair).hexdigest(), first["source", i][1])

    def test_rejects_corruption_in_last_block(self):
        file = self.path / "serial.decode"
        data = self.data["serial"]
        for raw, reason in [(data[:-1], "Truncated"), (data + b"0", "Trailing"),
                            (data[:-4] + pack("<f", float("inf")), "Non-finite"),
                            (data[:-8] + data[:8], "serial choices differ")]:
            with self.subTest(reason=reason):
                file.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, reason):
                    self.scan()
