from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tune_attn_res import screen


class Screening(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "trial.txt"
        data = Path(__file__).parent / "speedups/kernels/attn_res.txt"
        self.capture = data.read_text().replace("cached=", "grouped=")

    def test_single_slow_sample_blocks_only_its_shape(self):
        self.path.write_text(self.capture.replace("grouped=1 launches=119 us=",
                                                 "grouped=1 launches=119 us=999", 1))
        self.assertEqual(screen(self.path), ["T=8", "T=512"])

    def test_reject_incomplete_or_mislabeled_runs(self):
        for bad in (self.capture.split("T=512")[0], self.capture.replace("EXACT", "FAIL"),
                    self.capture.replace("order=0", "order=1"), self.capture.replace("grouped", "cached")):
            self.path.write_text(bad)
            with self.assertRaises(ValueError):
                screen(self.path)


if __name__ == "__main__":
    unittest.main()
