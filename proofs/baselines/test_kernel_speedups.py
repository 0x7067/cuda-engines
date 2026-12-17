"""Reject changed schedules and verify the strict intervals on all observations."""

from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import unittest

from kernel_speedups import Case, ROOT, cases


class KernelSpeedups(unittest.TestCase):
    def test_panel(self):
        panel = list(cases())
        self.assertEqual(len(panel), 50)
        self.assertEqual(sum(len(row.old) for row in panel), 474)
        self.assertEqual(sum(len(row.old) * len(row.new) for row in panel), 5114)
        self.assertEqual([(r.kernel, r.shape) for r in panel if r.interval()[0] < 1000], [
            ("Qwen3.8 W4 final", "M=5"),
            ("Qwen4 MoE", "T=2, shared W4"),
            ("Qwen4 MoE", "T=4, shared W4"),
            ("Qwen4 MoE", "T=4, shared W8"),
            ("Qwen4 MoE", "T=8, shared W4"),
            ("Qwen4 MoE", "T=8, shared W8"),
        ])

    def test_every_comparison_with_rounding(self):
        for row in cases():
            lo, hi = row.interval()
            self.assertEqual(len(row.old), len(row.new))
            for x in row.old:
                for y in row.new:
                    self.assertLess(lo * (2*y+1), 1000 * (2*x-1))
                    self.assertLess(1000 * (2*x+1), hi * (2*y-1))
            self.assertGreaterEqual((lo+1) * (2*max(row.new)+1), 1000 * (2*min(row.old)-1))
            self.assertGreaterEqual(1000 * (2*max(row.old)+1), (hi-1) * (2*min(row.new)-1))
        # The half-unit allowances touch exactly. Neither side can claim a win.
        for x, y in ((1000001, 1000000), (1000000, 1000001)):
            self.assertEqual(Case("", "", 1, [x], [y]).interval(), (999, 1001))

    def test_radix_compares_builds(self):
        # First old/new radix samples are 8.314880 and 5.324800. The first
        # binary control times are 14.008321 and 14.110720, respectively.
        rows = [r for r in cases() if r.kernel == "Qwen4 radix"]
        self.assertEqual(len(rows), 10)
        self.assertEqual((rows[0].old[0], rows[0].new[0]), (8314880, 5324800))
        self.assertEqual(rows[0].interval(), (1555, 1584))

    def test_reject_bad_capture(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "kernels"
            shutil.copytree(ROOT, root)
            for name, old, new in [
                ("inkling_route.txt", "order=0", "order=1"),
                ("attn_res.txt", "launches=119", "launches=118"),
                ("gdn.txt", "old_warp=1", "old_warp=0"),
                ("gdn.txt", "compact=1", "compact=0"),
                ("gdn_m1.txt", "mode=sweep", "mode=reuse"),
                ("marlin_w4.txt", "tuned=0", "tuned=1"),
                ("w4expanded.log", "us=17050.624847", "us=17050.62484"),
                ("marlin_w8.txt", "K=5120", "K=5121"),
                ("moe.txt", "shared=4", "shared=8"),
                ("moe.txt", "us=22.528000", "us=0.000000"),
                ("qwen4_route.txt", "EXACT", "DRIFT"),
                ("radix_after.txt", "binary=14.091520", "binary=14.091521"),
                ("radix_before.txt", "radix=1 ", "radix=0 "),
                ("radix_before.txt", "pair=5", "pair=6"),
            ]:
                path = root / name
                original = path.read_text()
                bad = original.replace(old, new, 1)
                self.assertNotEqual(original, bad)
                path.write_text(bad)
                with self.subTest(name=name, edit=new), self.assertRaises(ValueError):
                    list(cases(root))
                path.write_text(original)


if __name__ == "__main__":
    unittest.main()
