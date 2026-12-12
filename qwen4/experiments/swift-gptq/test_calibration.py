import unittest

import numpy as np
import torch
from calibrate import pack, quantize
from compare import metrics
from routed import quantize_routed


class TestCalibration(unittest.TestCase):
    def test_native_layout(self):
        codes = torch.arange(-8, 8, dtype=torch.int8).repeat(8)
        self.assertEqual(
            pack(codes).numpy().tobytes(), bytes.fromhex("1032547698badcfe") * 8
        )

    def test_error_feedback(self):
        torch.manual_seed(12)
        torch.set_num_threads(2)
        weights = torch.randn(16, 256)
        basis = torch.randn(10, 256)
        train, test = torch.randn(300, 10) @ basis, torch.randn(90, 10) @ basis
        q, s = quantize(weights, train)
        self.assertEqual(s.dtype, torch.float16)
        self.assertEqual(s.shape, (16, 2))
        scale = s.float().repeat_interleave(128, 1)
        rtn = (weights / scale).round().clamp(-8, 7)

        def loss(codes):
            return (
                ((codes.reshape_as(weights) * scale - weights) @ test.T).square().mean()
            )

        self.assertLess(loss(q), loss(rtn))
        zeros, scales = quantize(torch.zeros_like(weights), train * 0)
        self.assertTrue((scales > 0).all() and (zeros == 0).all())

    def test_routed_matches_reference(self):
        torch.manual_seed(5)
        w = torch.randn(64, 256).bfloat16()
        x = torch.randn(300, 256).bfloat16()
        q, s = quantize(w, x)
        p, native_s = quantize_routed(w, x)
        self.assertTrue(torch.equal(s, native_s))
        self.assertTrue(torch.equal(pack(q).flatten(1), p))

    def test_scores(self):
        x = np.array([[1.0, 1.0], [0.0, np.log(3)]])
        y = np.zeros_like(x)
        m = metrics(x, y, [0, 1])
        self.assertAlmostEqual(m["kl"], (0.75 * np.log(1.5) + 0.25 * np.log(0.5)) / 2)
        self.assertEqual(m["top1"], 0.5)
        self.assertAlmostEqual(m["ratio"], np.sqrt(1.5))
        self.assertAlmostEqual(metrics(x, x + 1000, [0, 1])["kl"], 0)
        with self.assertRaises(ValueError):
            metrics(x, y * np.nan, [0, 1])


if __name__ == "__main__":
    unittest.main()
