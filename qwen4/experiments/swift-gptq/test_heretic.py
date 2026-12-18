"""Offline Swift overlay format checks, using tiny 128-element groups."""

import io
import struct
import unittest

import heretic


class OverlayTest(unittest.TestCase):
    def test_projection_slots(self):
        # Layers alternate 3 GDN blocks of 5 records, then 1 QSA block of 6.
        record = struct.pack("<I", 128) + bytes(130)
        blob = b"SWIFTW8\x01" + record * 210
        changes = list(heretic.edits(io.BytesIO(blob)))
        self.assertEqual(len(changes), 44)
        for layer in range(18, 40):
            qsa = layer % 4 == 3
            first = layer * 5 + layer // 4
            projection = "self_attn.o_proj" if qsa else "linear_attn.out_proj"
            for part, slot in [
                (projection, 3 if qsa else 2),
                ("mlp.shared_expert.down_proj", 5 if qsa else 4),
            ]:
                name = f"model.language_model.layers.{layer}.{part}.weight"
                self.assertIn((name, 12 + (first + slot) * len(record), 128), changes)

    def test_bad_overlay(self):
        with self.assertRaises(ValueError):
            list(heretic.edits(io.BytesIO(b"SWIFTW8\x02")))


if __name__ == "__main__":
    unittest.main()
