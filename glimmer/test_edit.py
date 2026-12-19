import hashlib
import io
import json
import struct
import unittest
from unittest.mock import patch

import edit


class EditTest(unittest.TestCase):
    def setUp(self):
        self.header = {}
        self.body = bytearray()
        self.rows = []
        for layer in range(edit.LAYERS):
            for writer in ("attn", "mlp"):
                key = f"V.layers.{layer}.{writer}"
                row = bytearray(edit.WIDTH * 4)
                struct.pack_into("<f", row, len(self.rows) * 4, 1.0)
                self.rows.append(row)
                self.add_tensor(key + ".s", [1], struct.pack("<f", 1.0))
                self.add_tensor(key + ".V", [edit.WIDTH, 1], row)

    def add_tensor(self, key, shape, data):
        start = len(self.body)
        self.body.extend(data)
        self.header[key] = dict(dtype="F32", shape=shape, data_offsets=[start, len(self.body)])

    def source(self):
        header = json.dumps(self.header, sort_keys=True).encode()
        return struct.pack("<Q", len(header)) + header + self.body

    def test_writer_order_and_exact_bytes(self):
        self.assertEqual(edit.pack(self.source()), b"".join(self.rows))

    def test_rejects_bad_strength(self):
        self.body[:4] = bytes(4)
        with self.assertRaisesRegex(ValueError, "strength"):
            edit.pack(self.source())

    def test_rejects_nan(self):
        struct.pack_into("<f", self.body, 4, float("nan"))
        with self.assertRaisesRegex(ValueError, "unit vector"):
            edit.pack(self.source())

    def test_rejects_wrong_shape(self):
        self.header["V.layers.0.attn.V"]["shape"] = [1, edit.WIDTH]
        with self.assertRaisesRegex(ValueError, "layout"):
            edit.pack(self.source())

    def test_retry_dropped_connection(self):
        data = b"download"
        with patch.object(edit, "SOURCE", hashlib.sha256(data).hexdigest()), \
                patch("urllib.request.urlopen", side_effect=[ConnectionError(), io.BytesIO(data)]), \
                patch("time.sleep"):
            self.assertEqual(edit.download(), data)

    def test_rejects_wrong_checksum(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            edit.verify(self.source(), edit.SOURCE)


if __name__ == "__main__":
    unittest.main()
