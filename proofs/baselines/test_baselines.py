"""Small corruption and rounding tests. No model, CUDA or network required."""

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from check_extras import draft_codes, draft_schema, fuse_alpha, qwen_schema
from check_pack import (Pack, Source, bf16, draft_ids, equal, expert_products, int8_codes,
                        invert_marlin, mx_fits, quantize, qwen4_plan, qwen_w8, widen)
from controls import (HERE, MODELS, QWEN3_KV, QWEN4_KV, check_space, dimensions,
                      prepare, proposals, verify)
from results import pairs
from vision_pair import embedding, metrics
from report_controls import read_panel, score
from baseline import check_witness, exact_units, stable, verify_inputs


class TempCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class Files(TempCase):
    def test_serial_verifier_coverage(self):
        # Four prompts. Full accepts at widths 2..8 and all seven
        # mismatches at width 8. Include both post-commit rows per case.
        keep = [*range(2, 9), *range(1, 8)]
        counts = f"cases={4*len(keep)} rows={4*sum(k+2 for k in keep)} vocab=248320"
        record = f"Verifier widths 2..8, keep 1..8, two continuation rows EXACT {counts}"
        expected = []
        for model in ("pi", "terminal", "cyber", "qwen4", "swift", "swift-dense8", "unbound"):
            modes = QWEN3_KV if model in ("pi", "terminal", "cyber") else QWEN4_KV
            expected.extend(f"{model} {mode} {record}" for mode in ("bf16", *modes))
        self.assertEqual((HERE / "verifiers.txt").read_text().splitlines(), sorted(expected))

    def test_capture_space_includes_all_outputs(self):
        prepare(self.root)
        with patch("controls.shutil.disk_usage") as usage:
            usage.return_value.total = 100_000_000_000
            usage.return_value.free = 25_945_317_888
            self.assertEqual(check_space(self.root, 15), 10_945_317_888)
            usage.return_value.free -= 1
            self.assertRaises(ValueError, check_space, self.root, 15)
            self.assertRaises(ValueError, check_space, self.root, -1)
            path = self.root / "swift/bf16.f32"
            path.write_bytes(b"partial")
            self.assertRaises(ValueError, check_space, self.root)
            with path.open("wb") as file:
                file.truncate(4 * 127 * 248320)
            self.assertEqual(check_space(self.root, 15), 10_945_317_888 - 4 * 127 * 248320)

    def test_vision_embeddings(self):
        path = self.root / "fixture.bf16"
        path.write_bytes(b"short")
        self.assertRaises(ValueError, embedding, path, "qwen4")
        x = np.ones((64, 2048), dtype="<u2") * 0x3f80
        x.tofile(path)
        ref = embedding(path, "qwen4")
        self.assertTrue(np.all(ref == 1))
        candidate = ref.copy()
        candidate[0] = -1
        low, mean, rmse = metrics(ref, candidate)
        self.assertAlmostEqual(low, -1)
        self.assertAlmostEqual(mean, 62/64)
        self.assertAlmostEqual(rmse, .25)
        candidate[1] = 0
        self.assertRaises(ValueError, metrics, ref, candidate)
        x[0, 0] = 0x7f80
        x.tofile(path)
        self.assertRaises(ValueError, embedding, path, "qwen4")

    def test_prepare_and_coverage(self):
        prepare(self.root)
        prepare(self.root)
        for name, configs in MODELS.items():
            with self.subTest(model=name):
                self.assertTrue((self.root / name).is_dir())
                if name != "inkling":
                    verify_inputs(self.root / name, {"tokens.i32"})
                comparisons = list(pairs(name))
                self.assertEqual(len(set(comparisons)), len(comparisons))
                self.assertEqual({item for pair in comparisons for item in pair}, set(configs))
                self.assertEqual(len(set(configs)), len(configs))
                self.assertTrue(all(a != b for a, b in comparisons))
        trace = self.root / "terminal/tokens.i32"
        trace.write_bytes(b"changed")
        self.assertRaises(ValueError, prepare, self.root)
        self.assertEqual(trace.read_bytes(), b"changed")

    def test_source_sizes_dtype_and_offsets(self):
        p = self.root / "example.safetensors"

        def source(start, end, shape):
            meta = {"x": {"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}}
            raw = json.dumps(meta).encode()
            p.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x80\x3f")
            return Source(self.root, p.name)

        src = source(0, 2, [1])
        np.testing.assert_array_equal(src.f32("x"), [1.0])
        self.assertRaises(ValueError, src.tensor, "x", "F16")
        for case in [(0, 3, [1]), (-1, 1, [1]), (0, 1, [1]), (0, 2, [-1, -1])]:
            with self.subTest(case=case), self.assertRaises(ValueError):
                source(*case).tensor("x")
        p.write_bytes(struct.pack("<Q", 100))
        self.assertRaises(ValueError, Source, self.root, p.name)

    def test_duplicate_or_escaping_index(self):
        index = self.root / "model.safetensors.index.json"
        for text in ['{"x":"a","x":"b"}', '{"x":"../y"}', '{"x":"/y"}', '{}']:
            index.write_text('{"weight_map":' + text + '}')
            with self.subTest(text=text), self.assertRaises(ValueError):
                Source(self.root)

    def test_draft_vocab(self):
        path = self.root / "ids.pt"
        ids = np.arange(40960, dtype="<i8")
        for last in (40959, 248320, -1, 1):
            ids[-1] = last
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("model/data/0", ids.tobytes())
                z.writestr("model/data.pkl", b"do not deserialize")
            if last == 40959:
                np.testing.assert_array_equal(draft_ids(path), ids)
            else:
                self.assertRaises(ValueError, draft_ids, path)

    def test_pack_directory_and_content(self):
        path = self.root / "small.ibin"
        header, entry = struct.Struct("<8sII3QII"), struct.Struct("<96sB7xQQ")
        base = header.size + 2 * entry.size

        def pack(name=b"b", arena=0, offset=2, length=2):
            path.write_bytes(header.pack(b"INKLBIN1", 1, 2, 4, 0, base, 0, 0)
                             + entry.pack(b"a", 0, 0, 2) + entry.pack(name, arena, offset, length)
                             + b"abcd")
            return Pack(path)

        data = pack()
        data.check("a", np.frombuffer(b"ab", dtype="u1"))
        self.assertRaisesRegex(ValueError, "byte 1", data.check, "b", np.frombuffer(b"cx", dtype="u1"))
        self.assertRaises(ValueError, data.check, "b", np.array([99], dtype="u1"))
        for changes in [dict(name=b""), dict(name=b"a"), dict(offset=1),
                        dict(arena=2), dict(length=3), dict(length=0)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                pack(**changes)
        path.write_bytes(path.read_bytes()[:-1])
        self.assertRaises(ValueError, Pack, path)

    def test_digest_pin(self):
        raw, pin = self.root / "raw", self.root / "test.sha256"
        raw.write_bytes(b"ok")
        line = hashlib.sha256(b"ok").hexdigest() + "  raw\n"
        pin.write_text(line)
        verify_inputs(self.root, {"raw"}, pin)
        self.assertRaises(ValueError, verify_inputs, self.root, {"missing"}, pin)
        pin.write_text(line * 2)
        self.assertRaises(ValueError, verify_inputs, self.root, {"raw"}, pin)
        pin.write_text(line)
        raw.write_bytes(b"no")
        self.assertRaises(ValueError, verify_inputs, self.root, {"raw"}, pin)
        self.assertRaises(ValueError, verify, {"test.sha256": line + line}, self.root)

    def test_panel_and_winner_index(self):
        verify_inputs(HERE, manifest=HERE / "panels.sha256")
        self.assertEqual(dimensions(Path("swift/kv-bf16.f32")), (127, 248320))
        self.assertEqual(dimensions(Path("inkling/native.panel")), (128, 200058))
        self.assertRaises(ValueError, dimensions, Path("inkling/native.f32"))
        p = self.root / "tiny.panel"
        p.write_bytes(b"\0" * 128 * 8)
        self.assertEqual(read_panel(self.root, "tiny", 2).shape, (128, 2))
        p.write_bytes(p.read_bytes()[:-1])
        self.assertRaises(ValueError, read_panel, self.root, "tiny", 2)
        data = np.array([[1, 3, 3], [-0., 0., -1.]], dtype="<f4")
        self.assertEqual(proposals(data, 2, 3), [1, 0])
        self.assertRaises(ValueError, proposals, data, 3, 2)
        self.assertRaises(ValueError, score, "bad", data, data, np.array([3, 0]))
        data[0, 0] = np.nan
        self.assertRaises(ValueError, proposals, data, 2, 3)


class Rounding(unittest.TestCase):
    def test_expert_products(self):
        # Cross-check the integer condition against binary64 products. All
        # products here have <= 4 bits of precision and fit in binary64.
        w = np.arange(256)
        e, m = (w >> 3) & 15, w & 7
        mag = np.ldexp(m + 8*(e != 0), np.maximum(e, 1) - 10)
        x = np.ldexp(mag[:, None], np.arange(255) - 127)
        with np.errstate(over="ignore", under="ignore"):
            y = x.astype("<f4")
        exact = ((x == y) & ((y.view("<u4") & 65535) == 0) & ((w[:, None] & 127) != 127))
        self.assertTrue(np.array_equal(exact, [[mx_fits(i, j) for j in range(255)] for i in range(256)]))
        self.assertEqual(int(exact.sum()), 254 * 255 - 96 - 560)
        self.assertFalse(mx_fits(0, 255))

        weights = np.zeros(64, dtype="u1")
        scales = np.array([0, 254], dtype="u1")
        self.assertEqual(expert_products("mx", weights, scales), 2)
        for index, code in ((0, 1), (63, 126), (63, 255)):
            bad = weights.copy()
            bad[index] = code
            self.assertRaises(ValueError, expert_products, "mx", bad, scales)
        self.assertRaises(ValueError, expert_products, "mx", weights, scales + 1)
        self.assertRaises(ValueError, expert_products, "mx", weights[:-1], scales)
        self.assertEqual(expert_products("nv", weights[:16], scales, np.ones(1)), 0)
        self.assertRaises(ValueError, expert_products, "nv", weights[:16], scales + 1, np.ones(1))
        self.assertRaises(ValueError, expert_products, "nv", weights[:16], scales, np.array([np.inf]))

    def test_bf16_ties_even(self):
        values = np.array([0x3f808000, 0x3f818000, 0xbf80ffff, 0x80000000], dtype="<u4").view("<f4")
        rounded = bf16(values)
        np.testing.assert_array_equal(rounded, [0x3f80, 0x3f82, 0xbf81, 0x8000])
        np.testing.assert_array_equal(bf16(widen(rounded)), rounded)

    def test_policy_boundaries(self):
        row = np.zeros((1, 128), dtype="<f4")
        row[0, :6] = [7, -7, 0.5, -0.5, 1.5, -1.5]
        packed, scale, changed, peak = quantize(row, 4)
        self.assertEqual((scale.item(), changed, peak), (1, 4, 0.5))
        np.testing.assert_array_equal(packed[0, :3], [0x1f, 0x79, 0x6a])
        np.testing.assert_array_equal(draft_codes(row)[0][0, :3], [0x1f, 0x88, 0x6a])
        row[0, :2] = [127, -127]
        np.testing.assert_array_equal(qwen_w8(row)[0][0, :6], [255, 1, 128, 128, 130, 126])
        np.testing.assert_array_equal(int8_codes(row)[0][0, :6], [127, -127, 0, 0, 2, -2])
        row[0, 2] = np.nextafter(np.float32(.5), np.float32(0))
        self.assertEqual(quantize(row, 8)[0][0, 2], 128)
        self.assertEqual(quantize(row, 8, overlay=True)[0][0, 2], 129)
        for f in (qwen_w8, draft_codes, int8_codes, lambda data: quantize(data, 4)):
            row[0, 2] = np.inf
            self.assertRaises(ValueError, f, row)

    def test_zero_scale(self):
        row = np.zeros((1, 128), dtype="<f4")
        self.assertEqual(int8_codes(row)[1].item(), 1.)
        self.assertEqual(draft_codes(row)[1].item(), 2**-24)
        self.assertEqual(qwen_w8(row)[1].item(), 0.)
        self.assertTrue((qwen_w8(row)[0] == 128).all())
        self.assertTrue((quantize(row, 4)[0] == 0x88).all())
        self.assertTrue((fuse_alpha(np.zeros(16, dtype="<f4")) == .25).all())

    def test_marlin_coordinates(self):
        for bits in (4, 8):
            data = np.zeros(32 * 256 * bits // 8, dtype="u1")
            for n in range(32):
                for k in range(256):
                    tile = (n//16 * 4 + k//64) * 1024
                    lane = 4*(n%8) + k%8//2
                    code = (n*13 + k*11 + n//16 + k//64) % (1 << bits)
                    if bits == 4:
                        offset = tile + 8*(4*lane + 2*(n%16//8) + k%64//32) + 4*(k%2) + k%32//8
                        data[offset//2] |= code << (4*(offset%2))
                    else:
                        offset = tile + 4*(4*(lane + 32*(n%16//8)) + k%64//16) + 2*(k%16//8) + k%2
                        data[offset] = code ^ 128
            n, k = np.indices((32, 256))
            ref = ((n*13 + k*11 + n//16 + k//64) % (1 << bits)).astype("u1")
            if bits == 4:
                ref = ref[:, ::2] | (ref[:, 1::2] << 4)
            equal("layout", invert_marlin(data, 256, bits), ref)

    def test_plans_cover_distinct_tensors(self):
        self.assertEqual(len(set(qwen_schema())), 333)
        self.assertEqual(len(list(draft_schema())), 66)
        self.assertEqual(len({n for _, names in draft_schema() for n in names}), 81)
        for mtp in (False, True):
            for bits in (4, 8):
                plan = qwen4_plan(bits, mtp)
                self.assertEqual(len({name for name, _, _ in plan}), 1006 if mtp else 975)
                self.assertEqual(sum(2 if kind in (4, 8) else 1 for _, _, kind in plan),
                                 1529 if mtp else 1482)


class Witness(unittest.TestCase):
    def test_strict_peaks(self):
        a, b, c = (np.zeros(248320, dtype="<f4") for _ in range(3))
        a[1698], b[6851], c[6851] = 18.625, 18.5, 18.125
        check_witness(a, b, c)
        c[-1] = 18.125
        self.assertRaises(ValueError, check_witness, a, b, c)
        a[0] = np.nan
        self.assertRaises(ValueError, check_witness, a, b)

    def test_margin(self):
        scores = np.array([1., 2., 0.])
        self.assertTrue(stable(scores, scores - 100))
        self.assertFalse(stable(scores, np.array([1.5, 1.5, 0.])))
        self.assertFalse(stable(scores, np.array([4., 2., 0.])))
        self.assertRaises(ValueError, exact_units, np.array([2**-33]))


if __name__ == "__main__":
    unittest.main()
