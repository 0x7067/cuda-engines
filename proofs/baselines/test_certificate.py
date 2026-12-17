"""The standalone gate reads literal data, never arbitrary Lean commands."""

from hashlib import sha256
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
import unittest

from certificate import extract


HEADER = "import Timing\nset_option maxRecDepth 8192\n"
STATEMENT = "example : Timing.Bound [202] [99] 2 1 1 1 := Timing.certify (by decide) rfl\n"
CLAIM = HEADER + "-- observation\n" + STATEMENT


class Certificate(unittest.TestCase):
    def test_rebuilds_terms_without_labels(self):
        source, counts = extract(CLAIM.replace("observation", "a description, including #eval"))
        self.assertEqual(source, HEADER + STATEMENT)
        self.assertEqual(counts, {"Timing.Bound": 1})

    def test_median_allows_only_kernel_reduction(self):
        term = "example : Timing.MedianRates [1000000000] [500000000] 1 100 200 2000 := by decide\n"
        source, counts = extract(CLAIM.replace(STATEMENT, term))
        self.assertEqual(source, HEADER + term)
        self.assertEqual(counts, {"Timing.MedianRates": 1})
        with self.assertRaises(ValueError):
            extract(CLAIM.replace(STATEMENT, term.replace("by decide", "by native_decide")))

    def test_generation_requires_the_import(self):
        proof = "example : Generation.Verified [2] [2] [[2]] 3 1 1 1 1 := Generation.sound rfl\n"
        text = CLAIM.replace(STATEMENT, proof)
        with self.assertRaises(ValueError):
            extract(text)
        _, counts = extract(text.replace("import Timing", "import Timing\nimport Generation"))
        self.assertEqual(counts, {"Generation.Verified": 1})

    def test_seeded_replay_requires_the_import(self):
        proof = "example : Generation.Seeded [2] [2] 3 1 42 1409286176 1409286176 := Generation.sampled rfl\n"
        text = CLAIM.replace(STATEMENT, proof)
        with self.assertRaises(ValueError):
            extract(text)
        _, counts = extract(text.replace("import Timing", "import Timing\nimport Generation"))
        self.assertEqual(counts, {"Generation.Seeded": 1})

    def test_rejects_other_syntax(self):
        for text in [HEADER, CLAIM + "-- missing\n", CLAIM.replace("import Timing", "import Other"),
                     CLAIM.replace("202", "someFunction 202"), CLAIM.replace("rfl", "by sorry"),
                     CLAIM.replace("Timing.Bound", "Another.Bound"), CLAIM.replace("[99]", "[99.0]"),
                     CLAIM.replace("-- observation", "#eval 1"), CLAIM.replace("202", "?_")]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                extract(text)

    def test_wrong_digest_leaves_no_output(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.lean"
            output = Path(folder) / "claims.lean"
            path.write_text(CLAIM.replace("observation", "other"))
            command = [sys.executable, "-B", str(Path(__file__).with_name("certificate.py")),
                       str(path), str(output), "--sha256", sha256(CLAIM.encode()).hexdigest()]
            result = run(command, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SHA-256 mismatch", result.stderr)
            self.assertFalse(output.exists())
