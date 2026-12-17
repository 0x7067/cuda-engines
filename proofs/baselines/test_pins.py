"""Omitting a losing score must not make its whole file optional."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import check_pins


class Pins(unittest.TestCase):
    def test_all_swift_row_checksums_are_mandatory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = sorted(check_pins.required("swift-row52"))
            pins = root / "swift-row52.sha256"
            lines = []
            for path in paths:
                value = path.encode()
                (root / path).write_bytes(value)
                lines.append(f"{hashlib.sha256(value).hexdigest()}  {path}\n")
            pins.write_text("".join(lines))
            check_pins.verify("swift-row52", root, root)
            for altered in (lines[:-1], lines + lines[:1], lines + ["malformed\n"],
                            lines + [lines[0].replace(paths[0], "extra.row52")]):
                pins.write_text("".join(altered))
                self.assertRaises(ValueError, check_pins.verify, "swift-row52", root, root)
            pins.write_text("".join(lines))
            (root / paths[0]).write_bytes(b"changed")
            self.assertRaisesRegex(ValueError, "Changed", check_pins.verify, "swift-row52", root, root)

    def test_indexed_checks_require_the_exact_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = root / "repeats.sha256"
            index = root / "repeats.tsv"
            pins.write_text("a" * 64 + "  before.prefix\n")
            for paths in ([], ["before", "before"], ["after"], ["before", "after"]):
                index.write_text("".join(f"{p}.prefix\t1\t0\n" for p in paths))
                self.assertRaises(ValueError, check_pins.verify, "repeats", root, root)
