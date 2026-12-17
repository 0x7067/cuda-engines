"""Check report directions offline. Top-1 counts alone are symmetric."""

import unittest

from controls import HERE, MODELS
from greedy import TOKENS
from results import pairs
import swift_history as swift


def comparisons(is_swift):
    # Follow each recorder's iteration order, including the direction of KL and PPL.
    if is_swift:
        for mode in swift.MODES:
            for group in ("trace", "panel"):
                for a, b in swift.PAIRS:
                    yield mode, swift.BUILDS[a], swift.BUILDS[b], group
    else:
        for pack in MODELS:
            for ref, candidate in pairs(pack):
                for group in (("panel",) if pack == "inkling" else ("trace", "panel")):
                    yield pack, ref, candidate, group


def table(text, header):
    rows = [s.strip() for s in text.splitlines() if s.strip().startswith("|")]
    if len(rows) < 3 or rows[0] != header or not rows[1].startswith("|---"):
        raise ValueError("Unexpected comparison columns")
    for line in rows[2:]:
        if not line.endswith("|") or line.count("|") != header.count("|"):
            raise ValueError("Malformed comparison row")
        yield tuple(s.strip() for s in line[1:-1].split("|"))


def score_counts(hits, identical, size):
    # A byte-identical row must make the same choice, including on ties.
    top, same = (int(field.partition("/")[0]) for field in (hits, identical))
    if (hits != f"{top}/{size}" or identical != f"{same}/{size}" or not 0 <= same <= top <= size):
        raise ValueError("Impossible score counts")


def check_directions(text, is_swift):
    label = "Cache" if is_swift else "Pack"
    header = f"| {label} | Reference | Candidate | Input | Top-1 | Identical rows | KL | PPL ratio |"
    for row, expected in zip(table(text, header), comparisons(is_swift), strict=True):
        if row[:4] != expected:
            raise ValueError(f"Expected comparison {expected}, got {row[:4]}")
        score_counts(row[4], row[5], 127 if expected[-1] == "trace" else 128)


def check_greedy(text):
    header = ("| Pack | CPU control | Prompt | Common prefix | CPU / CUDA at first difference | "
              "Top-1 on CUDA history | Identical score rows |")
    for row in table(text, header):
        score_counts(row[-2], row[-1], TOKENS)


class ReportPairs(unittest.TestCase):
    def test_directed_comparisons(self):
        for name, is_swift in (("COMPARISONS.md", False), ("SWIFT-HISTORY.md", True)):
            with self.subTest(name=name):
                text = (HERE / name).read_text()
                check_directions(text, is_swift)
                label, a, b, _ = next(comparisons(is_swift))
                for original, changed in (
                    (f"| {a} | {b} |", f"| {b} | {a} |"),
                    ("| Reference | Candidate |", "| Candidate | Reference |"),
                    ("| trace |", "| panel |"),
                    ("/127 |", "/128 |"),
                ):
                    self.assertIn(original, text)
                    self.assertRaises(ValueError, check_directions, text.replace(original, changed, 1), is_swift)
                first_row = next(line for line in text.splitlines() if line.startswith(f"| {label} |"))
                for edited in (text.replace(first_row, "", 1), text + first_row + "\n"):
                    self.assertRaises(ValueError, check_directions, edited, is_swift)

    def test_identical_rows_cannot_exceed_matching_winners(self):
        for name, check, args in (
            ("COMPARISONS.md", check_directions, (False,)),
            ("SWIFT-HISTORY.md", check_directions, (True,)),
            ("GREEDY.md", check_greedy, ()),
        ):
            with self.subTest(name=name):
                text = (HERE / name).read_text()
                check(text, *args)
                # Claim every row is identical in a comparison with a known top-1 mismatch.
                top = 6 if name == "GREEDY.md" else 5
                for line in text.splitlines():
                    if not line.startswith("| ") or line.startswith(("| Cache |", "| Pack |")):
                        continue
                    cells = line.split("|")
                    hits, size = map(int, cells[top].split("/"))
                    if hits < size:
                        cells[top + 1] = f" {size}/{size} "
                        break
                else:
                    self.fail("Missing a comparison with mismatched winners")
                with self.assertRaisesRegex(ValueError, "Impossible score counts"):
                    check(text.replace(line, "|".join(cells), 1), *args)


if __name__ == "__main__":
    unittest.main()
