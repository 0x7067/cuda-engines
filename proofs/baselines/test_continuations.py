import unittest
from hashlib import sha256

from continuations import HERE, TRIALS, check_record, histories, width


class Continuations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = (HERE / "continuations.tokens").read_text()
        cls.runs = {name: [line.split(" ", 1)[1] for line in cls.data.splitlines()
                           if line.startswith(name + " ")] for name in TRIALS}
        cls.pins = "".join(f"{sha256(cls.join(rows).encode()).hexdigest()}  {name}/runs.txt\n"
                           for name, rows in cls.runs.items())

    @staticmethod
    def join(lines):
        return "\n".join(lines) + "\n"

    def test_prompt_binding(self):
        self.assertEqual(check_record(self.data, self.pins), 8966)
        changed = self.data.replace(" prompt ", " prompt 5 ", 1)
        for data, pins in ((changed, self.pins), (self.data, self.pins * 2),
                           (self.data[:-1], self.pins), ("other x\n" + self.data, self.pins)):
            self.assertRaises(ValueError, check_record, data, pins)

    def test_missing_duplicate_or_different_trajectory(self):
        for name, lines in self.runs.items():
            with self.subTest(name=name):
                stem, last = lines[-1].rsplit(" ", 1)
                for bad in (lines[:-1], lines + lines[:1], lines[1:],
                            [lines[0] + " -1"] + lines[1:],
                            [lines[0] + " " + str(width(name))] + lines[1:],
                            lines[:-1] + [stem], lines[:-1] + [stem + " " + str(int(last) ^ 1)]):
                    self.assertRaises(ValueError, histories, name, self.join(bad))

    def test_unbound_identical_runs_with_wrong_hash(self):
        changed = []
        for row in self.runs["unbound"]:
            trial, mode, first, rest = row.split(" ", 3)
            if trial == "code" and mode != "prompt":
                first = str(int(first) ^ 1)
            changed.append(f"{trial} {mode} {first} {rest}")
        with self.assertRaisesRegex(ValueError, "timed runs"):
            histories("unbound", self.join(changed))
