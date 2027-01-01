"""Grade one generated answer in an isolated, disposable sandbox only."""
import ast
import copy
import itertools
import posixpath
import random
import re
import sys


def intervals(merge):
    rng = random.Random(442)
    for n in range(20):
        for _ in range(25):
            xs = [sorted(rng.choices(range(-20, 21), k=2)) for _ in range(n)]
            before = copy.deepcopy(xs)
            result = merge(xs)
            assert xs == before
            assert isinstance(result, list) and all(isinstance(x, list) and len(x) == 2 and x[0] <= x[1]
                                                    for x in result)
            assert all(a[1] < b[0] for a, b in zip(result, result[1:]))
            # The half-integers distinguish touching endpoints from adjacent integers.
            def covered(pairs):
                return {x for lo, hi in pairs for x in range(2*lo, 2*hi+1)}
            assert covered(xs) == covered(result)


def paths(norm):
    for parts in itertools.product(("", ".", "..", "x", "ab", "..."), repeat=5):
        path = "/".join(parts)
        assert norm(path) == posixpath.normpath(re.sub("/+", "/", path))


def roman(convert):
    valid = {}
    for i, digits in enumerate(itertools.product(
            ("", "M", "MM", "MMM"),
            ("", "C", "CC", "CCC", "CD", "D", "DC", "DCC", "DCCC", "CM"),
            ("", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC"),
            ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"))):
        if i:
            valid["".join(digits)] = i
    for s, n in valid.items():
        assert convert(s) == n
    for s in ["", "MMMM", "iv", " X", "IX ", "I\n", "A", "IIII", "XXXIXIX", "IXIX",
              *map("".join, itertools.product("IVXLCDM", repeat=3))]:
        if s in valid:
            continue
        try:
            convert(s)
        except ValueError:
            continue
        raise AssertionError(s)


if __name__ == "__main__":
    suite, name = {"intervals": (intervals, "merge"), "paths": (paths, "norm"),
                   "roman": (roman, "roman")}[sys.argv[1]]
    source = sys.stdin.read()
    if "```" in source:
        source, = re.findall(r"```(?:python|py)?\s*\n(.*?)```", source, re.S)
    if name in ("norm", "roman"):
        assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(ast.parse(source)))
    namespace = {}
    exec(source, namespace)
    suite(namespace[name])
    print("PASS")
