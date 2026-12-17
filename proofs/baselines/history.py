"""Check the historical inventory and the three native target revision series.

Requires the actual Git objects. A named entry records source coverage,
without implying that every branch of the archived program was exercised.
"""

from collections import Counter
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TIP = "3b511d3788f88355f9fa635892a5fd30d93becf2"
IMPORTS = {"qwen": "7443958", "inkling": "88ecfba"}
UNITS = ("model.cu", "weights.cu", "kernels.cu")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def variants(engine):
    """The first two engines lived at the root before the monorepo import."""
    sources = [("", IMPORTS[engine])] if engine in IMPORTS else []
    for prefix, tip in sources + [(engine + "/", TIP)]:
        paths = [prefix + "src/" + unit for unit in UNITS]
        for revision in git("log", "--reverse", "--format=%H", tip, "--", *paths).splitlines():
            yield revision, paths


def identity(rev, paths):
    blobs = git("ls-tree", rev, "--", *paths).splitlines()
    if len(blobs) != len(paths):
        raise ValueError(f"Incomplete target at {rev}")
    return tuple(line.split()[2] for line in blobs)


def main():
    doc = (HERE.parent / "HISTORY.md").read_text()
    inventory = re.findall(r"^\| `([0-9a-f]{7})` \|", doc, re.MULTILINE)
    commits = git("rev-list", TIP).splitlines()
    if len(commits) != 80 or Counter(inventory) != Counter(h[:7] for h in commits):
        raise ValueError("Inventory does not match the archived history")
    print(f"Inventory includes all {len(commits)} revisions through {TIP[:7]}")
    entries = [line.split() for line in (HERE / "revisions.list").read_text().splitlines()]
    if Counter(e for e, _ in entries) != {"qwen": 16, "inkling": 17, "qwen4": 26}:
        raise ValueError("Incomplete or unexpected series")
    for engine in ("qwen", "inkling", "qwen4"):
        required = {identity(h, p) for h, p in variants(engine)}
        previous = None
        observed = set()
        for label, h in entries:
            if label != engine:
                continue
            if h not in commits or h == previous:
                raise ValueError(f"Unrecognized or repeated commit {h}")
            if previous:
                git("merge-base", "--is-ancestor", previous, h)
            prefix = engine + "/" if git("ls-tree", h, "--", engine + "/src") else ""
            observed.add(identity(h, [prefix + "src/" + unit for unit in UNITS]))
            previous = h
        if observed != required:
            raise ValueError(f"{engine} missing {len(required - observed)} versions, "
                             f"unexpected {len(observed - required)}")
        print(f"{engine} covers {len(required)} distinct versions of the three target units")


if __name__ == "__main__":
    main()
