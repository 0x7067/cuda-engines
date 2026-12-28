"""Screen grouped Inkling reductions with the same bounds as KERNEL_SPEEDUPS.md."""

import argparse
from pathlib import Path
import subprocess

from kernel_speedups import Log, attn_res


def screen(path):
    rows = list(attn_res(Log(path.parent, path.name), "grouped"))
    for case in rows:
        print(case.row())
    # Never promote an overlapping shape on the strength of another one.
    return [case.shape for case in rows if case.interval()[0] >= 1000]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--binary", type=Path, help="Run and save a new capture before screening")
    args = parser.parse_args()
    if args.binary:
        run = subprocess.run([args.binary.resolve(), "--tune"], check=True, stdout=subprocess.PIPE)
        args.capture.write_bytes(run.stdout)
    shapes = screen(args.capture)
    print("Grouped wins:", ", ".join(shapes) or "none")
    raise SystemExit(0 if len(shapes) == 3 else 1)
