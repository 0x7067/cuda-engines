"""Run the compiled Lean score reader on intact and damaged captures."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile

WIDTH = 248320
STRIDE = 4 * WIDTH


def exercise(binary, root):
    index = root / "rows.tsv"

    def check(message, *args, success=False):
        result = subprocess.run([binary, root, index, *args], text=True, capture_output=True)
        output = result.stdout + result.stderr
        if (result.returncode == 0) != success or message not in output:
            raise RuntimeError(f"Expected {message!r}, got {result.returncode} {output!r}")

    # The second winner is the last word of the file. All first-row
    # scores tie, including a negative zero in the last lane.
    path = root / "tiny.first"
    index.write_text(f"{path.name}\t{WIDTH}\t0\t{WIDTH - 1}\n")
    data = bytearray(2 * STRIDE)
    struct.pack_into("<f", data, STRIDE - 4, -0.0)
    struct.pack_into("<f", data, len(data) - 4, 1.0)
    path.write_bytes(data)
    check("Verified 2 full-vocabulary argmax decisions", success=True)
    for broken in [data[:-1], data + b"\x00"]:
        path.write_bytes(broken)
        check("Wrong size")
    for number in [0.0, float("inf"), float("nan")]:
        path.write_bytes(data[:-4] + struct.pack("<f", number))
        check("Rejected tiny.first row 1")

    # Sparse files allow this test to use a production shape without
    # writing a complete score matrix. Compare +0 and -0 in a losing
    # lane of the first row. Checking just the winners would miss it.
    (root / "qwen").mkdir()
    with index.open("w") as out:
        for side in ("before", "after"):
            name = f"qwen/{side}.panel"
            out.write(f"{name}\t{WIDTH}" + "\t0" * 128 + "\n")
            with (root / name).open("wb") as f:
                f.truncate(128 * STRIDE)
                f.write(struct.pack("<ff", 1.0, -0.0 if side == "after" else 0.0))
    check("Different bytes in qwen/before.panel and qwen/after.panel row 0",
          "--candidate", "qwen", "bf16", "decode", "bytes")
    print("Verified streamed rows, file length, ties, nonfinite rejection and byte parity")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        exercise(sys.argv[1], Path(directory))
