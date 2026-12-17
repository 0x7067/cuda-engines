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

    # Include extreme finite words and both signs of the smallest
    # subnormal. A nonfinite challenger must invalidate the entire row.
    data = bytearray(struct.pack("<I", 0xff7fffff) * (2 * WIDTH))
    struct.pack_into("<III", data, 0, 0x80000001, 0x80000002, 0x80000001)
    struct.pack_into("<IIII", data, STRIDE, 0x80000000, 0, 1, 0x7f7ffffe)
    struct.pack_into("<I", data, len(data) - 4, 0x7f7fffff)
    path.write_bytes(data)
    check("Verified 2 full-vocabulary argmax decisions", success=True)
    for word in (0x7f800000, 0xff800000, 0x7f800001, 0xffc00000, 0xffffffff):
        struct.pack_into("<I", data, STRIDE - 4, word)
        path.write_bytes(data)
        check("Rejected tiny.first row 0")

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
    # An exact-byte contract cannot let a wrong second ID inherit a
    # successful check just because the content of the rows is identical.
    lines = index.read_text().splitlines()
    lines[1] = lines[1].replace("\t0", "\t1", 1)
    index.write_text("\n".join(lines) + "\n")
    with (root / "qwen/after.panel").open("r+b") as stream:
        stream.write(struct.pack("<ff", 1.0, 0.0))
    check("Different winners", "--candidate", "qwen", "bf16", "decode", "bytes")
    # Both modes require two prefixes each. A single-mode index must fail.
    index.write_text("missing\n" * 10)
    check("Wrong number of captures", "--candidate", "qwen4", "both", "prefill", "bytes")
    check("Missing or duplicate serial capture", "--serial-pair")

    # Even identical sparse traces must agree with the independent
    # greedy IDs and the sampled IDs and RNG in the certificate inputs.
    index = root
    for folder in ("sparse", "speedups", "unbound"):
        (root / folder).mkdir()
    zeros = ",".join(["0"] * 11)
    (root / "sparse/verifier.txt").write_text(
        f"pack=unbound sparse_verifier kv=k8v5 greedy={zeros} EXACT\n")
    (root / "speedups/boundary.tsv").write_text(
        f"unbound\tk8v5\t{zeros}\t0\t{zeros}\t0\n" + "unused\n" * 9)
    block = 11 * 2 * WIDTH + 52
    for name in ("before", "after"):
        with (root / f"unbound/{name}.bin").open("wb") as f:
            f.truncate(5 * block)
            f.seek(2 * 17)
            f.write(struct.pack("<H", 0x3f80))  # BF16 1.0 wins instead of zero.
    check("Wrong sparse winner unbound k8v5 row 0", "--boundary")
    for name in ("before", "after"):
        with (root / f"unbound/{name}.bin").open("r+b") as f:
            f.seek(block - 1)
            f.write(b"\x80")  # High bit of the 64-bit RNG.
        check("changed sparse trace" if name == "before" else "Sparse IDs or RNG drift",
              "--boundary")
    print("Verified streamed rows, file length, ties, nonfinite rejection, byte parity and sparse traces")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        exercise(sys.argv[1], Path(directory))
