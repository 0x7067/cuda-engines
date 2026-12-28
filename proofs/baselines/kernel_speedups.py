"""Rebuild the kernel table from the eleven raw RTX 3090 captures."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re
import sys

from timing import qsa, require

HERE = Path(__file__).resolve().parent
ROOT = HERE / "speedups/kernels"


def fixed(x):
    return str(Decimal(x).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def middle(xs):
    ordered = sorted(xs)
    return Decimal(ordered[(len(xs)-1)//2] + ordered[len(xs)//2]) / 2


@dataclass(frozen=True)
class Case:
    kernel: str
    shape: str
    calls: int
    old: list[int]
    new: list[int]

    def interval(self):
        # One integer unit is the final decimal place of the printed us.
        # Strict bounds even when an extreme falls exactly on a thousandth.
        lo = ((2*min(self.old)-1)*1000-1) // (2*max(self.new)+1)
        hi = ((2*max(self.old)+1)*1000) // (2*min(self.new)-1) + 1
        return lo, hi

    def row(self):
        a, b = middle(self.old), middle(self.new)
        lo, hi = self.interval()
        status = "Faster" if lo >= 1000 else "Slower" if hi <= 1000 else "Overlap"
        return (f"| {self.kernel} | {self.shape} | {len(self.old)} × {self.calls} | "
                f"{fixed(a/10**6)} → {fixed(b/10**6)} | {fixed(a/b)}× | "
                f"({lo//1000}.{lo%1000:03d}, {hi//1000}.{hi%1000:03d}) | {status} |")


class Log:
    """Consume the records in driver order, including untimed controls."""

    def __init__(self, root, name):
        self.name = name
        self.lines = iter((root / name).read_text(encoding="ascii").splitlines())

    def expect(self, line):
        require(next(self.lines, None) == line, f"{self.name} expected {line!r}")

    def done(self):
        require(next(self.lines, None) is None, f"Trailing records in {self.name}")

    def trial(self, kernel, shape, prefix, calls, pairs=10, field="tuned", first=0, exact=False):
        ink = field in ("warp", "cached", "grouped")
        unit = "launches" if ink else "calls"
        end = " EXACT" if exact else ""
        runs = ([], [])
        for p in range(pairs):
            pair = p+1 if ink else p+first
            for order in (0, 1):
                mode = (p+first+order) % 2
                start = f"{prefix} pair={pair} order={order} {field}={mode} {unit}={calls} us="
                line = next(self.lines, "")
                match = re.fullmatch(re.escape(start) + r"((?:0|[1-9][0-9]*)\.[0-9]{6})" + end, line)
                require(match, f"{self.name} expected {start}, got {line!r}")
                time = int(match[1].replace(".", ""))
                require(time > 0, f"Nonpositive duration in {self.name}")
                runs[mode].append(time)
        return Case(kernel, shape, calls, *runs)


def radix(root, name):
    # Reuse the binary/radix benchmark validator for both controls and
    # medians. Only its five radix samples per shape enter this comparison.
    lines = (root / name).read_text(encoding="ascii").splitlines()
    for i, run in enumerate(qsa(lines)):
        timed = lines[11*i:11*i+10]
        yield run.label, [int(line.split("us=")[1].split()[0].replace(".", ""))
                          for line in timed if " radix=1 " in line]


def attn_res(log, field):
    log.expect("Inkling AttnRes T=2 H=513 raw FP32 and normalized BF16 EXACT")
    for t in (1, 8, 512):
        log.expect(f"Inkling AttnRes T={t} H=2304 raw FP32 and normalized BF16 EXACT")
        yield log.trial("Inkling AttnRes", f"T={t}", f"T={t}", 119, 6, field)
    log.done()


def cases(root=ROOT):
    log = Log(root, "inkling_route.txt")
    for t in (1, 8, 512):
        log.expect(f"Inkling route T={t} direct + graph IDs and FP32 weight bits EXACT")
        yield log.trial("Inkling router", f"T={t}", f"T={t}", 256, 6, "warp", exact=True)
    log.done()

    yield from attn_res(Log(root, "attn_res.txt"), "cached")

    log = Log(root, "gdn.txt")
    for n, warp, compact in ((1,0,0), (2,1,1), (5,1,1), (8,1,1), (4,0,1),
                             (5,0,1), (6,0,1), (2,0,0), (8,0,0)):
        shape = f"T={n}, {'warp' if warp else 'CTA'}, {'compact' if compact else 'state'}"
        prefix = f"gdn rows={n} old_warp={warp} compact={compact}"
        yield log.trial("Qwen3.8 GDN", shape, prefix, 48, first=1, exact=True)
    log.done()

    for file, stage in (("marlin_w4.txt", "pilot"), ("w4expanded.log", "final")):
        log = Log(root, file)
        log.expect("Marlin W4 inputs 1..8, 5 projections, split FP32 and final BF16, 11 fallbacks EXACT")
        for n in (1, 5, 8):
            yield log.trial(f"Qwen3.8 W4 {stage}", f"M={n}", f"marlin_w4 rows={n}", 256)
        log.done()

    log = Log(root, "marlin_w8.txt")
    for m, n in [(m, n) for m in (1, 5, 8) for n in (81920, 34816)] + [(1, 40960)]:
        yield log.trial("Qwen3.8 W8", f"M={m}, N={n}", f"marlin_w8 M={m} N={n} K=5120", 4)
    log.expect("W8 Marlin staging, tails and split fallback M=1..8 EXACT")
    log.done()

    log = Log(root, "qwen4_route.txt")
    for k in (1, 4, 8, 16, 31, 32, 33, 65, 256):
        log.expect(f"router k={k} rows=1024 eager + 2 changed-input graph replays IDs and FP32 weights EXACT")
    for n in (1, 8):
        yield log.trial("Qwen4 router", f"T={n}", f"router rows={n}", 128)
    log.done()

    log = Log(root, "gdn_m1.txt")
    for k, v in ((16,32), (1,1), (1,32), (2,6), (4,4)):
        log.expect(f"GDN M1 K={k} V={v} eager and 7 graph replays, FP32 state and BF16 output EXACT")
    for mode in ("sweep", "reuse"):
        yield log.trial("Qwen4 GDN", mode, f"gdn_m1 mode={mode}", 1200)
        log.expect(f"GDN M1 {mode} graph warm-up and final state and outputs EXACT")
    log.done()

    log = Log(root, "moe.txt")
    for n in (1, 2, 4, 8):
        for bits in (4, 8):
            log.expect(f"MoE shared W{bits} rows={n} frames=16 activation, gate and output bits EXACT")
            yield log.trial("Qwen4 MoE", f"T={n}, shared W{bits}", f"moe shared={bits} rows={n}", 16, 16)
    log.done()

    old, new = radix(root, "radix_before.txt"), radix(root, "radix_after.txt")
    for (shape, a), (other, b) in zip(old, new, strict=True):
        require(shape == other and len(a) == len(b) == 5, "Mismatched radix samples")
        yield Case("Qwen4 radix", shape.replace("QSA rows=", "T=").replace(" ctx=", ", C="),
                   50 if shape.startswith("QSA rows=1 ") else 5, a, b)


def table():
    return [case.row() for case in cases()]


if __name__ == "__main__":
    rows = table()
    if sys.argv[1:] == ["--check"]:
        doc = (HERE / "KERNEL_SPEEDUPS.md").read_text().splitlines()
        require([s for s in doc if s.startswith("| ") and " → " in s] == rows, "Stale kernel table")
    elif len(sys.argv) != 1:
        raise SystemExit("usage: kernel_speedups.py [--check]")
    print("\n".join(rows))
