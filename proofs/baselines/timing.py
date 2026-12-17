"""Recompute paired decode rates and kernel/encoder times from captured observations."""

import argparse
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from itertools import product
from math import isfinite
from pathlib import Path
import re
from statistics import harmonic_mean, median

HERE = Path(__file__).resolve().parent / "timings"


def require(test, msg):
    if not test:
        raise ValueError(msg)


def positive(value):
    n = float(value)
    require(isfinite(n) and n > 0, f"Invalid measurement {value}")
    return n


def parse(pattern, line):
    match = re.fullmatch(pattern, line.strip())
    require(match is not None, f"Invalid observation {line}")
    return match.groups()


def put(data, key, value):
    require(key not in data, f"Duplicate observation {key}")
    data[key] = value


def complete(data, keys):
    delta = set(data) ^ set(keys)
    require(not delta, f"Missing or unexpected observations {delta}")


@dataclass
class Rate:
    label: str
    before: float
    after: float
    unit: str = "tok/s"

    @property
    def speedup(self):
        return self.after / self.before if self.unit == "tok/s" else self.before / self.after


@cache
def swift_totals():
    # Match DraftSchedule(2) in qwen4/src/generation.hpp. The first of
    # the 192 IDs comes from prefill. Take all feasible histories of
    # 1, 2 or 3 IDs per verification, skipping pauses in one step.
    # One initial credit per request, capped at four after verification.
    states = {(191, 1, 0)}
    finals = {}
    steps = 0
    while states:
        steps += 1
        following = set()
        for remaining, credit, emitted in states:
            for n in (1, 2, 3):
                balance = min(4, credit + n - 2)
                left = remaining - n
                if balance <= -2:
                    balance, left = 0, left - 24
                if left < 3:  # any remaining 1–2 tokens run serially
                    finals.setdefault(steps, set()).add(emitted + n)
                else:
                    following.add((left, balance, emitted + n))
        states = following
    return finals


def swift(lines):
    base, suffix, dflash = {}, {}, {}
    names = ("chat", "code", "math", "pt", "json", "count")
    modes = ("greedy", "sampled")
    used = set()
    for line in lines:
        if "suffix" in line:
            prompt, mode, rate, verifies = parse(
                r"(\w+)\s+(\w+)\s+suffix EXACT\s+(\S+) tok/s\s+(\d+) verifies", line)
            # SuffixMatcher needs five IDs left. A second verification
            # follows at least three emissions or an eight-token cooldown.
            require(int(verifies) <= 1 + (191 - 5) // 3, "Invalid suffix count")
            if int(verifies):
                used.add(mode)
            put(suffix, (mode, prompt), positive(rate))
        else:
            prompt, mode, orig, rate, steps, amount = parse(
                r"(\w+)\s+(\w+)\s+192 IDs \+ RNG EXACT\s+target\s+(\S+)\s+DFlash\s+"
                r"(\S+) tok/s\s+(\d+) steps (\d+\.\d{2}) tok/verify", line)
            count = int(steps)
            hundredths = int(amount.replace(".", ""))
            # Allow a half-unit either way in the printed %.2f average.
            require(any(2 * abs(100 * n - hundredths * count) <= count
                        for n in swift_totals().get(count, ())), "Infeasible draft count")
            put(base, (mode, prompt), positive(orig))
            put(dflash, (mode, prompt), positive(rate))
    for data in (base, suffix, dflash):
        complete(data, product(modes, names))
    require(used == set(modes), "Missing suffix verification in a Swift mode")
    for mode in modes:
        def rate(data):
            return harmonic_mean(data[mode, name] for name in names)
        for label, trial in (("DFlash", dflash), ("suffix", suffix)):
            yield Rate(f"Swift {mode} {label}", rate(base), rate(trial))


def mtp(lines, label):
    rates, ids = {}, {}
    prompts = ("chat", "code", "math")
    for line in lines:
        prompt, depth, elapsed, rate, step, digest = parse(
            r"MTP\s+(\w+)\s+depth=([0-4]) : 128 tok in\s+(\d+\.\d{2})s \(\s*(\d+\.\d) tok/s, "
            r"(\d+\.\d{2}) tok/step\) parity=EXACT hash=([0-9a-f]{16})", line)
        require(ids.setdefault(prompt, digest) == digest, f"Different IDs for {prompt}")
        # main.cpp prints seconds to hundredths and tok/s to tenths.
        # Their half-unit intervals must admit a product of 128 IDs.
        s, r, avg = (int(value.replace(".", "")) for value in (elapsed, rate, step))
        require(s > 0 and r > 0 and (2*s-1)*(2*r-1) <= 128*200*20 <= (2*s+1)*(2*r+1),
                "Inconsistent rounded rate and elapsed time")
        # The first ID comes from prefill. Each subsequent call adds
        # 1..depth+1 IDs, but the printed mean divides all 128 by calls.
        width = int(depth) + 1
        require(any(2 * abs(12800 - avg * calls) <= calls
                    for calls in range((127 + width - 1) // width, 128)), "Invalid MTP step")
        put(rates, (prompt, int(depth)), positive(rate))
    complete(rates, product(prompts, range(5)))
    def rate(depth):
        return harmonic_mean(rates[p, depth] for p in prompts)
    for depth in range(1, 5):
        yield Rate(f"{label} MTP{depth}", rate(0), rate(depth))


def unbound(lines):
    return mtp(lines, "Unbound")


def qwen4(lines):
    return mtp(lines, "Qwen4 base")


def inkling(lines):
    times, decoded = {}, {}
    prompts = {"python": (64, "length"), "portuguese": (64, "length"), "arithmetic": (39, "stop")}
    for line in lines:
        p, count, length, hits, tries, reason, finish, pair, old, new = parse(
            r"(\w+) EXACT greedy=(\d+) DSpark=(\d+) accepted=(\d+)/(\d+) "
            r"finish=(\w+)/(\w+) pair=(\d+) plain_ms=(\S+) spec_ms=(\S+)", line)
        require(reason == finish and count == length and prompts.get(p) == (int(count), reason),
                "Different Inkling count or finish")
        n = decoded[p] = int(count) - 1
        # Each DSpark call proposes seven and emits the accepted prefix
        # plus one ID, unless interrupted on an accepted token. The
        # repetition guard can inject markers only after 48 outputs.
        hits, tries = int(hits), int(tries)
        calls, remainder = divmod(tries, 7)
        require(not remainder and 0 < calls <= n and hits <= min(n, tries)
                and min(n, 48 - 1) <= hits + calls <= n + 1, "Invalid acceptance")
        put(times, (p, int(pair)), (positive(old), positive(new)))
    complete(times, product(prompts, range(1, 6)))
    def median_rate(mode, group):
        return median(1000 * sum(decoded[p] for p in group) /
                      sum(times[p, i][mode] for p in group) for i in range(1, 6))
    for label, group in [("all", prompts)] + [(p, [p]) for p in prompts]:
        yield Rate(f"Inkling DSpark {label}", median_rate(0, group), median_rate(1, group))


def keys(lines):
    require(len(lines) in (4, 84) and lines[0].endswith("all BF16 encodings and 16-bit offsets EXACT") and
            lines[-1].endswith("ragged, ties and nonfinite EXACT"), "Missing key parity")
    observations = iter(lines[1:-1])
    for size in (98304, 248320):
        values = ([], [])
        if len(lines) == 84:
            for pair in range(1, 21):
                for order in (0, 1):
                    variant = (pair + order) % 2
                    us, = parse(rf"key_sample vocab={size} round={pair} order={order} integer={variant} "
                                r"calls=500 us=(\d+\.\d{6}) EXACT", next(observations))
                    values[variant].append(positive(us))
        line = next(observations)
        old, new = parse(rf"vocab={size} median us reference=(\S+) integer=(\S+)", line)
        times = positive(old), positive(new)
        if values[0]:
            for x, t in zip(values, times):
                require(abs(median(x) - t) <= 0.00050051, "Incorrect key median")
            times = median(values[0]), median(values[1])
        yield Rate(f"Qwen4 draft {size}", *times, "us")


def qsa(lines):
    # bench_qsa_select.cu omits warm-up pair zero and starts with radix.
    workloads = list(product((1, 512), (2563, 4096, 16384, 65536, 262144)))
    require(len(lines) == 11 * len(workloads), "Incomplete QSA capture")
    for i, (rows, ctx) in enumerate(workloads):
        calls = 50 if rows == 1 else 5
        group = lines[11*i:11*(i+1)]
        runs = ([], [])
        for j, line in enumerate(group[:10]):
            pair, order = j//2 + 1, j%2
            mode = (pair + order) % 2
            us, = parse(rf"qsa rows={rows} ctx={ctx} pair={pair} order={order} radix={mode} "
                        rf"calls={calls} us=([0-9]+\.[0-9]{{6}}) EXACT", line)
            elapsed = Decimal(us)
            require(isfinite(elapsed) and elapsed > 0, "Invalid QSA duration")
            runs[mode].append(elapsed)
        reported = parse(rf"rows={rows} ctx={ctx} median us "
                         r"binary=([0-9]+\.[0-9]{6}) radix=([0-9]+\.[0-9]{6}) CPU exact", group[10])
        # For five samples the median is one printed observation, even
        # when two distinct CUDA event readings round to the same decimal.
        times = tuple(map(median, runs))
        require(times == tuple(map(Decimal, reported)), "Incorrect QSA median")
        yield Rate(f"QSA rows={rows} ctx={ctx}", *map(positive, times), "us")


def qsa_trials(lines):
    require(len(lines) == 24, "Expected two long QSA prompts")
    for n, start in ((4096, 0), (16384, 12)):
        reference = None
        for variant in range(2):
            header = f"qsa_ids radix={variant} "
            line = lines[start + variant]
            require(line.startswith(header), "Wrong score capture")
            ids = line[len(header):].split(" ")
            require(len(ids) == 65 and all(t.isascii() and t.isdecimal() and
                    0 <= int(t) < 248320 and int(t) not in (248044, 248046) for t in ids),
                    "Short, invalid or stopped QSA decode")
            require(reference in (None, ids), "QSA greedy drift")
            reference = ids
        durations = [[], []]
        for j in range(10):
            pair = j // 2 + 1
            order = j % 2
            variant = (pair + order) % 2
            ns, = parse(rf"qsa_decode prefix={n} steps=64 pair={pair} order={order} "
                        rf"radix={variant} ns=([1-9][0-9]*) EXACT", lines[start + 2 + j])
            durations[variant].append(int(ns))
        yield n, reference, durations


def qsa_decode(lines):
    for n, _, durations in qsa_trials(lines):
        yield Rate(f"Unbound radix QSA decode after {n} tokens",
                   *(64e9 / median(times) for times in durations))


def paired(lines):
    require(len(lines) == 22, "Missing paired timing")
    for i, threads in enumerate((128, 256)):
        part = lines[i*11:i*11+11]
        n = 2 * threads * 257 * 8
        require(part[0] == f"Paired sums vs separate, {threads} threads, {n} component results EXACT",
                "Wrong reduction dimensions")
        samples = [[], []]
        for j, token in enumerate(part[1:]):
            mode = (j // 2 + j % 2) % 2
            us, = parse(rf"threads={threads} pair={j//2+1} order={j%2} fused={mode} "
                        r"launches=256 us=(\d+\.\d{6}) EXACT", token)
            samples[mode].append(positive(us))
        yield Rate(f"Paired block sums {threads}", median(samples[0]), median(samples[1]), "us")


def vision(lines):
    # Each probe includes one warm-up, followed by five synchronous encodes.
    # "repeat EXACT" checks repeatability within a build. Only the comparison
    # of the two embeddings below checks parity between builds.
    shapes = {"qwen": (64, 5120), "qwen4": (64, 2048), "inkling": (256, 2304)}
    require(len(lines) == 14 * len(shapes), "Wrong vision sample count")
    for i, (name, (rows, width)) in enumerate(shapes.items()):
        group = lines[14*i:14*(i+1)]
        runs = [[], []]
        for j, line in enumerate(group[:10]):
            mode = (j // 2 + j % 2) % 2
            times, = parse(
                rf"{name} pair={j//2+1} order={j%2} mode={mode} {rows} x {width} "
                r"repeat EXACT ns((?: \d+){5})", line)
            runs[mode].append(median(positive(t) for t in times.split()))
        old, new, ratio = map(positive, parse(
            rf"{name} (\S+) -> (\S+) ms speedup=(\S+)x", group[10]))
        require([old, new] == [median(run) / 1e6 for run in runs] and
                abs(ratio - old/new) < .000051, "Wrong vision timing")
        stats = r"min_cos=(\S+) mean_cos=(\S+) RMSE=(\S+)"
        exact, *comparison = parse(rf"{name} before -> after identical=(True|False) " + stats,
                                   group[11])
        before, after = (parse(rf"{name} source -> {tag} " + stats, line)
                         for tag, line in zip(("before", "after"), group[12:]))
        for row in (comparison, before, after):
            minimum, mean, rmse = map(float, row)
            require(-1 <= minimum <= mean <= 1 and isfinite(rmse) and rmse >= 0,
                    "Invalid vision comparison")
        if exact == "True":
            require(list(map(float, comparison)) == [1., 1., 0.] and before == after,
                    "Inconsistent embedding parity")
        suffix = "exact" if exact == "True" else "changed"
        yield Rate(f"{name} vision {suffix}", old, new, "ms")


def qwen_summary(lines):
    count, accepted, proposed = parse(
        r"(?:Pi|Qwen) greedy EXACT, 4 prompts x 5 pairs, (\d+) decode tokens per run, "
        r"MTP accepted (\d+)/(\d+)", lines[0])
    n = int(count)
    # Each prompt's first ID comes from prefill and is outside the timer.
    require(n == 4 * (64 - 1), "Invalid token count")
    # At these short lengths all MTP-4 calls propose four tokens.
    # Each of the 20 prompts can end on an accepted draft, skipping
    # the final bonus. No suffix matcher or reasoning budget is active.
    accepted, proposed = int(accepted), int(proposed)
    calls, remainder = divmod(proposed, 4)
    requests, transitions = 5 * 4, 5 * n
    # A verification cannot share its five output slots across requests.
    min_calls = requests * ((63 + 4) // 5)
    require(not remainder and min_calls <= calls <= transitions and 0 < accepted <= proposed
            and transitions <= accepted + calls <= transitions + requests, "Invalid MTP acceptance")
    before, after, speedup = map(positive, parse(
        r"median tokens/s plain (\S+) MTP4 (\S+) ratio (\S+)", lines[1]))
    require(abs(after / before - speedup) < .001, "Wrong ratio")
    return n, before, after


def qwen(lines, name):
    count = 2 if name == "pi-first" else 12
    require(len(lines) == count, "Incomplete Qwen measurements")
    n, before, after = qwen_summary(lines[-2:])
    if count == 12:
        rates = {}
        for line in lines[:-2]:
            i, order, depth, tokens, duration = parse(
                r"Qwen pair=([1-5]) order=([01]) mtp=([04]) tokens=(\d+) ms=(\S+) EXACT", line)
            require((int(i) % 2 ^ int(order)) * 4 == int(depth) and int(tokens) == n,
                    "Unexpected run order or token count")
            put(rates, (int(i), int(depth)), 1000 * n / positive(duration))
        complete(rates, product(range(1, 6), (0, 4)))
        for depth, rate in ((0, before), (4, after)):
            observed = median(rates[i, depth] for i in range(1, 6))
            require(abs(observed - rate) < .00501, "Incorrect median")
    yield Rate(name.capitalize() + " MTP4", before, after)


def read(name, path):
    lines = path.read_text().splitlines()
    if name in ("pi-first", "pi", "terminal", "cyber"):
        return list(qwen(lines, name))
    return list(READERS[name](lines))


READERS = {"keys": keys, "qsa": qsa, "qsa-decode": qsa_decode, "paired": paired, "swift": swift, "unbound": unbound,
           "inkling": inkling, "vision": vision, "qwen4": qwen4}
NAMES = (*READERS, "pi-first", "pi", "terminal", "cyber")


RECHECK = ("keys", "qsa", "swift", "unbound", "inkling", "pi", "terminal", "cyber")


def measurements():
    for group, prefix in ((NAMES, ""), (RECHECK, "recheck/"), (("inkling", "unbound"), "final/")):
        for name in group:
            filename = f"{prefix}{name}.txt"
            for result in read(name, HERE / filename):
                yield filename, result


def report():
    lines = ["""# Speed and parity on one RTX 3090

All ratios below are candidate speed divided by reference speed for
the same work. Values below one are slowdowns. Times for the kernel
and image tests are in microseconds and milliseconds respectively.
The other measurements are tokens per second. The device ran at a
300 W power limit with CUDA 13.2. Click the name for the observations.

| Test | Unit | Reference | Candidate | Ratio |
|---|---|---:|---:|---:|
"""]
    qsa_ratios = []
    for filename, row in measurements():
        if filename == "recheck/qsa.txt":
            qsa_ratios.append(row.speedup)
        if filename in ("unbound.txt", "recheck/unbound.txt"):
            label = row.label + (" (old draft, repeat)" if "/" in filename else " (old draft)")
        else:
            label = row.label + (f" ({Path(filename).parent})" if "/" in filename else "")
        lines.append(f"| [{label}](timings/{filename}) | {row.unit} | {row.before:.3f} | "
                     f"{row.after:.3f} | {row.speedup:.3f}× |\n")
    lines.append(f"""
See the separately checked [worker throughput](WORKERS.md) and the
[fast verifier](FAST-VERIFY.md), which changes four greedy continuations.

## Qwen4 QSA selection

After the rank synchronization fix, radix selection reduced median time in {sum(x > 1 for x in qsa_ratios)} of {len(qsa_ratios)} workloads.
The ratios of binary to radix median time ranged from {min(qsa_ratios):.3f}× to {max(qsa_ratios):.3f}×.
These are selector times on synthetic scores. They exclude model execution.

The [benchmark](../../qwen4/tests/bench_qsa_select.cu) alternates which
selector runs first for five pairs after warm-up. Each CUDA event sample
times 50 launches for one row or five launches for 512 rows. The table
gives microseconds per launch. `ctx` is the final row's context length.
After each sample, both the counts and ordered token IDs must match CPU
partial sort, including ties and the incomplete four-token block.
[Lean](CheckDurations.lean) checks the rounded median ratio and a lower
bound on all 25 binary and radix time comparisons for each workload.

The [full-model benchmark](../../qwen4/tests/bench_qsa_decode.cpp) runs
Unbound v1.4 W4 with PLE W8, K8V5, chunk 512, one sequence and no draft.
Each prompt uses a capacity of its length plus 64. The two selectors
must independently produce the same prefill snapshot, all 65 predicted
tokens and every score byte. They use separate warm CUDA graphs. Each
timed sample starts from the same restored snapshot and covers all 64
greedy decode calls through the last ID transfer. Timing excludes prompt
processing, restoration and score capture. Five pairs alternate order.
These rates measure full decode on two CSV programming prompts, with
binary as the reference. See also [attention under rollback](SPARSE.md).
""")
    lines.append("""
## What the comparison establishes

- **Draft keys.** The Qwen4 DFlash integer key replaces the BF16 widening
  path. Lean proves the key equality and the device test covers all
  encodings and offsets. These are kernel medians for two vocabulary sizes.
  The repeat includes the individual times from 20 alternating pairs of
  500 calls after warm-up. It checks the 32 IDs and scores for both rows
  after each timing and reconstructs the median from the two central values.
- **Paired block sums.** Each test uses 257 blocks, eight iterations
  per block and five alternating pairs of 256 launches. Every component
  matched the two separate sums. See [full-model effects](PAIRED.md).
- **Swift.** Mixed W4/W8, K8V5 cache, context 262144. Six prompts per
  mode, each with 192 generated IDs and 191 timed transitions. The harmonic mean of
  reported rates compares target-only with DFlash 2 or suffix lookup.
  The check requires exact ID sequences and final RNG for the measured
  greedy and sampled runs. The sampled check uses temperature 1 and
  seed 42. The context setting gives the capacity. We check that the
  DFlash verification count and reported mean are possible under the
  two-proposal schedule. Both suffix modes must verify at least once
  across the six prompts.
- **Unbound v1.4 and Qwen4 base.** W4 with PLE W8 and W4 respectively,
  K8V5 cache, radix QSA, context 8192, prefill chunk 512.
  Three greedy prompts with 128 generated tokens each. Harmonic means
  compare each MTP depth with zero. The two old Unbound sweeps used
  incomplete proposal history. Use the final sweep and the base run for
  the [corrected proposal policy](WORKERS.md). Lean checks the sequence
  hashes against the [emitted IDs](continuations.tokens) for every run.
  The benchmark times 127 transitions after prefill and divides 128 by
  that duration. The common factor cancels in the speedup ratio.
- **Inkling Unbound v3.** WHT4 global and BF16 sliding-window cache,
  context 4096. Median of five repeats with greedy DSpark and serial
  decoding. Each repeat includes Python, Portuguese and arithmetic.
  Every emitted ID and finish reason must match. The total rate divides
  the number of post-prefill transitions by the sum of decode times
  in each repetition. The timer includes selection of the first token.
  Arithmetic stops after 39 IDs.
- **Vision.** Five alternating pairs, five encodes after warm-up per
  sample. Report the median of the five per-sample medians. Labels
  distinguish exact embeddings from changed embeddings compared to the
  previous CUDA encoder. See [upstream comparisons](VISION.md) for
  the separate accuracy checks, including failures.
- **Qwen3.8.** Pi, Terminal and Cyber v3 each compare greedy MTP-4 to
  MTP-0 on the same W4/W8 pack, BF16 KV, context 4096, no prefix reuse
  or suffix speculation. Four prompts of 64 tokens, five alternating
  pairs after warm-up. All 256 IDs per run must match. Decode rates
  count 252 tokens per run after the first token for each prompt.
  Pi-first retains the summary of an earlier independent run.
- **Rechecks.** Each compares draft versus serial on the same build.
  The [two orders](PAIRED.md) isolate the paired reduction change itself.

[Lean](CheckTime.lean) checks strict bounds over all 25 combinations
of the five Qwen3.8 runs per side with timing records. It also checks
[aggregate rates](CheckRates.lean) and [duration inequalities](CheckDurations.lean).
[Python](timing.py) independently validates the measurement formats,
recomputes the summaries and regenerates this table. Each result is
specific to this host and workload. Clock precision bounds do not account
for run-to-run variability or guarantee future performance.
""")
    return "".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=NAMES)
    parser.add_argument("--report", action="store_true", help="Print the complete Markdown evidence table")
    parser.add_argument("--check-report", action="store_true", help="Check every reported measurement")
    parser.add_argument("--data", type=Path, help="Fresh sample file in the same format")
    parser.add_argument("--require-speedup", metavar="LABEL",
                        help="Fail unless this exact comparison improved")
    args = parser.parse_args()
    if args.report or args.check_report:
        if args.data or args.suite or args.require_speedup or (args.report and args.check_report):
            parser.error("Use one report option by itself")
        table = report()
        if args.report:
            print(table, end="")
        else:
            require((HERE.parent / "PERFORMANCE.md").read_text() == table, "Stale performance report")
            print("Checked performance table including the final Qwen3.8 and Inkling runs")
        raise SystemExit(0)
    if args.data and not args.suite:
        parser.error("--data requires --suite")
    results = {}
    for suite in ([args.suite] if args.suite else NAMES):
        for row in read(suite, args.data or HERE / f"{suite}.txt"):
            put(results, row.label, row)
            print(f"{row.label:28} {row.before:7.3f} -> {row.after:7.3f} {row.unit:5} {row.speedup:.3f}x")
    if args.require_speedup is not None:
        if args.require_speedup not in results:
            parser.error("No comparison with the requested label")
        if results[args.require_speedup].speedup <= 1:
            parser.error("The candidate did not improve this comparison")
