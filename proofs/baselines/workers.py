"""Audit paged Qwen4 replay, draft isolation and worker throughput observations."""

import argparse
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import re
from statistics import median

from timing import require

ROOT = Path(__file__).resolve().parent
PACKS = {"qwen4": "Qwen4 base", "unbound": "Unbound v1.4", "swift": "Swift", "dense": "Swift dense W8"}
OLD = {
    "unbound": ((3, 131, 31211557, 206256), (3, 132, 31326198, 206600)),
    "dense": ((4, 132, 31840779, 242365), (4, 132, 31843174, 242241)),
}
WIDTHS = (2, 4, 8)


def pages(name, text, before=False):
    lines = text.splitlines()
    def take(expected):
        require(lines and lines.pop(0) == expected, f"{name} missing or incorrect {expected}")

    def compare(impl, b, ref="serial"):
        label = f"{impl} B={b} vs static {ref}"
        if before and b > 1 and ref == "serial":
            ids, rows, cells, _ = OLD[name][b // 2 - 1]
            result = "DIFFERENT"
        else:
            ids = rows = cells = 0
            result = "EXACT"
        take(f"{label} rows=136 ID_drift={ids} BF16_drift_rows={rows} cells={cells}/33771520 {result}")

    take(f"Qwen4 K8V5 radix ctx=128 chunk=64 dense8={int(name == 'dense')} no draft, four forced histories")
    for b in (1, 2, 4):
        captures = 0 if b == 1 else 16 // b
        for impl in (("paged",) if b == 1 else ("static", "paged")):
            crossings = 8 if impl == "paged" else 0
            if before and b > 1:
                # The first disagreement also occurs without paging.
                label = f"{impl} B={b} vs static serial first"
                changed = OLD[name][b // 2 - 1][3]
                code = "4124 actual=4125" if name == "unbound" else "4103 actual=4107"
                take(f"{label} BF16 drift worker=0 leader=0 lane=0 step=0 pos=32 input=248069 "
                     f"token=0 reference={code} changed={changed}/248320")
                row = ("0 leader=0 lane=0 step=1 pos=33 input=727 reference=14733 actual=10562"
                       if name == "unbound" else
                       "1 leader=0 lane=1 step=1 pos=45 input=4754 reference=8656 actual=815")
                take(f"{label} ID drift worker={row}")
            take(f"{impl} B={b} batch_captures={captures} batch_replays={7*captures} page_crossings={crossings}")
            compare(impl, b)
        if b > 1:
            compare("paged", b, "batch")
    if before:
        if name == "dense":
            take("FAIL Snapshot size does not match logical K8V5 prefix at 37")
    else:
        take("PagedKvPool exhausted (need 3 blocks, have 0)")
        take("K8V5 fragmented snapshots, capacity failure, remap and four serial continuations EXACT")
        take("PagedKvPool exhausted (need 1 blocks, have 0)")
        take("K8V5 partial reservation, follower replacement and two retry rows EXACT")
    require(not lines, f"Trailing paged results for {name}")


def draft(text):
    lines = text.splitlines()
    require(len(lines) == 4, "Expected two static draft checks and a paged retry")
    for i, pos in enumerate((16, 2050)):
        require(lines[i] == f"mtp_state static P={pos} poison=A/B restored=1 depth=4 cells=993280 EXACT",
                "Draft scores or restore drifted")
    require(lines[2] == "PagedKvPool exhausted (need 2 blocks, have 1)", "Missing capacity rejection")
    m = re.fullmatch(r"mtp_state paged P=16,17 pressure=1 accepted=([1-5]) guards=2 depth=4 EXACT", lines[3])
    require(m, "Invalid paged verification or neighboring page drift")
    return int(m[1])


def batch(name, text):
    lines = text.splitlines()
    require(len(lines) == 39 and lines[0] == "Qwen4 paged K8V5 ctx=128 chunk=64 pool_tokens=1024 "
            f"dense8={int(name == 'dense')} no draft, forced histories", "Missing worker observations")
    for i, b in enumerate((8, *range(2, 9))):
        require(lines[i+1] == f"batch_parity B={b} batch={int(i > 0)} prefix={b} decode={32*b} "
                f"continuation={b} vocab=248320 EXACT", "Missing full row worker parity")
    trials = {}
    for i, b in enumerate(WIDTHS):
        times = [[], []]
        for j in range(10):
            pair, order = j // 2 + 1, j % 2
            batched = (pair + order) % 2
            m = re.fullmatch(rf"batch_decode B={b} steps=32 pair={pair} order={order} "
                             rf"batch={batched} ns=([1-9][0-9]*) EXACT", lines[9 + 10*i + j])
            require(m, "Missing timed parity or invalid worker order, shape or duration")
            times[batched].append(int(m[1]))
        trials[b] = times
    return trials


def report():
    rows, pins = [], []
    def read(file):
        raw = (ROOT / "workers" / file).read_bytes()
        pins.append(f"{sha256(raw).hexdigest()}  {file}")
        return raw.decode("ascii")
    for name in OLD:
        pages(name, read(f"{name}-before.txt"), True)
    require(read("mtp-before.txt") == "poison A/B P=16 k=0 token=0 BF16=403d/403a draft=220/220\n"
            "FAIL MTP proposal logits differ\n", "Missing stale-cache counterexample")
    require(read("dflash.txt") ==
            "worker_dflash B=2 ctx=128 chunk=64 graphs=3 rekeys=2 forced=16 sampled=4 "
            "depth=2 verified=3,3 post=8 bf16_rows=68 vocab=248320 rng_checks=8 "
            "ring_checks=6 ring_bytes=10813440 EXACT\n", "Missing DFlash worker parity")
    for name, label in PACKS.items():
        pages(name, read(f"{name}.txt"))
        for b, (serial, grouped) in batch(name, read(f"batch-{name}.txt")).items():
            a, z = median(serial), median(grouped)
            work = 32 * b * 10**9
            # Integer nanoseconds, conservative one-unit error per duration.
            lower = (1000 * (min(serial) - 1) - 1) // (max(grouped) + 1)
            ratio = round(Fraction(a * 1000, z))
            rows.append(f"| [{label}](workers/batch-{name}.txt) | {b} | {work/a:.2f} | {work/z:.2f} | "
                        f"{ratio/1000:.3f}× | >{lower/1000:.3f}× |")
    mtp = {name: draft(read(f"mtp-{name}.txt")) for name in ("unbound", "qwen4")}
    return """# Qwen4 workers, snapshots and proposal state

## Batched decode throughput

One RTX 3090, 300 W, CUDA 13.2. Each [trial](../../qwen4/tests/bench_batch_decode.cpp)
uses greedy target decode, radix selection, K8V5 pages of 16 tokens,
context 128, prefill chunk 64 and a shared pool of 1,024 tokens. The
four [fixed histories](panel.i32.txt) repeat at widths above four.
Each worker receives 32 fixed decode inputs. Both implementations must
match every greedy ID and the final BF16 score row. The five pairs per
width alternate the run order with warmed CUDA graphs. Timing includes
normal page allocations and returning the chosen IDs. Prefill, graph
capture and checks are outside the timer.

These rates give aggregate predictions per second across workers. The
control advances the same paged workers one by one. Speedup divides
median durations. The final column bounds all 25 serial/batched ratios
per row, allowing one nanosecond on each duration. These observations
do not measure HTTP throughput, speed relative to the old inexact kernel,
or latency for a single request.

| Weights | Workers | Serial | Batched | Speedup | All pairs |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(rows) + """

Before timing, each pack passed 1,462 comparisons of complete 248,320-score
BF16 rows against a standalone static worker. That is 34 positions
(prefix, 32 decode inputs, one serial continuation) at widths 2 through
8, plus eight paged workers running serially. Multiple comparisons use the
same predictions. The four packs use W4 experts. Base uses W4 PLE.
Unbound v1.4 and both Swift variants use W8 PLE. The dense W8 overlay
changes the attention and shared expert projections.

## Why the batch path changed

At `f714504`, the same fixed inputs at widths 2 and 4 changed 3 of
136 greedy IDs on [Unbound](workers/unbound-before.txt) and 4 of 136
on [dense Swift](workers/dense-before.txt) **at each width**. The static
and paged batches matched one another. The first differences after
batching were 14733 → 10562 and 8656 → 815, respectively. A single
paged worker matched a static worker. This isolates the drift to
batch arithmetic. Each row now uses the serial projection, router
and shared/routed expert reduction order.

The old Swift snapshot also failed the expected payload size at logical
position 37. Contiguous copies from a shared physical pool can read
another worker's pages. The [snapshot proof](../PagedSnapshot.lean) covers
the corrected gather and scatter for injective mappings, including a
partial final page and the scale tables. The serving path retains aligned
host prefixes when a shared pool is too small for all maximum contexts.
Idle workers in that case return their pages. A batch graph key includes
the allocation generation of each worker.

The [replay](../../qwen4/tests/test_paged_replay.cpp) checks 7 × 136
complete BF16 rows per pack against the indicated controls. It rotates
leaders and followers, crosses pages, restores a fragmented prefix at
different physical addresses, exercises an allocation failure, and
compares four continuations. It also exhausts the pool at the last
follower, reinitializes one worker at the same address and checks both
retry rows. All four passed with the same context and chunk settings,
a 512-token shared pool, and no draft.

[Base](workers/qwen4.txt) · [Unbound](workers/unbound.txt) · [Swift](workers/swift.txt) · [Swift dense W8](workers/dense.txt)

## DFlash and independent sampling

The [DFlash test](../../qwen4/tests/test_worker_dflash.cpp) reuses the same
two worker addresses with no drafter, one attached drafter, then two.
The workers share the Swift DFlash weights and 98,304-ID shortlist.
They have separate rings. The target is Swift with the dense overlay,
K8V5, chunk 64, context 128 and a 256-token pool. All three graph keys
were distinct. Each worker accepted both proposals and returned the
serial bonus ID. Swapping top-k between 20 and 300 after two sampled
decisions preserved the batch graph, per-request IDs and RNG states.
The [observations](workers/dflash.txt) cover 68 complete score rows,
eight RNG checks and six ring comparisons of 10,813,440 bytes each.
These calls exercise the model API directly. The HTTP server currently
batches only requests without active speculation.

## MTP proposal state

On the [old Unbound run](workers/mtp-before.txt), changing only stale
draft cache contents changed the BF16 score for ID 0 from 0x403d to
0x403a on the very first proposal, even though both chose 220. Target
prefill never wrote that MTP history. A correct verifier can hide the
fault by rejecting a bad draft.

The new [proposal policy](../DraftState.lean) starts a fresh layer-local
KV chain for each draft. It preserves absolute rotary positions and
keeps scratch apart from the committed hidden state. This intentionally
changes proposals. The [GPU test](../../qwen4/tests/test_mtp_state.cpp)
uses K8V5, radix, chunk 128, depth 4 and static capacity 2,064. It
compares different initial cache fillings and host restores at prompt
lengths 16 and 2,050, then checks restores at 16 and 17 in a four-page
pool. All six comparisons per pack matched at every draft step, covering
5,959,680 BF16 score pairs per pack.

""" + f"""After a deliberate capacity failure the retry emitted {mtp['unbound']}
target ID(s) on [Unbound](workers/mtp-unbound.txt) and {mtp['qwen4']} on
[base](workers/mtp-qwen4.txt), including the target correction or bonus.
Both matched serial decode and left two neighboring guard pages intact.
See the [timings](PERFORMANCE.md) for the effect on acceptance and speed.

The full-row and cache comparisons above run in the C++ probes. The
portable checks validate the emitted results and independently recompute
the timing bounds. They do not replay a GPU or establish general checkpoint
equivalence. These are the SHA-256 digests of the retained observations.

```
""" + "\n".join(pins) + "\n```\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Print the generated report")
    if parser.parse_args().report:
        print(report(), end="")
    else:
        require((ROOT / "WORKERS.md").read_text() == report(), "Stale worker evidence")
        print("Checked paged workers, draft isolation and 60 paired timings")
