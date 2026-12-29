"""Compare serial and speculative NCX on one resident model without prefix reuse."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def receive(proc):
    line = proc.stdout.readline()
    if not line or line.startswith("ERR"):
        raise RuntimeError(line.strip() or "NCX stopped before completing the request")
    return line.split()


def generate(proc, prompt, serial, temperature, count, tag=None):
    ids = ",".join(map(str, prompt["ids"]))
    rid = "" if tag is None else f"rid={tag} "
    print(f"GEN {count} {rid}serial={int(serial)} temp={temperature} seed=4242 {ids}",
          file=proc.stdin, flush=True)
    tokens = []
    while True:
        fields = receive(proc)
        if tag is not None and fields.pop(1) != str(tag):
            raise ValueError("wrong reference stream")
        if fields[0] == "T":
            tokens.append(int(fields[1]))
        if fields[0] == "DONE":
            _, made, size, pp, tg, finish, accepted, drafted, reused, *_ = fields
            if (len(tokens) != int(made) or not 0 < len(tokens) <= count or
                    len(prompt["ids"]) != int(size) or int(reused) or
                    finish not in ("stop", "length") or (serial and int(drafted))):
                raise RuntimeError(f"unexpected NCX result {fields}")
            return tokens, float(pp), float(tg), int(accepted), int(drafted)


def compare(proc, prompts, temperature):
    totals = {mode: [0, 0., 0., 0, 0] for mode in "AB"}
    for index, prompt in enumerate(prompts):
        reference = None
        for mode in ("ABBABAAB" if index % 2 == 0 else "BAABABBA"):
            tokens, pp, tg, accepted, drafted = generate(proc, prompt, mode == "A", temperature, 128)
            if reference is None:
                reference = tokens
            elif tokens != reference:
                pos = next((i for i, (a, b) in enumerate(zip(tokens, reference)) if a != b),
                           min(len(tokens), len(reference)))
                raise ValueError(f"{prompt['id']} temp={temperature} {mode} differs at {pos}")
            values = [len(tokens), pp, tg, accepted, drafted]
            totals[mode] = [x + y for x, y in zip(totals[mode], values)]
        digest = hashlib.sha256(json.dumps(reference).encode()).hexdigest()
        print(f"{prompt['id']} temp={temperature} 8/8 EXACT {digest}", flush=True)
    if not totals["B"][4]:
        raise RuntimeError("DMTP5 produced no draft tokens")
    for mode, (tokens, pp, tg, accepted, drafted) in totals.items():
        print(f"{mode} temp={temperature} {tokens} tokens, prompt {pp:.1f} ms, "
              f"decode {tg:.1f} ms ({1000*tokens/tg:.2f} tok/s), DMTP5 {accepted}/{drafted}", flush=True)


def overlap(proc, prompts, packed=False, logits=False):
    # Keep the original greedy/sampled pair, then add a third greedy stream.
    third = prompts[1] if len(prompts) > 2 else prompts[0]
    cases = [(prompts[0], 0), (prompts[-1], 1), (third, 0)]
    expected = [generate(proc, p, True, temp, 256, i if logits else None)[0]
                for i, (p, temp) in enumerate(cases)]
    if logits:
        runs = [(3, False, w, 256) for w in (1, 2, 3)]
    elif packed:
        # Warm each graph layout, compare plain and speculative widths, then
        # balance the normal scheduler and packed scheduler on one model.
        runs = [(3, False, w, 64) for w in (1, 2, 3, 0)]
        runs += [(3, False, w, 256) for w in (2, 3, 0, 1, 1, 0, 1, 0, 0, 1)]
        runs += [(2, True, 3, 256), (3, True, 3, 256), (3, True, 1, 256)]
    else:
        runs = [(n, stop, 0, 256) for n in (2, 3) for stop in (False, True)]
    totals = {}
    for count, cancel, width, length in runs:
        start = time.monotonic()
        for rid, (p, temp) in enumerate(cases[:count]):
            ids = ",".join(map(str, p["ids"]))
            print(f"GEN {length} packed={width} temp={temp} seed=4242 rid={rid} {ids}", file=proc.stdin, flush=True)
        out = [[] for _ in range(count)]
        stamps = [[] for _ in range(count)]
        first = {}
        done = {}
        stop_sent = False
        switches = 0
        last = None
        while len(done) < count:
            kind, tag, *fields = receive(proc)
            rid = int(tag)
            if not 0 <= rid < count or rid in done:
                raise ValueError(f"wrong request {tag}")
            if kind == "T":
                if not out[rid]:
                    first[rid] = time.monotonic() - start
                if last is not None and last != rid:
                    switches += 1
                last = rid
                out[rid].append(int(fields[0]))
                stamps[rid].append(time.monotonic() - start)
                if cancel and not stop_sent and all(len(tokens) >= 8 for tokens in out):
                    print("STOP 0", file=proc.stdin, flush=True)
                    stop_sent = True
            elif kind == "DONE":
                if len(first) != count:
                    raise ValueError(f"request {rid} finished before all {count} streams started")
                stopped = cancel and rid == 0
                allowed = ("stopped",) if stopped else ("stop", "length")
                if (int(fields[0]) != len(out[rid]) or int(fields[1]) != len(cases[rid][0]["ids"])
                        or fields[4] not in allowed or int(fields[7])):
                    raise ValueError(f"bad DONE for {tag}: {fields}")
                if width and length >= 64 and not stopped and bool(int(fields[6])) != (width > 1):
                    raise ValueError(f"unexpected draft count for width {width}: {fields}")
                target = expected[rid][:len(out[rid]) if stopped else length]
                if out[rid] != target:
                    pos = next((i for i, (a, b) in enumerate(zip(out[rid], target)) if a != b),
                               min(len(out[rid]), len(target)))
                    raise ValueError(f"overlap request {tag} differs from serial at {pos}")
                done[rid] = time.monotonic() - start
            elif kind != "PP":
                raise ValueError(f"unexpected frame {kind} for {tag}")
        if switches < (count - 1 if cancel else count) or (cancel and not (stop_sent and len(out[0]) < len(expected[0]))):
            raise ValueError("requests did not interleave or cancellation was too late")
        elapsed = max(done.values())
        rate = sum(map(len, out)) / elapsed
        if packed and not cancel and length == 256:
            lo = max(ts[0] for ts in stamps)
            hi = min(ts[-1] for ts in stamps)
            if hi <= lo:
                raise ValueError("missing simultaneous generation")
            live = sum(lo < t <= hi for ts in stamps for t in ts)
            total = totals.setdefault(width, [0, 0., 0, 0.])
            for i, value in enumerate((sum(map(len, out)), elapsed, live, hi-lo)):
                total[i] += value
        if logits:
            if [len(ts) for ts in out] != [256]*3:
                raise ValueError("logit audit needs three complete 256-token references")
            print(f"width={width} 768 output tokens EXACT", flush=True)
            continue
        for rid, tokens in enumerate(out):
            print(f"rid={rid} {cases[rid][0]['id']} first {first[rid]:.3f}s, "
                  f"{len(tokens)} tokens in {done[rid]:.3f}s ({len(tokens)/done[rid]:.2f} tok/s)")
        print(f"overlap sessions={count} cancel={cancel} {list(map(len, out))} {switches} switches "
              f"{rate:.2f} tok/s aggregate EXACT width={width}", flush=True)
    if packed:
        # Admit a fourth request into a vacated slot, then check its output
        # with a different prompt, seed state and generation length.
        for rid, idx in enumerate((0, 1, 2, 1)):
            p, temp = cases[idx]
            ids = ",".join(map(str, p["ids"]))
            hold = "hold=9:262143 " if rid == 0 else ""
            print(f"GEN 64 {hold}packed=3 temp={temp} seed=4242 rid={rid} {ids}", file=proc.stdin, flush=True)
        streams = [[] for _ in range(4)]
        done = set()
        while len(done) < 4:
            kind, tag, *fields = receive(proc)
            rid = int(tag)
            if rid in done or not 0 <= rid < 4:
                raise ValueError(f"unexpected slot {rid}")
            if kind == "T":
                if rid == 3 and not streams[rid] and (0 not in done or 1 in done or 2 in done):
                    raise ValueError("slot was not refilled during active generation")
                streams[rid].append(int(fields[0]))
            elif kind == "DONE":
                length = 9 if rid == 0 else 64
                if (fields[4] != ("hold" if rid == 0 else "length") or int(fields[0]) != length or
                        streams[rid] != expected[(0, 1, 2, 1)[rid]][:length]):
                    raise ValueError(f"bad refill result for {rid}: {fields}")
                done.add(rid)
            elif kind != "PP":
                raise ValueError(kind)
        print("hold and live slot refill EXACT", flush=True)
    for width, (n, wall, live, duration) in totals.items():
        print(f"width={width} {n} tokens in {wall:.3f}s {n/wall:.2f} aggregate, "
              f"{live} in {duration:.3f}s {live/duration:.2f} live EXACT", flush=True)


def main():
    packed = sys.argv[1] == "--packed"
    logits = sys.argv[1] == "--logits"
    if packed or logits:
        del sys.argv[1]
    prompts = json.loads(Path(sys.argv[1]).read_text())
    if not prompts or any(not p["ids"] or any(type(i) is not int or not 0 <= i < 262144
                                              for i in p["ids"]) for p in prompts):
        raise ValueError("expected nonempty tokenized NemoChonk prompts")
    with subprocess.Popen(sys.argv[2:], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            while (ready := receive(proc))[0] != "READY":
                pass
            multi = "multi=3" in ready
            if not multi and any(arg.lower().endswith(".gguf") for arg in sys.argv[2:]):
                raise RuntimeError(f"expected three NCX sessions, got {ready}")
            if any(len(p["ids"]) + (256 if multi else 128) > int(ready[1]) for p in prompts):
                raise ValueError("prompt exceeds context with generation budget")
            for temp in (() if packed or logits else (0, 1)):
                generate(proc, prompts[0], True, temp, 16)
                generate(proc, prompts[0], False, temp, 64)
                compare(proc, prompts, temp)
            if multi:
                overlap(proc, prompts, packed, logits)
            print("QUIT", file=proc.stdin, flush=True)
            if proc.wait(timeout=20):
                raise RuntimeError("NCX failed on shutdown")
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    main()
