"""Muse Glimmer server and sequential greedy verifier for a 24 GiB 3090."""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager

from fetch import CACHE, TARGET

BUILD = Path(__file__).resolve().parent / "build"
BINARY = BUILD / "sm86/bin/llama-server"
PROMPTS = {
    "code": "def merge_sorted(left, right):\n    \"\"\"Merge two sorted lists in linear time.\"\"\"\n",
    "prose": "The first time I saw the Pacific Ocean, I was standing on",
    "copy": "Repeat the following sequence ten times:\n" + " ".join(map(str, range(32))) + "\n",
}


CHAT = {
    "python": "Implement a thread-safe bounded LRU cache in Python. Include unit tests and explain the invariants.",
    "design": "Explain how a database can recover from a crash halfway through a checkpoint. Give a concrete example.",
    "long": "".join(f"Record {i}: supply={i*17%103}, demand={i*13%97}.\n" for i in range(1100))
            + "Write Python that parses the records and lists the ten largest shortages. Include tests.",
}


def command(args, draft):
    cmd = [str(getattr(args, "server_binary", BINARY)), "--host", "127.0.0.1", "--port", str(args.port),
           "-m", str(CACHE / TARGET), "-a", "glimmer", "-ngl", "999", "-np", str(getattr(args, "slots", 1)),
           "-c", str(args.ctx), "-fa", "on", "-ctk", args.kv, "-ctv", args.kv,
           "--fit", "off", "--no-ui", "-ub", "512", "-b", "2048"]
    if getattr(args, "slots", 1) > 1:
        cmd += ["--kv-unified", "--kv-unified-preempt", "--cont-batching",
                "--threads-http", "16", "--timeout", "14400", "--sse-ping-interval", "10"]
    if draft:
        cmd += ["--model-draft", str(CACHE / ("dflash-" + TARGET)), "-ngld", "999",
                "--spec-type", "draft-dflash", "--spec-draft-n-max", str(draft)]
    cmd.extend(getattr(args, "decode_flags", ()))
    return cmd


def fingerprint(path, uncensored):
    with path.open("rb") as f:
        if uncensored:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as binary:
                if binary.find(b"GLIMMER_EDIT\0") < 0:
                    raise SystemExit(f"{path} lacks OpenUncensored projection support")
        return hashlib.file_digest(f, "sha256").hexdigest()


def require_diagnostics(*markers):
    with BINARY.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as binary:
        for key in (b"GLIMMER_PAIR", b"GLIMMER_VEC", b"GLIMMER_SOLO", b"GLIMMER_TRACE", *markers):
            if binary.find(key + b"\0") < 0:
                raise SystemExit("Build with GLIMMER_DIAGNOSTICS=1 make glimmer first")


def require_four():
    require_diagnostics(b"GLIMMER_FOUR", b"GLIMMER_ADAPTIVE", b"GLIMMER_TENSOR",
                        b"GLIMMER_INJECT", b"GLIMMER_TALL", b"GLIMMER_UNIFORM",
                        b"GLIMMER_GREEDY", b"GLIMMER_IMMA", b"GLIMMER_SELECT", b"GLIMMER_MASK",
                        b"GLIMMER_DF2_PLAN", b"GLIMMER_DF2_CONV")


def clear_experiments():
    for key in list(os.environ):
        if key.startswith("GLIMMER_"):
            del os.environ[key]


def four_flags(backend, *, draft, budget, rows=4, uniform=False, fixed=False,
               fast_host=False, trace=False, greedy=False, select=False, imma=False,
               mask=False, plan=False, conv=False):
    flags = {}
    if uniform:
        flags["GLIMMER_UNIFORM"] = "1"
    if backend != "legacy":
        flags.update(GLIMMER_FOUR="1", GLIMMER_TENSOR="1")
        if backend == "tall":
            flags["GLIMMER_TALL"] = "1"
    if budget:
        flags.update(GLIMMER_FOUR="1", GLIMMER_FOUR_ROWS=str(rows))
        if imma:
            flags["GLIMMER_IMMA"] = "1"
        if greedy or select:
            flags["GLIMMER_GREEDY"] = "1"
        if select:
            flags["GLIMMER_SELECT"] = "1"
        if mask:
            flags["GLIMMER_MASK"] = "1"
        if trace:
            flags["GLIMMER_SCHED_TRACE"] = "1"
        if draft:
            flags["GLIMMER_ADAPTIVE"] = str(budget)
            if fixed:
                flags["GLIMMER_POLICY"] = "fixed"
            if plan:
                flags["GLIMMER_DF2_PLAN"] = "1"
            if conv:
                flags["GLIMMER_DF2_CONV"] = "1"
            if fast_host:
                flags.update(GLIMMER_INJECT="1", GLIMMER_NO_CLONE="1", GLIMMER_BORROW="1")
    return flags


def configure_four(backend):
    """Install one of the tested four-slot serving profiles. Return the draft limit."""
    require_four()
    clear_experiments()
    if backend not in ("legacy", "tensor", "adaptive"):
        raise ValueError(f"unknown backend {backend}")
    depth = 5 if backend == "adaptive" else 3
    flags = four_flags("legacy" if backend == "legacy" else "tall",
                       draft=depth, budget=4*(depth+1), uniform=True, imma=backend == "legacy",
                       select=True, fast_host=True, mask=True, plan=True, conv=True,
                       fixed=backend != "adaptive")
    os.environ.update(flags)
    return depth


def check_gpu():
    result = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                      "--format=csv,noheader,nounits"], text=True)
    if int(result.splitlines()[0]) < 21000:
        raise SystemExit("Need an idle 3090. Unload other engines first.")


def request(port, route, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", data,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


@contextmanager
def server(args, draft):
    check_gpu()
    # Avoid accidentally measuring an existing server on the requested port.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    log = BUILD / f"server-{getattr(args, 'profile', draft)}.log"
    with log.open("w") as output:
        proc = subprocess.Popen(command(args, draft), stdout=output, stderr=output)
        try:
            deadline = time.monotonic() + 180
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    health = request(args.port, "health")
                except OSError:
                    time.sleep(.25)
                    continue
                if health.get("status") == "ok":
                    yield
                    return
                raise RuntimeError(health)
            raise RuntimeError(f"Startup failed, see {log}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def generate(args, prompt, count):
    result = request(args.port, "completion", dict(prompt=prompt, temperature=0,
                     n_predict=count, return_tokens=True, cache_prompt=False,
                     ignore_eos=True, seed=42))
    ids = result["tokens"]
    if len(ids) != count or not all(type(i) is int for i in ids):
        raise RuntimeError(f"Expected {count} token IDs, got {len(ids)}")
    if result.get("truncated") or result["timings"].get("cache_n", 0):
        raise RuntimeError("Prompt was truncated or reused from cache")
    return ids, result["timings"]


def bench(args):
    baseline = {}
    passed = True
    for draft in [0, *args.sweep]:
        with server(args, draft):
            generate(args, "Hello", 24)
            prompts = CHAT if args.chat else PROMPTS
            for name, prompt in prompts.items():
                if args.chat:
                    prompt = request(args.port, "apply-template", {
                        "messages": [{"role": "user", "content": prompt}],
                    })["prompt"]
                runs = [generate(args, prompt, args.tokens) for _ in range(args.repeats)]
                expected = baseline.setdefault(name, runs[0][0])
                mismatch = min((i for ids, _ in runs for i, token in enumerate(ids)
                                if token != expected[i]), default=None)
                timings = [t for _, t in runs]
                if draft and any(t.get("draft_n", 0) <= 0 for t in timings):
                    raise RuntimeError("No speculative work recorded")
                passed &= mismatch is None
                parity = "EXACT" if mismatch is None else f"DIFF@{mismatch}"
                rate = statistics.median(t["predicted_per_second"] for t in timings)
                print(f"draft={draft} {name} {rate:.2f} tok/s {parity}", file=sys.stderr, flush=True)
                print(json.dumps(dict(draft=draft, prompt=name, ctx=args.ctx, kv=args.kv,
                      chat=args.chat,
                      parity=parity,
                      median_tps=rate,
                      timings=timings, tokens=[ids for ids, _ in runs])), flush=True)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["serve", "bench"])
    parser.add_argument("--ctx", type=int)
    parser.add_argument("--port", type=int, default=18986)
    parser.add_argument("--kv", choices=["f16", "q8_0", "q4_0"])
    parser.add_argument("--slots", type=int, choices=range(1, 9))
    parser.add_argument("--uncensored", action="store_true", help="Load the verified OpenUncensored projection")
    parser.add_argument("--pair", action="store_true",
                        help="experimental two-token DFlash with solo greedy drafting (diagnostic build)")
    parser.add_argument("--four", choices=["legacy", "tensor", "adaptive"],
                        help="four shared slots, Q4_0 KV and 1M context. Tensor and adaptive change serial rounding.")
    parser.add_argument("--draft", type=int, choices=range(16), default=0)
    parser.add_argument("--sweep", nargs="+", type=int, choices=range(1, 16), default=[15])
    parser.add_argument("--chat", action="store_true", help="Use templated prompts including a long table")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.ctx is None:
        args.ctx = 1048576 if args.four else 32768
    if args.kv is None:
        args.kv = "q4_0" if args.four else "f16"
    if args.slots is None:
        args.slots = 4 if args.four else 1
    if args.tokens < 2 or args.repeats < 1 or args.ctx < 512:
        parser.error("Need at least 2 tokens, 1 repeat and 512 context")
    if args.four:
        if (args.mode != "serve" or args.pair or args.draft or args.kv != "q4_0"
                or args.slots != 4 or args.ctx != 1048576):
            parser.error("--four requires serve with four slots, Q4_0 KV, 1048576 context and no --draft or --pair")
        args.draft = configure_four(args.four)
    elif args.pair:
        if args.mode != "serve" or args.draft or args.kv != "q4_0" or args.slots != 8:
            parser.error("--pair requires serve --slots 8 --kv q4_0 without --draft")
        require_diagnostics()
        os.environ.pop("GLIMMER_MMVQ", None)
        os.environ.pop("GLIMMER_TRACE", None)
        os.environ.update(GLIMMER_PAIR="1", GLIMMER_VEC="1", GLIMMER_SOLO="1")
        args.draft = 2
    elif args.slots > 1 and (args.draft or args.mode == "bench"):
        parser.error("Shared slots require target-only serving")
    if args.uncensored:
        import edit
        path = edit.CACHE / f"edit-{edit.PACKED[:12]}.f32"
        edit.verify(path.read_bytes(), edit.PACKED)
        os.environ["GLIMMER_EDIT"] = str(path)
    else:
        os.environ.pop("GLIMMER_EDIT", None)
    if args.mode == "bench":
        return bench(args)
    check_gpu()
    if args.four in ("tensor", "adaptive"):
        print("Four-session tensor mode uses a different serial reduction order from legacy.", file=sys.stderr)
    elif args.pair:
        print("Experimental DF2. Overlapping requests can differ from isolated output.", file=sys.stderr)
    elif args.draft and not args.four:
        print("Experimental DFlash-2: greedy parity failed on longer chat prompts.",
              file=sys.stderr, flush=True)
    os.execv(BINARY, command(args, args.draft))


if __name__ == "__main__":
    raise SystemExit(main())
