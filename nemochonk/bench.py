"""Run inside scripts/with-gpu. Compare greedy token IDs only within a pack."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "glimmer/turbo"))
from bench_amuse import PROMPTS, generate

URL = "http://127.0.0.1:18999"
MODES = {
    "cpu": dict(NEMO_BUFFER="CPU", GGML_CUDA_NEMO_HC="0"),
    "direct": dict(NEMO_DIRECT="1", GGML_CUDA_NEMO_HC="0"),
    "gather": dict(GGML_CUDA_NEMO_HC="0", NEMO_NO_PREFILL="1"),
    "decode": dict(NEMO_NO_PREFILL="1"),
    "fast": {},
    "ncx": {},
}


def request_json(endpoint, **kwargs):
    request = Request(URL + endpoint, data=json.dumps(kwargs).encode(),
                      headers={"Content-Type": "application/json"})
    return urlopen(request, timeout=300)


def post(endpoint, **kwargs):
    with request_json(endpoint, **kwargs) as response:
        return json.load(response)


def chat(profile, prompt, limit=384, effort="low"):
    return post("/v1/chat/completions", model="nemochonk-" + profile,
                messages=[dict(role="user", content=prompt)],
                reasoning_effort=effort, temperature=0, max_tokens=limit)


def http_bench(profile, log):
    # Common wall clock for both servers. Include prompt evaluation and JSON I/O.
    chat(profile, "Reply OK.", 16)
    rows = []
    for name, prompt in PROMPTS:
        start = time.perf_counter()
        reply = chat(profile, prompt, 256, "high")
        elapsed = time.perf_counter() - start
        usage = reply["usage"]
        if not 0 < usage["completion_tokens"] <= 256:
            raise ValueError(usage)
        rows.append(dict(task=name, seconds=elapsed, usage=usage,
                         finish=reply["choices"][0]["finish_reason"]))
    tokens = sum(row["usage"]["completion_tokens"] for row in rows)
    seconds = sum(row["seconds"] for row in rows)
    print(profile, log.stem, tokens, "tokens", round(seconds, 3), "s",
          round(tokens / seconds, 2), "tok/s HTTP", flush=True)
    log.with_suffix(".http.json").write_text(json.dumps(rows, indent=2))


def smoke(profile, log, mode):
    prompt = "What is 17 times 19? Reply with the number only."
    question = chat(profile, prompt)
    if profile == "gsq" and mode == "ncx" and not packed_width():
        check_prefix(profile, prompt)
    passage = ("The daily backup completed successfully. " * 220 +
               "The archive label is VIOLET-5842. " +
               "The daily backup completed successfully. " * 220 +
               "Return only the archive label.")
    long = chat(profile, passage)
    checks = dict(answer=question["choices"][0]["message"].get("content"),
                  label=long["choices"][0]["message"].get("content"),
                  tokens=long["usage"]["prompt_tokens"])
    print(checks, flush=True)
    log.with_suffix(".smoke.json").write_text(json.dumps(checks))
    if ((checks["answer"] or "").strip() != "323" or
            (checks["label"] or "").strip() != "VIOLET-5842" or checks["tokens"] <= 2048):
        raise ValueError(f"unexpected chat or retrieval answer, see {log}")


def check_prefix(profile, prompt):
    reply = post("/v1/chat/completions", model="nemochonk-" + profile, temperature=0,
                 max_tokens=384, reasoning_effort="low",
                 messages=[dict(role="user", content=prompt),
                           dict(role="assistant", content="323"),
                           dict(role="user", content="Add one to that. Reply with the number only.")])
    cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
    if cached < 16 or reply["choices"][0]["message"]["content"].strip() != "324":
        raise ValueError(f"unexpected follow-up or prefix cache miss ({cached} cached)")
    print(f"follow-up EXACT {cached} cached tokens", flush=True)


def packed_width():
    return int(os.environ.get("NCX_PACKED", "0"))


def stream_code(profile, log, name="merge_intervals", started=None):
    prompt = ("Write a Python 3 function named merge_intervals that takes a list of closed integer "
              "intervals (start, end), returns the merged sorted list, and preserves the original "
              "input. Include three assert examples for an empty list, touching endpoints and "
              "nested intervals. No markdown or explanation, just code.")
    prompt = prompt.replace("merge_intervals", name)
    first = visible = finish = usage = None
    reasoning = hashlib.sha256()
    text = ""
    start = time.perf_counter()
    # Leave room for the prompt below the 2,048-row dense attention threshold.
    limit = 1536 if packed_width() else 2048
    with request_json("/v1/chat/completions", model="nemochonk-" + profile, stream=True,
                      stream_options=dict(include_usage=True), reasoning_effort="low",
                      temperature=0, max_tokens=limit, messages=[dict(role="user", content=prompt)]) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                reasoning.update((delta.get("reasoning_content") or "").encode())
                piece = delta.get("content") or ""
                if first is None and (piece or delta.get("reasoning_content")):
                    first = time.perf_counter() - start
                    if started is not None:
                        started.set()
                if piece and visible is None:
                    visible = time.perf_counter() - start
                text += piece
                finish = choice.get("finish_reason") or finish
        else:
            raise ValueError("stream ended without [DONE]")
    elapsed = time.perf_counter() - start
    tokens = (usage or {}).get("completion_tokens", 0)
    result = dict(stream=log.stem, first=first, visible=visible, seconds=elapsed,
                  tps=tokens / elapsed, finish=finish, usage=usage)
    print(result, flush=True)
    log.with_suffix(".stream.json").write_text(json.dumps(dict(**result, answer=text)))
    if finish != "stop" or not 0 < tokens <= limit or f"def {name}" not in text:
        raise ValueError("incomplete streamed code answer")
    return (text, reasoning.digest(), tokens), start + first, start + elapsed


def overlap(profile, log, long):
    names = ("merge_intervals", "combine_ranges", "coalesce_intervals")

    def run(stage, name):
        return stream_code(profile, log.with_name(f"{log.stem}-{stage}-{name}"), name)

    baseline = [run("solo", name)[0] for name in names]
    for stage, count in (("pair", 2), ("triple", 3)):
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=count) as pool:
            futures = [pool.submit(run, stage, name) for name in names[:count]]
            rows = [future.result() for future in futures]
        seconds = max(row[2] for row in rows) - start
        if [row[0] for row in rows] != baseline[:count]:
            raise ValueError(f"{stage} answers, reasoning or token counts differ from solo")
        if max(row[1] for row in rows) >= min(row[2] for row in rows):
            raise ValueError(f"one stream ended before all {count} emitted tokens")
        tokens = sum(row[0][2] for row in rows)
        print(f"HTTP overlap sessions={count} EXACT {tokens} tokens in {seconds:.3f} s, "
              f"{tokens/seconds:.2f} tok/s total", flush=True)
    if long:
        # Submit a near-limit prompt while both code streams are live.
        started = [Event(), Event()]
        with ThreadPoolExecutor(max_workers=2) as pool:
            code = [pool.submit(stream_code, profile, log.with_name(f"mixed-{names[i]}"),
                                names[i], event) for i, event in enumerate(started)]
            if not all(event.wait(30) for event in started):
                raise TimeoutError("no initial stream token")
            long_start = time.perf_counter()
            long_context(profile, log)
            end = time.perf_counter()
            for i, future in enumerate(code):
                result, _, finish = future.result()
                if finish <= long_start or result != baseline[i]:
                    raise ValueError(f"{names[i]} did not resume correctly after long prefill")
                print(f"mixed {names[i]} EXACT {finish - long_start:.2f}s after long start", flush=True)
        print(f"mixed three sessions EXACT (retrieval {end - long_start:.2f}s)", flush=True)


def long_context(profile, log):
    # Test retrieval on both sides of the first 32K prefill super-batch.
    ctx = 262144
    fill = "The daily backup completed successfully. " * ((ctx - 1936) // 24)
    passage = ("The eastern archive label is VIOLET-5842. " + fill * 3 +
               "The western archive label is AMBER-7319. " + fill +
               "Return only the eastern and western archive labels, in that order.")
    start = time.perf_counter()
    reply = chat(profile, passage, 512)
    elapsed = time.perf_counter() - start
    text = reply["choices"][0]["message"].get("content") or ""
    tokens = reply["usage"]["prompt_tokens"]
    result = dict(tokens=tokens, seconds=elapsed, answer=text)
    log.with_suffix(".long.json").write_text(json.dumps(result))
    print(result, flush=True)
    if not (ctx - 2048 <= tokens <= ctx - 512 and 0 <= text.find("VIOLET-5842") < text.find("AMBER-7319")):
        raise ValueError("long context retrieval failed")


def measure(args, mode, index):
    env = os.environ.copy()
    for key in ("NEMO_BUFFER", "GGML_CUDA_NEMO_HC", "NEMO_DIRECT", "NEMO_NO_PREFILL"):
        env.pop(key, None)
    env.update(MODES[mode])
    log = args.out / f"{index}-{mode}.log"
    rows = []
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 18999))
    with log.open("w") as f:
        launcher = "run-strata.sh" if mode == "ncx" else "run.sh"
        proc = subprocess.Popen([HERE / launcher, args.profile], env=env, stdout=f, stderr=f)
        try:
            for _ in range(360):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited, see {log}")
                try:
                    with urlopen(URL + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except URLError:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError(log)
            if args.http:
                http_bench(args.profile, log)
            if args.http or mode == "ncx":
                if args.smoke:
                    smoke(args.profile, log, mode)
                if args.stream and args.profile == "gsq":
                    overlap(args.profile, log, args.long)
                elif args.stream:
                    stream_code(args.profile, log)
                elif args.long:
                    long_context(args.profile, log)
                return
            generate(URL, "Reply OK.", 0, 16)
            prompts = []
            for name, prompt in PROMPTS:
                messages = [dict(role="user", content=prompt)]
                rendered = post("/apply-template", messages=messages)["prompt"]
                ids = post("/tokenize", content=rendered, add_special=True, parse_special=True)["tokens"]
                prompts.append(dict(id=name, ids=ids))
                timing, digest = generate(URL, prompt, 0, 64)
                if timing["prompt_n"] != len(ids) or timing["cache_n"]:
                    raise ValueError(f"{name}: unexpected tokenization or prompt reuse")
                rows.append(dict(task=name, digest=digest, timings=timing))
            (args.out / "prompts.json").write_text(json.dumps(prompts))
            if args.smoke and mode == "fast":
                smoke(args.profile, log, mode)
            memory = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            tps = 1000 * sum(r["timings"]["predicted_n"] - 1 for r in rows) / sum(r["timings"]["predicted_ms"] for r in rows)
            print(args.profile, mode, round(tps, 2), "tok/s", int(memory), "MiB", flush=True)
            log.with_suffix(".json").write_text(json.dumps(dict(mib=int(memory), tps=tps, rows=rows), indent=2))
            return [r["digest"] for r in rows]
        finally:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["unsloth", "gsq", "atomic", "compact"])
    parser.add_argument("modes", nargs="+", choices=MODES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="check chat and retrieval answers")
    parser.add_argument("--http", action="store_true", help="time full chat requests instead of GGUF decode")
    parser.add_argument("--stream", action="store_true", help="check streaming code and automatic GSQ concurrency")
    parser.add_argument("--long", action="store_true", help="test GSQ retrieval near 256K")
    args = parser.parse_args()
    if args.stream and args.modes != ["ncx"]:
        parser.error("--stream requires ncx")
    if args.long and (args.profile != "gsq" or args.modes != ["ncx"]):
        parser.error("--long requires gsq ncx")
    if args.profile == "atomic" and "cpu" in args.modes:
        parser.error("Atomic IQ1_S has no CPU expert banks")
    if "ncx" in args.modes or args.profile == "compact":
        if args.profile not in ("compact", "gsq") or args.modes != ["ncx"]:
            parser.error("NCX requires gsq or compact and ncx as the only mode")
        if not args.http:
            args.smoke = True
    elif args.http and args.modes != ["fast"]:
        parser.error("use fast or ncx alone for HTTP timing")
    elif args.smoke and "fast" not in args.modes:
        parser.error("--smoke requires fast or ncx")
    args.out.mkdir(parents=True, exist_ok=True)
    reference = None
    mismatches = []
    for index, mode in enumerate(args.modes):
        digests = measure(args, mode, index)
        if digests is None or mode == "cpu":
            continue  # CPU MoE has different arithmetic
        if reference is None:
            reference = digests
        elif digests != reference:
            mismatches.append(mode)
        else:
            print("greedy EXACT", flush=True)
    if mismatches:
        sys.exit(f"greedy token mismatch in {mismatches}")


if __name__ == "__main__":
    main()
