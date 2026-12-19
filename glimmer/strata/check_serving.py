"""Exercise an idle Glimmer adapter directly, one alias at a time.

    python3 -B glimmer/strata/check_serving.py http://127.0.0.1:18986 muse-glimmer-1.5-30b --long

Repeat with muse-glimmer-1.5-30b-uncensored on its own adapter. By default
the test switches once to GGUF and then back to Strata. --long adds a
65k+ retrieval during the same GGUF visit. --skip-swaps tests Strata only.
Only status and counts are reported. No requests go through CLIProxy.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import hashlib
import http.client
import ipaddress
import json
import random
import threading
import time
from urllib.parse import urlsplit


CHAT, TEXT = "/v1/chat/completions", "/v1/completions"
CODE = 'def merge_sorted(left, right):\n    """Merge two sorted lists in linear time."""\n'
CODES = ("KT-143", "BX-528", "NZ-739", "JW-462", "FP-815", "MX-291", "RH-650", "DV-384")
# The globe spans multiple tokens in the pinned byte-level tokenizer.
UTF8 = "café 🌐 東京\n"


class Failure(Exception):
    pass


def check(condition, message):
    if not condition:
        raise Failure(message)


class Client:
    def __init__(self, url, model):
        parsed = urlsplit(url)
        check(parsed.scheme == "http" and parsed.hostname and parsed.port and
              parsed.username is None and parsed.path in ("", "/") and
              not parsed.query and not parsed.fragment, "expected http://LOOPBACK:PORT")
        self.host = "127.0.0.1" if parsed.hostname == "localhost" else parsed.hostname
        check(ipaddress.ip_address(self.host).is_loopback, "loopback only")
        self.port, self.model = parsed.port, model

    @contextmanager
    def request(self, path, body=None, engine="strata"):
        # No environment proxies, redirects or credentials. A cold swap can take minutes.
        conn = http.client.HTTPConnection(self.host, self.port, timeout=180)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                check(response.status == 200, f"{path} HTTP {response.status}")
                if body is not None:
                    check(response.getheader("X-Glimmer-Engine") == engine, f"{path} expected {engine}")
                yield response
        finally:
            conn.close()

    def get(self, path):
        with self.request(path) as response:
            return json.load(response)

    def health(self, engine):
        status = self.get("/health")
        check(status["status"] == "ok" and status["model"] == self.model and
              status["backend"] == engine, f"expected healthy {engine} and requested alias")

    def check_idle_metrics(self, engine):
        self.idle()
        self.health(engine)
        with self.request("/metrics") as response:
            check(response.headers.get_content_type() == "text/plain" and
                  b"glimmer_slots_busy 0" in response.read().splitlines(),
                  "monitoring scrape consumed a slot or returned invalid metrics")
        self.health(engine)

    def busy(self):
        slots = self.get("/slots")
        check(sorted(s["id"] for s in slots) == list(range(8)) and
              all(type(s["is_processing"]) is bool for s in slots), "invalid slot table")
        return sum(s["is_processing"] for s in slots)

    def idle(self):
        deadline = time.monotonic() + 10
        while self.busy():
            check(time.monotonic() < deadline, "slots did not drain")
            time.sleep(0.05)

    def generate(self, *, engine="strata", stream=False, temperature=0, **params):
        chat = "messages" in params
        body = dict(model=self.model, stream=stream, temperature=temperature, **params)
        if stream:
            body["stream_options"] = {"include_usage": True}
        with self.request(CHAT if chat else TEXT, body, engine) as response:
            if stream:
                text, digest, finish, usage = read_stream(response, chat, self.model)
            else:
                result = json.load(response)
                check(result["model"] == self.model, "incorrect model")
                choice, = result["choices"]
                message = choice["message"] if chat else {"content": choice["text"]}
                check(not chat or message["role"] == "assistant", "wrong message role")
                text = message["content"]
                digest = hashlib.sha256(message.get("reasoning_content", "").encode()).digest()
                finish, usage = choice["finish_reason"], result["usage"]
        n, m = usage["prompt_tokens"], usage["completion_tokens"]
        check(n > 0 and 0 < m <= params["max_tokens"] and usage["total_tokens"] == n + m,
              "incorrect token accounting")
        check(text and finish in ("length", "stop"), "incomplete response")
        return text, digest, finish, n, m


def events(response):
    check(response.headers.get_content_type() == "text/event-stream", "expected SSE")
    for line in response:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        check(line.startswith(b"data:"), "invalid SSE line")
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        event = json.loads(data)
        check("error" not in event, "SSE server error")
        yield event
    raise Failure("missing [DONE]")


def read_stream(response, chat, model):
    visible, private = [], hashlib.sha256()
    role, finish, usage, request_id = False, None, None, None
    for event in events(response):
        request_id = request_id or event["id"]
        check(event["id"] == request_id and event["model"] == model, "stream identity changed")
        if not event["choices"]:
            check(finish and usage is None, "misplaced usage event")
            usage = event["usage"]
            continue
        choice, = event["choices"]
        check(finish is None and choice["index"] == 0, "invalid choice after finish")
        delta = choice["delta"] if chat else {"content": choice["text"]}
        if "role" in delta:
            check(not role and delta["role"] == "assistant", "invalid SSE role")
            role = True
        check(not chat or role, "missing SSE role")
        if delta.get("reasoning_content"):
            check(not visible, "reasoning after answer")
            private.update(delta["reasoning_content"].encode())
        if delta.get("content"):
            visible.append(delta["content"])
        finish = choice["finish_reason"]
    check(usage and finish, "missing SSE finish or usage")
    return "".join(visible), private.digest(), finish, usage


def concurrent_replay(client):
    def send(code, barrier=None):
        message = f"Repeat the code {code} exactly once. Output just the code, without formatting."
        if barrier:
            barrier.wait(timeout=10)
        answer = client.generate(messages=[dict(role="user", content=message)], max_tokens=256,
                                 stream=barrier is not None)
        check(answer[0] == code and answer[2] == "stop", "incorrect or crossed chat answer")
        return answer

    refs = [send(code) for code in CODES]
    client.idle()
    barrier = threading.Barrier(9)
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending = [pool.submit(send, code, barrier) for code in CODES]
        barrier.wait(timeout=10)
        peak = 0
        while not any(task.done() for task in pending):
            peak = max(peak, client.busy())
            if peak == 8:
                break
            wait(pending, timeout=0.02, return_when=FIRST_COMPLETED)
        for i, task in enumerate(pending):
            check(task.result() == refs[i], f"chat replay mismatch for client {i}")
    check(peak == 8, f"only {peak} of eight slots observed processing together")
    client.idle()
    return peak


def raw_and_cancel(client):
    ref = client.generate(prompt=CODE, max_tokens=256)
    check(ref[2] == "length" and ref[4] == 256 and "left" in ref[0] and "right" in ref[0],
          "expected a 256-token Python completion")
    check(ref == client.generate(prompt=CODE, max_tokens=256, stream=True), "raw replay mismatch")
    text = client.generate(prompt=UTF8 * 16, max_tokens=12, stream=True)[0]
    check(text.startswith(UTF8) and "\ufffd" not in text, "incorrect streaming UTF-8")
    client.idle()
    body = dict(model=client.model, temperature=0, prompt=CODE, max_tokens=4096, stream=True)
    with client.request(TEXT, body) as response:
        event = next(events(response), None)
        check(event and event["choices"][0]["text"] and client.busy() == 1,
              "cancelled stream was not live")
    client.idle()
    one = client.generate(prompt=CODE, max_tokens=1)
    check(one[2] == "length" and one[4] == 1 and ref[0].startswith(one[0]),
          "one-token recovery failed")
    return one


def long_retrieval(client):
    # Use the GGUF tokenizer to avoid a dependency on the packed model files.
    def encode(text, bos=False):
        body = dict(content=text, add_special=bos, parse_special=True)
        with client.request("/tokenize", body, "gguf") as response:
            return json.load(response)["tokens"]

    head = encode("<|start|>user<|message|>The verification code for TOPAZ is 481237.\n", True)
    rng = random.Random(492109)
    ledger = encode("".join(f"{i:06d},{rng.randrange(10**6):06d},{rng.randrange(10**6):06d}\n"
                            for i in range(9000)))
    tail = encode("\nReturn only the verification code for TOPAZ."
                  "<|eot|><|start|>assistant to=user<|message|>")
    ids = head + ledger[:65536] + tail
    check(len(ids) > 65536, "ledger too short")
    answer = client.generate(engine="gguf", prompt=ids, max_tokens=16)
    check(answer[3] == len(ids) and answer[0].strip() == "481237", "long retrieval failed")
    return len(ids)


def run(args):
    client = Client(args.url, args.model)
    client.check_idle_metrics("strata")
    peak = concurrent_replay(client)
    one = raw_and_cancel(client)
    count = 0
    if not args.skip_swaps:
        try:
            client.generate(engine="gguf", prompt=CODE, temperature=0.6, max_tokens=16)
            client.check_idle_metrics("gguf")
            stopped = client.generate(engine="gguf", prompt=UTF8 * 16, stop=[" 東京\nca"], max_tokens=24)
            check(stopped[0] == "café 🌐" and stopped[2] == "stop", "UTF-8 stop failed")
            if args.long:
                count = long_retrieval(client)
        finally:
            check(client.generate(prompt=CODE, max_tokens=1) == one, "post-swap replay mismatch")
    client.health("strata")
    client.idle()
    return dict(model=args.model, peak_slots=peak, exact_chat_replays=len(CODES),
                raw_tokens=256, cancel_recovery=True, gguf_swap=not args.skip_swaps,
                long_prompt_tokens=count, final_backend="strata")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("model")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--long", action="store_true")
    mode.add_argument("--skip-swaps", action="store_true")
    try:
        print(json.dumps(run(parser.parse_args())))
    except Failure as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        # Unexpected parser exceptions can include response bodies. Never echo them.
        raise SystemExit(f"serving check failed ({type(exc).__name__})") from None
