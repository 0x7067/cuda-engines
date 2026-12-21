"""Validate a running loopback Muse OpenAI-compatible endpoint. Optional auth via VLLM_API_KEY."""
import argparse
import http.client
import ipaddress
import json
import os
import time
from urllib.parse import urlsplit


class Failure(Exception):
    pass


def check(condition, message):
    if not condition:
        raise Failure(message)


def read_stream(response, started):
    text, usage, first, finish, timings = [], None, None, None, {}
    check(response.headers.get_content_type() == "text/event-stream", "expected SSE")
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        check("error" not in chunk, "stream error")
        usage = chunk.get("usage") or usage
        timings = chunk.get("timings") or timings
        for choice in chunk["choices"]:
            delta = choice["delta"]
            if first is None and any(delta.get(k) for k in ("reasoning", "reasoning_content", "content")):
                first = time.monotonic() - started
            text.append(delta.get("content") or "")
            finish = choice.get("finish_reason") or finish
    else:
        raise Failure("missing SSE terminator")
    check(first is not None and text, "empty stream")
    return {"content": "".join(text)}, finish, usage, first, timings


def run(args):
    url = urlsplit(args.url)
    host = "127.0.0.1" if url.hostname == "localhost" else url.hostname
    check(url.scheme == "http" and url.port and url.username is None and
          url.path in ("", "/") and not url.query and not url.fragment and
          ipaddress.ip_address(host).is_loopback, "expected http://LOOPBACK:PORT")
    headers = {"Content-Type": "application/json"}
    if os.getenv("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]

    def request(prompt, *, stream=False, **params):
        body = dict(model=args.model, messages=[dict(role="user", content=prompt)],
                    temperature=1.0, top_p=0.95, top_k=64, seed=42,
                    reasoning_effort="low", max_tokens=512, stream=stream, **params)
        if stream:
            body["stream_options"] = {"include_usage": True}
        conn = http.client.HTTPConnection(host, url.port, timeout=900)
        started = time.monotonic()
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            with conn.getresponse() as response:
                check(response.status == 200, f"HTTP {response.status}")
                if stream:
                    message, finish, usage, first, timings = read_stream(response, started)
                else:
                    result = json.load(response)
                    timings = result.get("timings") or {}
                    choice, = result["choices"]
                    message, finish, usage, first = choice["message"], choice["finish_reason"], result["usage"], None
        finally:
            conn.close()
        seconds = time.monotonic() - started
        check(finish == ("tool_calls" if "tools" in params else "stop"), "unexpected finish reason")
        check(usage, "missing usage")
        n, m = usage["prompt_tokens"], usage["completion_tokens"]
        check(n > 0 and 0 < m <= body["max_tokens"] and n+m == usage["total_tokens"], "invalid usage")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        check(cached is None or 0 <= cached <= n, "invalid cache count")
        return message, dict(prompt=n, generated=m, cached=cached, seconds=round(seconds, 4),
                             draft_n=timings.get("draft_n"),
                             draft_n_accepted=timings.get("draft_n_accepted"),
                             prompt_ms=timings.get("prompt_ms"),
                             decode_tps=timings.get("predicted_per_second"),
                             first_delta_s=round(first, 4) if first is not None else None)

    def ledger(followup):
        code = "BX-528" if followup else "KT-143"
        prompt = ("Registry: LARCH = KT-143. CEDAR = BX-528.\n" + "No changes.\n"*512 +
                  "Return only the code for " + ("CEDAR." if followup else "LARCH."))
        message, metrics = request(prompt, stream=True)
        check(message["content"].strip() == code, "incorrect streamed answer")
        if followup and args.require_cache:
            check((metrics["cached"] or 0) >= metrics["prompt"] // 2, "prefix reuse not confirmed")
        if args.require_draft:
            check((metrics["draft_n_accepted"] or 0) > 0, "no accepted drafts")
        return metrics

    def schema():
        spec = dict(type="object", properties={"city": dict(type="string", enum=["Lisbon"])},
                    required=["city"], additionalProperties=False)
        fmt = dict(type="json_schema", json_schema=dict(name="location", strict=True, schema=spec))
        message, metrics = request("Name the capital of Portugal in plain text.", response_format=fmt)
        check(json.loads(message["content"]) == {"city": "Lisbon"}, "schema mismatch")
        return metrics

    def tool():
        params = dict(type="object", properties={"city": dict(type="string")}, required=["city"])
        function = dict(name="get_weather", description="Look up current weather.", parameters=params)
        message, metrics = request("Call get_weather for Lisbon. Use Lisbon as the city.",
                                   tools=[dict(type="function", function=function)], tool_choice="auto")
        call, = message["tool_calls"]
        fn = call["function"]
        check(call["id"] and call["type"] == "function" and fn["name"] == "get_weather" and
              json.loads(fn["arguments"]) == {"city": "Lisbon"}, "incorrect tool call")
        return metrics

    failed = False
    for name, test in [("sample_stream", lambda: ledger(False)), ("followup", lambda: ledger(True)),
                       ("strict_schema", schema), ("auto_tool", tool)]:
        try:
            record = dict(case=name, passed=True, **test())
        except Exception as exc:
            # Never echo response bodies, credentials or generated text.
            reason = str(exc) if isinstance(exc, Failure) else type(exc).__name__
            record = dict(case=name, passed=False, error=reason)
            failed = True
        print(json.dumps(record), flush=True)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("model")
    parser.add_argument("--require-cache", action="store_true",
                        help="require prefix reuse on the follow-up")
    parser.add_argument("--require-draft", action="store_true",
                        help="require accepted drafts on each streamed request")
    try:
        raise SystemExit(run(parser.parse_args()))
    except (Failure, ValueError):
        parser.error("expected http://LOOPBACK:PORT")
