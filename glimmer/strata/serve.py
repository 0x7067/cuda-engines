"""Loopback OpenAI adapter for one llama-swap Glimmer profile."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import time
import uuid

from aiohttp import web

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from messages import Codec, StopDecoder, ToolDecoder, Unsupported
from workers import CAPACITY, SHORT_CAPACITY, MAX_OUTPUT, SLOTS, Native, Pool, Unavailable


STOCK = "muse-glimmer-1.5-30b"
OPEN = STOCK + "-uncensored"
CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"
NATIVE_FIELDS = {
    "model", "messages", "prompt", "temperature", "stream", "stream_options",
    "max_tokens", "max_completion_tokens", "n", "user", "reasoning_effort",
    "seed", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty", "stop", "tools",
    "tool_choice", "logprobs", "response_format", "parallel_tool_calls",
}


def sampling_fields(body):
    def option(name, default):
        value = body.get(name)
        return default if value is None else value

    def real(name, default, maximum):
        value = option(name, default)
        if type(value) not in (int, float) or not 0 <= value <= maximum:
            raise Unsupported(f"invalid {name}")
        if 0 < value < 2**-149:
            raise Unsupported(f"{name} is too small for float32")
        return float(value)

    temperature = real("temperature", 0, float.fromhex("0x1.fffffep127"))
    top_p = real("top_p", 1, 1)
    min_p = real("min_p", 0, 1)
    top_k = option("top_k", 0)
    seed = option("seed", 0)
    if not top_p:
        raise Unsupported("top_p must be positive")
    if type(top_k) is not int or top_k < 0:
        raise Unsupported("top_k must be a nonnegative integer")
    if type(seed) is not int or not -(1 << 63) <= seed < (1 << 63):
        raise Unsupported("seed must be a signed 64-bit integer")
    if not temperature:
        return {}
    # Values beyond the native int range necessarily cover the entire vocabulary.
    return dict(temperature=temperature, top_p=top_p, min_p=min_p,
                top_k=top_k if top_k < (1 << 31) else 0, seed=seed)


def prepare(codec, body, chat):
    if not isinstance(body, dict):
        raise ValueError("expected a JSON object")
    if any(k not in NATIVE_FIELDS and v is not None for k, v in body.items()):
        raise Unsupported("unsupported completion fields")
    sampling = sampling_fields(body)
    if (body.get("n") not in (None, 1) or body.get("logprobs") not in (None, False)
            or any(body.get(k) not in (None, 0) for k in ("frequency_penalty", "presence_penalty"))):
        raise Unsupported("expected one completion without penalties or logprobs")
    stops = body.get("stop")
    if stops is None:
        stops = []
    elif isinstance(stops, str):
        stops = [stops]
    if (not isinstance(stops, list) or len(stops) > 4 or
            any(not isinstance(x, str) or not 1 <= len(x) <= 256 for x in stops)):
        raise ValueError("expected up to four nonempty stop strings of at most 256 characters")
    for stop in stops:
        stop.encode()
    if body.get("tools") and (not chat or stops):
        raise Unsupported("function tools require chat without stop strings")
    if type(body.get("stream", False)) is not bool:
        raise ValueError("stream must be a boolean")
    options = body.get("stream_options") or {}
    if not isinstance(options, dict) or options.keys() - {"include_usage"}:
        raise Unsupported()
    limit = body.get("max_completion_tokens")
    if limit is None:
        limit = body.get("max_tokens")
    if limit is not None and type(limit) is not int:
        raise ValueError("invalid output limit")
    if limit is not None and not 1 <= limit <= MAX_OUTPUT:
        raise Unsupported(f"output limit must be between 1 and {MAX_OUTPUT}")
    ids = codec.prepare(body, chat)
    if not ids:
        raise ValueError("empty prompt")
    available = CAPACITY - 16 - len(ids)
    if limit is None:
        limit = min(32768, available)
    if not 1 <= limit <= available:
        raise Unsupported(f"prompt plus output must fit {CAPACITY - 16} tokens")
    return ids, limit, stops, sampling


def error(status, message):
    return web.json_response({"error": {"message": message, "code": status}}, status=status)


async def generate(request, alias, body, codec, worker, lane, ids, limit, stops, sampling):
    chat = request.path == CHAT
    streaming = body.get("stream", False)
    decoder = codec.stream(chat)
    tools = ToolDecoder(decoder, body["tools"]) if body.get("tools") else None
    decoder = StopDecoder(tools or decoder, stops)
    result = dict(id=("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
                  object=("chat.completion.chunk" if streaming else "chat.completion")
                  if chat else "text_completion", created=int(time.time()), model=alias)
    headers = {"X-Glimmer-Engine": worker.name}
    parts = {"content": [], "reasoning_content": []}
    start = time.monotonic()
    first = None
    count = 0
    response = None

    async def send(delta, finish=None):
        choice = dict(index=0, finish_reason=finish)
        if chat:
            choice["delta"] = delta
        else:
            choice["text"] = delta.get("content", "")
        await event(dict(result, choices=[choice]))

    async def event(payload):
        await response.write(b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n")

    async with worker.request(lane, ids, limit, sampling) as queue:
        if streaming:
            response = web.StreamResponse(headers={**headers, "Content-Type": "text/event-stream",
                                                   "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            await response.prepare(request)
            if chat:
                await send({"role": "assistant"})
        while True:
            try:
                row = await asyncio.wait_for(queue.get(), 10)
            except asyncio.TimeoutError:
                if response is not None:
                    await response.write(b": keepalive\n\n")
                continue
            if row is None or "error" in row or count + len(row["ids"]) > limit:
                if response is None:
                    raise Unavailable("Strata generation interrupted")
                await event({"error": {"message": "Strata generation interrupted", "code": 503}})
                await response.write_eof()
                return response
            if first is None:
                first = time.monotonic()
            try:
                if stops:
                    # Count through the matching token, even inside a speculative round.
                    deltas = []
                    for i, token in enumerate(row["ids"], 1):
                        count += 1
                        deltas.extend(decoder.feed([token], row["done"] and i == len(row["ids"])))
                        if decoder.stopped:
                            break
                else:
                    count += len(row["ids"])
                    deltas = decoder.feed(row["ids"], row["done"])
            except ValueError:
                if response is None:
                    return error(502, "invalid Strata output")
                await event({"error": {"message": "invalid Strata output", "code": 502}})
                await response.write_eof()
                return response
            for delta in deltas:
                if streaming:
                    await send(delta)
                else:
                    for key, value in delta.items():
                        if key in parts:
                            parts[key].append(value)
            if row["done"] or decoder.stopped:
                break

    finished = decoder.stopped or (row["ids"] and row["ids"][-1] in (200001, 200008))
    finish = "stop" if finished else "length"
    if tools and tools.calls:
        finish = "tool_calls"
    usage = dict(prompt_tokens=len(ids), completion_tokens=count, total_tokens=len(ids)+count)
    if streaming:
        await send({}, finish)
        if (body.get("stream_options") or {}).get("include_usage"):
            await event(dict(result, choices=[], usage=usage))
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response
    choice = dict(index=0, finish_reason=finish)
    content = "".join(parts["content"])
    if chat:
        choice["message"] = dict(role="assistant", content=content)
        if tools and tools.calls:
            choice["message"]["tool_calls"] = tools.calls
        if parts["reasoning_content"]:
            choice["message"]["reasoning_content"] = "".join(parts["reasoning_content"])
    else:
        choice["text"] = content
    elapsed = time.monotonic() - first
    timings = dict(prompt_n=len(ids), prompt_ms=1000*(first-start), predicted_n=count,
                   predicted_ms=1000*elapsed, predicted_per_second=max(count-1, 0)/max(1e-9, elapsed))
    return web.json_response(dict(result, choices=[choice], usage=usage, timings=timings), headers=headers)


def application(alias, codec, pool):
    app = web.Application(client_max_size=64 << 20)
    pending = 0

    async def status(request):
        worker = pool.worker
        healthy = worker is not None and worker.healthy
        if request.path == "/slots":
            return web.json_response([dict(id=i, is_processing=i not in pool.free) for i in range(SLOTS)])
        if request.path == "/v1/models":
            return web.json_response(dict(object="list", data=[dict(id=alias, object="model",
                                                                     created=0, owned_by="local")]))
        return web.json_response(dict(status="ok" if healthy else "offline", model=alias,
                                      backend=worker.name if worker else "offline",
                                      slots=SLOTS, context=CAPACITY, native_capacity=CAPACITY,
                                      concurrent_capacity=SHORT_CAPACITY),
                                 status=200 if healthy else 503)

    async def metrics(request):
        return web.Response(
            text=("# HELP glimmer_slots_busy Number of slots leased by active requests.\n"
                  "# TYPE glimmer_slots_busy gauge\n"
                  f"glimmer_slots_busy {SLOTS - len(pool.free)}\n"),
            headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"})

    async def handle(request):
        nonlocal pending
        if pending >= 64:
            return error(429, "Glimmer queue full")
        pending += 1
        try:
            try:
                body = json.loads(await request.read())
                if isinstance(body, dict) and body.get("model", alias) != alias:
                    return error(404, "unknown model")
                ids, limit, stops, sampling = await asyncio.to_thread(prepare, codec, body, request.path == CHAT)
            except Unsupported as exc:
                return error(400, str(exc) or "unsupported Strata option")
            except (ValueError, RecursionError):
                return error(400, "invalid Glimmer completion request")
            async with pool.lease(len(ids) + limit + 16) as (worker, lane):
                return await generate(request, alias, body, codec, worker, lane, ids, limit, stops, sampling)
        except (Unavailable, asyncio.TimeoutError, BrokenPipeError) as exc:
            print(f"Glimmer worker unavailable ({type(exc).__name__})", file=sys.stderr)
            return error(503, "Glimmer worker unavailable")
        finally:
            pending -= 1

    for route in ("/slots", "/health", "/v1/models"):
        app.router.add_get(route, status)
    for route in (CHAT, TEXT):
        app.router.add_post(route, handle)
    app.router.add_get("/metrics", metrics)
    return app


async def make_app(args):
    weights = HERE.parent / "strata-1e3cad12"
    codec = Codec(weights)
    pool = Pool(lambda: Native(HERE / "glimmer-resident", weights))
    app = application(args.model, codec, pool)

    async def lifetime(app):
        try:
            async with pool.lease():
                pass
            yield
        finally:
            await pool.close()

    app.cleanup_ctx.append(lifetime)
    return app


if __name__ == "__main__":
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=(STOCK, OPEN), required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    if (args.model == OPEN) != bool(os.environ.get("GLIMMER_EDIT")):
        parser.error("model alias and projection configuration disagree")
    web.run_app(make_app(args), host="127.0.0.1", port=args.port, access_log=None,
                handler_cancellation=True, shutdown_timeout=5)
