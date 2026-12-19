"""Loopback OpenAI adapter for one llama-swap Glimmer profile."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
import time
import uuid

from aiohttp import ClientError, ClientSession, ClientTimeout, web

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from messages import Codec, Unsupported
from workers import CAPACITY, CONTEXT, MAX_OUTPUT, SLOTS, GGUF, Native, Pool, Unavailable


STOCK = "muse-glimmer-1.5-30b"
OPEN = STOCK + "-uncensored"
CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"
NATIVE_FIELDS = {
    "model", "messages", "prompt", "temperature", "stream", "stream_options",
    "max_tokens", "max_completion_tokens", "n", "user", "reasoning_effort",
    "seed", "top_p", "frequency_penalty", "presence_penalty", "stop", "tools",
    "tool_choice", "logprobs", "response_format", "parallel_tool_calls",
}


def prepare(codec, body, chat):
    """Preserve unsupported semantics by handing the original payload to llama.cpp."""
    if not isinstance(body, dict):
        raise ValueError("expected a JSON object")
    if (any(k not in NATIVE_FIELDS and v is not None for k, v in body.items())
            or body.get("temperature") not in (None, 0) or body.get("top_p") not in (None, 1)
            or body.get("n") not in (None, 1)
            or any(body.get(k) for k in ("frequency_penalty", "presence_penalty", "stop",
                                         "tools", "tool_choice", "logprobs", "response_format"))):
        raise Unsupported()
    if type(body.get("stream", False)) is not bool:
        raise ValueError("stream must be a boolean")
    options = body.get("stream_options") or {}
    if not isinstance(options, dict) or options.keys() - {"include_usage"}:
        raise Unsupported()
    limit = body.get("max_completion_tokens")
    if limit is None:
        limit = body.get("max_tokens")
    if limit is None:
        limit = MAX_OUTPUT
    if type(limit) is not int:
        raise ValueError("invalid output limit")
    if not 1 <= limit <= MAX_OUTPUT:
        raise Unsupported()
    ids = codec.prepare(body, chat)
    if not ids:
        raise ValueError("empty prompt")
    if len(ids) + limit + 16 > CAPACITY:
        raise Unsupported()
    return ids, limit


def error(status, message):
    return web.json_response({"error": {"message": message, "code": status}}, status=status)


async def generate(request, alias, body, codec, worker, lane, ids, limit):
    chat = request.path == CHAT
    streaming = body.get("stream", False)
    decoder = codec.stream(chat)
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

    async with worker.request(lane, ids, limit) as queue:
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
            count += len(row["ids"])
            for delta in decoder.feed(row["ids"], row["done"]):
                if streaming:
                    await send(delta)
                else:
                    for key, value in delta.items():
                        parts[key].append(value)
            if row["done"]:
                break

    finish = "stop" if row["ids"] and row["ids"][-1] in (200001, 200008) else "length"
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
        if parts["reasoning_content"]:
            choice["message"]["reasoning_content"] = "".join(parts["reasoning_content"])
    else:
        choice["text"] = content
    elapsed = time.monotonic() - first
    timings = dict(prompt_n=len(ids), prompt_ms=1000*(first-start), predicted_n=count,
                   predicted_ms=1000*elapsed, predicted_per_second=max(count-1, 0)/max(1e-9, elapsed))
    return web.json_response(dict(result, choices=[choice], usage=usage, timings=timings), headers=headers)


async def forward(request, worker, data):
    # The worker is private. Never propagate proxy credentials to its HTTP server.
    async with worker.http.request(request.method, worker.url + request.raw_path,
                                   headers={"Content-Type": "application/json"},
                                   data=data, allow_redirects=False) as upstream:
        response = web.StreamResponse(status=upstream.status, headers={
            "Content-Type": upstream.headers.get("Content-Type", "application/json"),
            "X-Glimmer-Engine": worker.name, "Cache-Control": "no-cache",
        })
        await response.prepare(request)
        try:
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
        except ClientError:
            # The HTTP status is already committed. An incomplete stream must fail.
            response.force_close()
            raise ConnectionError("GGUF stream interrupted") from None
        await response.write_eof()
        return response


def application(alias, codec, pool):
    app = web.Application(client_max_size=64 << 20)
    pending = 0

    async def status(request):
        worker = pool.worker
        healthy = pool.switching or (worker is not None and worker.healthy)
        if request.path == "/slots":
            return web.json_response([dict(id=i, is_processing=i not in pool.free) for i in range(SLOTS)])
        if request.path == "/v1/models":
            return web.json_response(dict(object="list", data=[dict(id=alias, object="model",
                                                                     created=0, owned_by="local")]))
        return web.json_response(dict(status="ok" if healthy else "offline", model=alias,
                                      backend=worker.name if worker else "switching",
                                      slots=SLOTS, context=CONTEXT, native_capacity=CAPACITY),
                                 status=200 if healthy else 503)

    async def metrics(request):
        # The sidecar scrapes every configured worker port even when Strata
        # is serving. Acquiring a GGUF lease here would evict it every 15 s.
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
            data = await request.read()
            use_native = False
            if request.path in (CHAT, TEXT):
                try:
                    body = json.loads(data)
                    if isinstance(body, dict) and body.get("model", alias) != alias:
                        return error(404, "unknown model")
                    ids, limit = await asyncio.to_thread(prepare, codec, body, request.path == CHAT)
                    use_native = True
                except Unsupported:
                    pass
                except (ValueError, RecursionError):
                    return error(400, "invalid Glimmer completion request")
            async with pool.lease("strata" if use_native else "gguf") as (worker, lane):
                if use_native:
                    return await generate(request, alias, body, codec, worker, lane, ids, limit)
                return await forward(request, worker, data)
        except (Unavailable, ClientError, asyncio.TimeoutError, BrokenPipeError) as exc:
            print(f"Glimmer worker unavailable ({type(exc).__name__})", file=sys.stderr)
            return error(503, "Glimmer worker unavailable")
        finally:
            pending -= 1

    for route in ("/slots", "/health", "/v1/models"):
        app.router.add_get(route, status)
    for route in (CHAT, TEXT, "/v1/responses", "/v1/messages", "/v1/messages/count_tokens",
                  "/completion", "/completions", "/tokenize", "/detokenize", "/apply-template"):
        app.router.add_post(route, handle)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/props", handle)
    return app


async def make_app(args):
    weights = HERE.parent / "strata-1e3cad12"
    codec = Codec(weights)
    http = ClientSession(timeout=ClientTimeout(total=None, sock_connect=10, sock_read=14400))
    pool = Pool({
        "strata": lambda: Native(HERE / "glimmer-resident", weights),
        "gguf": lambda: GGUF(HERE.parent / "glimmer-cuda-b16ba4329bc6",
                             HERE.parent / "target-ded20b3bb3e9.gguf", args.model, args.port+1, http),
    })
    app = application(args.model, codec, pool)

    async def lifetime(app):
        try:
            async with pool.lease("strata"):
                pass
            yield
        finally:
            await pool.close()
            await http.close()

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
