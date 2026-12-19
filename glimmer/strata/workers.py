"""Exclusive ownership of the RTX 3090 and per-request Strata streams."""
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import os
from pathlib import Path
import sys


SLOTS = 8
CAPACITY = 65536
CONTEXT = 1_048_576
MAX_OUTPUT = 32768


class Unavailable(Exception):
    pass


async def spawn(cmd, *, stdio):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("GLIMMER_") and k not in ("LLAMA_API_TOKEN", "LLAMA_API_KEY")}
    if os.environ.get("GLIMMER_EDIT"):
        env["GLIMMER_EDIT"] = os.environ["GLIMMER_EDIT"]
    env["OMP_NUM_THREADS"] = "6"
    channel = asyncio.subprocess.PIPE if stdio else asyncio.subprocess.DEVNULL
    # A parent death signal also covers an abrupt llama-swap eviction.
    return await asyncio.create_subprocess_exec(
        sys.executable, "-IS", str(Path(__file__).resolve()), str(os.getpid()), *cmd,
        stdin=channel, stdout=channel, env=env)


async def stop(proc):
    if proc.returncode is None:
        with suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=10)
        except asyncio.TimeoutError:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()


class Native:
    name = "strata"

    def __init__(self, binary, model):
        self.cmd = [binary, model, "--resident"]
        self.process = None
        self.reader = None
        self.queues = {}
        self.done = {}

    async def start(self):
        self.process = await spawn(self.cmd, stdio=True)
        line = await asyncio.wait_for(self.process.stdout.readline(), timeout=300)
        if not line:
            raise Unavailable("Strata exited during load")
        config = json.loads(line)
        if (config.get("ready"), config.get("slots"), config.get("capacity")) != (True, SLOTS, CAPACITY):
            raise Unavailable("Invalid Strata handshake")
        self.reader = asyncio.create_task(self._read())

    @property
    def healthy(self):
        return self.process is not None and self.process.returncode is None and (
            self.reader is not None and not self.reader.done())

    async def _read(self):
        try:
            while line := await self.process.stdout.readline():
                row = json.loads(line)
                lane = row["lane"]
                if lane not in self.queues or self.done[lane].is_set():
                    raise ValueError("unexpected lane")
                if (not isinstance(row["ids"], list) or len(row["ids"]) > 16 or
                        not all(type(i) is int and 0 <= i < 202048 for i in row["ids"]) or
                        type(row["done"]) is not bool or not (row["ids"] or row["done"])):
                    raise ValueError("invalid round")
                if row["done"]:
                    self.done[lane].set()
                self.queues[lane].put_nowait(row)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            print(f"Invalid Strata response ({type(exc).__name__})", file=sys.stderr)
            await stop(self.process)
        finally:
            for lane, queue in self.queues.items():
                self.done[lane].set()
                queue.put_nowait(None)

    @asynccontextmanager
    async def request(self, lane, ids, limit):
        if not self.healthy or lane in self.queues:
            raise Unavailable("Strata worker unavailable")
        queue = self.queues[lane] = asyncio.Queue()
        done = self.done[lane] = asyncio.Event()
        writer = self.process.stdin
        try:
            body = json.dumps(dict(ids=ids, max_tokens=limit), separators=(",", ":"))
            writer.write(f"{lane} {body}\n".encode())
            await writer.drain()
            yield queue
        finally:
            # Keep the lane reserved until the native loop acknowledges cancellation.
            try:
                if not done.is_set() and self.healthy:
                    writer.write(f"{lane} cancel\n".encode())
                    await writer.drain()
                    await asyncio.wait_for(done.wait(), timeout=30)
            except (asyncio.TimeoutError, ConnectionError):
                await stop(self.process)
            finally:
                del self.queues[lane], self.done[lane]

    async def close(self):
        if self.process:
            await stop(self.process)
        if self.reader:
            await self.reader


class GGUF:
    name = "gguf"

    def __init__(self, binary, model, alias, port, http):
        self.http = http
        self.process = None
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = [binary, "--host", "127.0.0.1", "--port", str(port), "-m", model,
                    "-a", alias, "-ngl", "999", "-np", str(SLOTS), "--kv-unified",
                    "--kv-unified-preempt", "--cont-batching", "-c", str(CONTEXT),
                    "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--fit", "off",
                    "--no-ui", "-ub", "512", "-b", "2048", "--threads-http", "16",
                    "--timeout", "14400", "--sse-ping-interval", "10"]

    async def start(self):
        from aiohttp import ClientError
        import socket
        # Never route a request to an unrelated listener.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", int(self.cmd[4])))
        self.process = await spawn(self.cmd, stdio=False)
        async with asyncio.timeout(300):
            while self.healthy:
                try:
                    async with self.http.get(self.url + "/health", timeout=2) as response:
                        if response.status == 200:
                            return
                except (ClientError, asyncio.TimeoutError):
                    pass
                await asyncio.sleep(0.2)
        raise Unavailable("GGUF exited during load")

    @property
    def healthy(self):
        return self.process is not None and self.process.returncode is None

    async def close(self):
        if self.process:
            await stop(self.process)


class Pool:
    """FIFO admission. A pending switch prevents new leases on the old model."""

    def __init__(self, factories):
        self.factories = factories
        self.worker = None
        self.gate = asyncio.Lock()
        self.idle = asyncio.Event()
        self.idle.set()
        self.free = set(range(SLOTS))
        self.available = asyncio.Semaphore(SLOTS)
        self.switching = False

    async def _switch(self, name):
        await self.idle.wait()
        self.switching = True
        try:
            await self.close()
            worker = self.factories[name]()
            try:
                await worker.start()
            except BaseException:
                await worker.close()
                raise
            self.worker = worker
            print(f"Glimmer ready on {name}", file=sys.stderr, flush=True)
        finally:
            self.switching = False

    @asynccontextmanager
    async def lease(self, name):
        async with self.gate:
            if not self.worker or self.worker.name != name or not self.worker.healthy:
                # A client going away must not leave a half-loaded engine on the GPU.
                await self.idle.wait()
                task = asyncio.create_task(self._switch(name))
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    await task
                    raise
            await self.available.acquire()
            lane = min(self.free)
            self.free.remove(lane)
            self.idle.clear()
        try:
            yield self.worker, lane
        finally:
            self.free.add(lane)
            self.available.release()
            if len(self.free) == SLOTS:
                self.idle.set()

    async def close(self):
        if self.worker:
            await self.worker.close()
            self.worker = None


if __name__ == "__main__":
    # Execute in a fresh interpreter, not a Python preexec_fn after threads start.
    import ctypes
    import signal
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != int(sys.argv[1]):
        sys.exit(1)
    os.execv(sys.argv[2], sys.argv[2:])
