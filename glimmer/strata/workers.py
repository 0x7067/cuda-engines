"""Exclusive ownership of the RTX 3090 and per-request Strata streams."""
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import os
from pathlib import Path
import sys


SLOTS = 8
SHORT_CAPACITY = 65_536
CAPACITY = 1_048_576
MAX_OUTPUT = CAPACITY - 17  # One prompt token and 16 verifier positions.
WIDE_LANE = 1


class Unavailable(Exception):
    pass


async def spawn(cmd):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("GLIMMER_") and k not in ("LLAMA_API_TOKEN", "LLAMA_API_KEY")}
    if os.environ.get("GLIMMER_EDIT"):
        env["GLIMMER_EDIT"] = os.environ["GLIMMER_EDIT"]
    env["OMP_NUM_THREADS"] = "6"
    # A parent death signal also covers an abrupt llama-swap eviction.
    return await asyncio.create_subprocess_exec(
        sys.executable, "-IS", str(Path(__file__).resolve()), str(os.getpid()), *cmd,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, env=env)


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
        self.process = await spawn(self.cmd)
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
    async def request(self, lane, ids, limit, sampling=None):
        if not self.healthy or lane in self.queues:
            raise Unavailable("Strata worker unavailable")
        queue = self.queues[lane] = asyncio.Queue()
        done = self.done[lane] = asyncio.Event()
        writer = self.process.stdin
        try:
            body = json.dumps(dict(ids=ids, max_tokens=limit, **(sampling or {})), separators=(",", ":"))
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


class Pool:
    """Share one resident worker and drain outstanding leases before recovery."""

    def __init__(self, factory):
        self.factory = factory
        self.worker = None
        self.gate = asyncio.Lock()
        self.idle = asyncio.Event()
        self.idle.set()
        self.free = set(range(SLOTS))
        self.available = asyncio.Event()
        self.available.set()
        self.loading = False

    async def _load(self):
        self.loading = True
        try:
            await self.close()
            worker = self.factory()
            try:
                await worker.start()
            except BaseException:
                await worker.close()
                raise
            self.worker = worker
            print(f"Glimmer ready on {worker.name}", file=sys.stderr, flush=True)
        finally:
            self.loading = False

    @asynccontextmanager
    async def lease(self, required=0):
        if not 0 <= required <= CAPACITY:
            raise ValueError("invalid Strata context budget")
        wide = required > SHORT_CAPACITY
        # asyncio.Lock is FIFO. Hold it through admission so later short requests
        # cannot starve a wide request while the existing leases drain.
        async with self.gate:
            await (self.idle if wide else self.available).wait()
            if not self.worker or not self.worker.healthy:
                await self.idle.wait()
                # A disconnected client must not strand a partial load on the GPU.
                task = asyncio.create_task(self._load())
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    await task
                    raise
            lane = WIDE_LANE if wide else min(self.free)
            self.free.remove(lane)
            self.idle.clear()
            if wide or not self.free:
                self.available.clear()
        try:
            yield self.worker, lane
        finally:
            self.free.add(lane)
            self.available.set()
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
