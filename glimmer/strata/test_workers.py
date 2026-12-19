import asyncio
from types import SimpleNamespace
import unittest

from workers import Native, Pool, SLOTS


class PoolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.active = set()
        active = self.active

        class Stub:
            healthy = False

            def __init__(self, name):
                self.name = name

            async def start(self):
                if active:
                    raise AssertionError("two GPU owners")
                active.add(self.name)
                self.healthy = True

            async def close(self):
                active.remove(self.name)
                self.healthy = False

        self.pool = Pool({name: lambda n=name: Stub(n) for name in ("strata", "gguf")})
        self.addAsyncCleanup(self.pool.close)

    async def test_fifo_switch_waits_for_every_client(self):
        order = []

        async def use(name):
            async with self.pool.lease(name) as (worker, _):
                self.assertEqual(self.active, {name})
                self.assertEqual(worker.name, name)
                order.append(name)

        async with self.pool.lease("strata"):
            async with self.pool.lease("strata"):
                swap = asyncio.create_task(use("gguf"))
                after = asyncio.create_task(use("strata"))
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertEqual(order, [])
            self.assertEqual(self.active, {"strata"})
        await asyncio.wait_for(asyncio.gather(swap, after), timeout=2)
        self.assertEqual(order, ["gguf", "strata"])

    async def test_all_lanes_disjoint_and_cancellation_releases_slot(self):
        entered = asyncio.Queue()

        async def hold():
            async with self.pool.lease("strata") as (_, lane):
                entered.put_nowait(lane)
                await asyncio.Event().wait()

        jobs = [asyncio.create_task(hold()) for _ in range(SLOTS+1)]
        try:
            lanes = [await asyncio.wait_for(entered.get(), 2) for _ in range(SLOTS)]
            self.assertEqual(sorted(lanes), list(range(SLOTS)))
            self.assertTrue(entered.empty())
            jobs[3].cancel()
            self.assertEqual(await asyncio.wait_for(entered.get(), 2), lanes[3])
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
        self.assertTrue(self.pool.idle.is_set())

    async def test_cancelled_model_load_cannot_overlap_next_load(self):
        start = asyncio.Event()
        proceed = asyncio.Event()
        stub = self.pool.factories["strata"]()
        original = stub.start

        async def slow():
            start.set()
            await proceed.wait()
            await original()

        stub.start = slow
        self.pool.factories["strata"] = lambda: stub

        async def enter(name):
            async with self.pool.lease(name):
                self.assertEqual(self.active, {name})

        first = asyncio.create_task(enter("strata"))
        await asyncio.wait_for(start.wait(), 2)
        first.cancel()
        second = asyncio.create_task(enter("gguf"))
        await asyncio.sleep(0)
        self.assertFalse(second.done())
        proceed.set()
        with self.assertRaises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(second, 2)
        self.assertEqual(self.active, {"gguf"})

    async def test_cancel_waits_for_terminal_line_before_reuse(self):
        sent = asyncio.Queue()
        stdout = asyncio.StreamReader()
        stdin = SimpleNamespace(write=sent.put_nowait, drain=lambda: asyncio.sleep(0))
        worker = Native("runner", "weights")
        worker.process = SimpleNamespace(stdin=stdin, stdout=stdout, returncode=None)
        worker.reader = asyncio.create_task(worker._read())

        async def generate():
            async with worker.request(2, [28], 1) as stream:
                await stream.get()

        req = asyncio.create_task(generate())
        self.assertEqual(await sent.get(), b'2 {"ids":[28],"max_tokens":1}\n')
        req.cancel()
        self.assertEqual(await asyncio.wait_for(sent.get(), 2), b"2 cancel\n")
        self.assertIn(2, worker.queues)
        stdout.feed_data(b'{"lane":2,"ids":[],"done":true,"error":"cancelled"}\n')
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(req, 2)
        async with worker.request(2, [29], 1) as stream:
            stdout.feed_data(b'{"lane":2,"ids":[666],"done":true}\n')
            self.assertEqual((await asyncio.wait_for(stream.get(), 2))["ids"], [666])
        stdout.feed_eof()
        await worker.reader
        self.assertFalse(worker.queues)


if __name__ == "__main__":
    unittest.main()
