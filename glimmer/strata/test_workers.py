import asyncio
from types import SimpleNamespace
import unittest

from workers import CAPACITY, MAX_OUTPUT, SHORT_CAPACITY, Native, Pool, SLOTS


class PoolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.active = set()
        active = self.active

        class Stub:
            healthy = False

            name = "strata"

            async def start(self):
                if active:
                    raise AssertionError("two GPU owners")
                active.add(self.name)
                self.healthy = True

            async def close(self):
                active.remove(self.name)
                self.healthy = False

        self.pool = Pool(Stub)
        self.addAsyncCleanup(self.pool.close)

    async def test_recovery_waits_for_every_client(self):
        async def use():
            async with self.pool.lease() as (worker, _):
                self.assertEqual(self.active, {"strata"})
                self.assertTrue(worker.healthy)
                return worker

        async with self.pool.lease() as (original, _):
            async with self.pool.lease() as (same, _):
                self.assertIs(original, same)
                original.healthy = False
                first = asyncio.create_task(use())
                second = asyncio.create_task(use())
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertFalse(first.done())
            self.assertFalse(second.done())
            self.assertEqual(self.active, {"strata"})
        a, b = await asyncio.wait_for(asyncio.gather(first, second), timeout=2)
        self.assertIsNot(a, original)
        self.assertIs(a, b)

    async def test_all_lanes_disjoint_and_cancellation_releases_slot(self):
        entered = asyncio.Queue()

        async def hold():
            async with self.pool.lease() as (_, lane):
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

    async def test_wide_waits_for_all_lanes_and_blocks_later_short_until_cancelled(self):
        entered = asyncio.Queue()

        async def hold(required):
            async with self.pool.lease(required) as (worker, lane):
                entered.put_nowait((worker, lane))
                await asyncio.Event().wait()

        async with self.pool.lease(SHORT_CAPACITY) as (worker, _):
            async with self.pool.lease(SHORT_CAPACITY):
                wide = asyncio.create_task(hold(CAPACITY))
                short = asyncio.create_task(hold(SHORT_CAPACITY))
                await asyncio.sleep(0)
                self.assertTrue(entered.empty())
            await asyncio.sleep(0)
            self.assertTrue(entered.empty())
        self.assertEqual(await asyncio.wait_for(entered.get(), 2), (worker, 1))
        await asyncio.sleep(0)
        self.assertTrue(entered.empty())
        wide.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await wide
        self.assertEqual(await asyncio.wait_for(entered.get(), 2), (worker, 0))
        short.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await short
        self.assertEqual(self.pool.free, set(range(SLOTS)))

    async def test_cancelling_queued_wide_unblocks_shorts(self):
        async def use(required):
            async with self.pool.lease(required) as (_, lane):
                return lane

        async with self.pool.lease(SHORT_CAPACITY):
            wide = asyncio.create_task(use(SHORT_CAPACITY + 1))
            short = asyncio.create_task(use(SHORT_CAPACITY))
            await asyncio.sleep(0)
            self.assertFalse(wide.done())
            self.assertFalse(short.done())
            wide.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await wide
            self.assertEqual(await asyncio.wait_for(short, 2), 1)

    async def test_budget_includes_verifier_headroom(self):
        self.assertEqual(1 + MAX_OUTPUT + 16, CAPACITY)
        with self.assertRaises(ValueError):
            async with self.pool.lease(CAPACITY + 1):
                self.fail("oversize request admitted")
        self.assertFalse(self.active)

    async def test_cancelled_model_load_cannot_overlap_next_load(self):
        start = asyncio.Event()
        proceed = asyncio.Event()
        stub = self.pool.factory()
        original = stub.start

        async def slow():
            start.set()
            await proceed.wait()
            await original()

        stub.start = slow
        self.pool.factory = lambda: stub

        async def enter():
            async with self.pool.lease():
                self.assertEqual(self.active, {"strata"})

        first = asyncio.create_task(enter())
        await asyncio.wait_for(start.wait(), 2)
        first.cancel()
        second = asyncio.create_task(enter())
        await asyncio.sleep(0)
        self.assertFalse(second.done())
        proceed.set()
        with self.assertRaises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(second, 2)
        self.assertEqual(self.active, {"strata"})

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
        sampling = dict(temperature=.7, top_p=.9, min_p=.1, top_k=4, seed=-1)
        async with worker.request(2, [29], 1, sampling) as stream:
            self.assertEqual(await sent.get(), b'2 {"ids":[29],"max_tokens":1,"temperature":0.7,'
                                               b'"top_p":0.9,"min_p":0.1,"top_k":4,"seed":-1}\n')
            stdout.feed_data(b'{"lane":2,"ids":[666],"done":true}\n')
            self.assertEqual((await asyncio.wait_for(stream.get(), 2))["ids"], [666])
        stdout.feed_eof()
        await worker.reader
        self.assertFalse(worker.queues)


if __name__ == "__main__":
    unittest.main()
