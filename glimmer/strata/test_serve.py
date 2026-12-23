"""HTTP adapter checks with deterministic verifier rounds, no GPU."""
import asyncio
from contextlib import asynccontextmanager
import json
import unittest
from unittest.mock import Mock

from aiohttp.test_utils import AioHTTPTestCase

from serve import application, CHAT, TEXT, STOCK, prepare
from workers import Pool, CAPACITY
from messages import Codec
from test_messages import ByteTokens, MESSAGE, EOT


class AdapterTests(AioHTTPTestCase):
    async def get_application(self):
        self.codec = Codec.__new__(Codec)
        self.codec.tok = ByteTokens()
        self.codec.template = Mock()
        self.codec.template.render.return_value = "chat"
        self.codec.bos = "bos"
        self.pool = Pool(Mock())
        self.pool.worker = self
        self.name = "strata"
        self.healthy = True
        self.limits = []
        return application(STOCK, self.codec, self.pool)

    @asynccontextmanager
    async def request(self, lane, ids, limit, sampling):
        self.sampling = sampling
        self.limits.append((lane, limit))
        q = asyncio.Queue()
        for i in range(0, len(self.tokens), 8):
            q.put_nowait(dict(ids=self.tokens[i:i+8], done=i+8 >= len(self.tokens)))
        yield q

    async def test_sampling(self):
        self.tokens = [42]
        defaults = dict(temperature=.7, top_p=1., min_p=0., top_k=0, seed=0)
        custom = dict(temperature=2., top_p=.8, min_p=1., top_k=8, seed=-(1 << 63))
        for args, expected in [(dict(temperature=.7), defaults), (custom, custom),
                               (dict(custom, temperature=0), {}),
                               (dict(custom, temperature=None), {})]:
            response = await self.client.post(TEXT, json=dict(prompt="x", **args))
            self.assertEqual(response.status, 200)
            await response.read()
            self.assertEqual(self.sampling, expected)

    async def test_invalid_sampling(self):
        for field, values in dict(temperature=[True, "1", float("nan"), float("inf")],
                                  top_p=[0, 1.01, False], top_k=[-1, 1.5, True],
                                  min_p=[-.1, 2], seed=[1 << 63, -(1 << 63)-1, 1., False],
                                  frequency_penalty=[1], presence_penalty=[-1]).items():
            for value in values:
                response = await self.client.post(TEXT, json={"prompt": "x", field: value})
                self.assertEqual(response.status, 400, (field, value))
                await response.read()
        self.assertEqual(self.limits, [])

    async def test_no_fallback(self):
        for args in (dict(temperature=-.7), dict(response_format={"type": "json_object"}),
                     dict(stop=[""]), dict(prompt=[1]*16, max_tokens=CAPACITY-31)):
            response = await self.client.post(TEXT, json={"prompt": "x", **args})
            self.assertEqual(response.status, 400)
            self.assertTrue((await response.json())["error"]["message"])
        self.assertEqual((await self.client.get("/props")).status, 404)
        health = await (await self.client.get("/health")).json()
        self.assertEqual(health["context"], CAPACITY)
        self.assertEqual(health["backend"], "strata")
        self.assertEqual(self.limits, [])
        self.pool.factory.assert_not_called()
        self.assertEqual(prepare(self.codec, dict(prompt=[1]*(CAPACITY-17)), False)[1], 1)

    async def test_wide_then_short(self):
        self.tokens = [42]
        for body in (dict(prompt=[28], max_tokens=CAPACITY-17),
                     dict(prompt=[28]*65536, max_tokens=1), dict(prompt=[28])):
            response = await self.client.post(TEXT, json=body)
            self.assertEqual(response.status, 200)
            await response.read()
        self.assertEqual(self.limits, [(1, CAPACITY-17), (1, 1), (0, 32768)])
        self.pool.factory.assert_not_called()

    async def test_stop_mid_round(self):
        self.tokens = list(b"visibleSTOPextra trailing")
        for stream in (False, True):
            response = await self.client.post(TEXT, json=dict(prompt="x", stop="STOP", stream=stream,
                                                              stream_options=dict(include_usage=True)))
            self.assertEqual(response.headers["X-Glimmer-Engine"], "strata")
            if stream:
                chunks = [json.loads(line[6:]) for line in (await response.text()).splitlines()
                          if line.startswith("data: {")]
                choices = [c for chunk in chunks for c in chunk["choices"]]
                self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 11)
            else:
                choices = (await response.json())["choices"]
            self.assertEqual("".join(c["text"] for c in choices), "visible")
            self.assertEqual(choices[-1]["finish_reason"], "stop")
            self.assertTrue(self.pool.idle.is_set())

    async def test_tool_call(self):
        self.tokens = [*b" to=ping", MESSAGE, *b'<atem:function_calls><atem:invoke name="ping">'
                       b'</atem:invoke></atem:function_calls>', EOT]
        body = dict(messages=[dict(role="user", content="ping")],
                    tools=[dict(type="function", function=dict(name="ping"))])
        for stream in (False, True):
            response = await self.client.post(CHAT, json=dict(body, stream=stream))
            if stream:
                choices = [json.loads(line[6:])["choices"][0] for line in (await response.text()).splitlines()
                           if line.startswith("data: {")]
                call, = choices[-2]["delta"]["tool_calls"]
                self.assertEqual(call["index"], 0)
            else:
                choices = (await response.json())["choices"]
                call, = choices[0]["message"]["tool_calls"]
                self.assertNotIn("index", call)
            self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
            self.assertEqual(call["function"], dict(name="ping", arguments="{}"))


if __name__ == "__main__":
    unittest.main()
