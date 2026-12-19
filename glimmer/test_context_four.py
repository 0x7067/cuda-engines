import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from unittest.mock import patch

import context_four as bench


def mock_request(port, route, body):
    if route == "apply-template":
        return {"prompt": "user " + body["messages"][0]["content"] + " assistant"}
    if route == "tokenize":
        return {"tokens": list(body["content"].encode())}
    raise AssertionError(route)


def event(req, timeout):
    data = json.loads(req.data)
    length, slot = len(data["prompt"]), data["id_slot"]
    cached = length - bench.TAIL if data["cache_prompt"] else 0
    times = dict(cache_n=cached, prompt_n=length-cached, predicted_n=1)
    codes = bench.re.findall(r"\b[0-9a-f]{10}\b", bytes(data["prompt"]).decode())
    result = dict(timings=times, id_slot=slot, truncated=False, tokens_evaluated=length, stop_type="eos")
    now = bench.time.monotonic()
    return now, now+1, " to=user<|message|>" + " ".join(codes), result


class ContextFourTest(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(bench.options([]).prompt_tokens, 4096)
        full = bench.options(["--full"])
        self.assertEqual(full.prompt_tokens * full.slots, 1040000)
        self.assertLess(full.slots * (full.prompt_tokens + full.tokens), full.ctx)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.options(["--prompt-tokens", "262144"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.options(["--full", "--tokens", "2144"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.options(["--compare-serial", "--four", "tensor", "--reference-binary", "/legacy"])

    @patch.object(bench.engine, "request", side_effect=mock_request)
    def test_full_ledger(self, request):
        codes = ["cafebeef01", "badcab0102", "eab1ef7352"]
        args = bench.options(["--full"])
        ids = bench.ledger(args, 0, codes)
        self.assertEqual(len(ids), args.prompt_tokens)
        text = bytes(ids).decode()
        for i, code in enumerate(codes):
            self.assertEqual(text.count(code), 1)
            self.assertLess(abs(text.index(code) - i*len(ids)/2), 256)
        self.assertEqual(bench.ledger(args, 0, codes), ids)
        self.assertNotEqual(bench.ledger(args, 1, codes), ids)

    def test_stream(self):
        events = [b": ping\n", b'data: {"prompt_progress":{},"tokens":[0]}\n',
                  b'data: {"content":"abc","stop":false}\n', b'data: {"stop":true}\n']
        with patch.object(bench.urllib.request, "urlopen", return_value=io.BytesIO(b"".join(events))) as http, \
             patch.object(bench.time, "monotonic", side_effect=[10, 20]):
            self.assertEqual(bench.stream("local", 4000), (10, 20, "abc", {"stop": True}))
            http.assert_called_once_with("local", timeout=4000)
        for bad in [b'data: {"error":"failure"}\n', b'data: {"content":"abc"}\n',
                    b'data: [DONE]\n', b'data: {"stop":true}\n']:
            with patch.object(bench.urllib.request, "urlopen", return_value=io.BytesIO(bad)), \
                 self.assertRaises(RuntimeError):
                bench.stream("local", 1000)

    def test_score_only_final(self):
        analysis = " to=self<|message|>cafebeef01<|eom|>"
        self.assertEqual(bench.final_codes(analysis), [])
        text = analysis + "<|start|>assistant to=user<|message|>0abc0dfa36<|eot|>"
        self.assertEqual(bench.final_codes(text), ["0abc0dfa36"])
        self.assertEqual(bench.final_codes(" to=user<|message|>0abc0dfa361"), [])

    @patch.dict(os.environ, {})
    @patch.object(bench.engine, "server", return_value=nullcontext())
    def test_serial_snapshots(self, server):
        for mismatch in (True, False):
            args = bench.options(["--compare-serial"])
            args.reference_sha256 = "a"*64
            actions = []

            def request(port, route, body):
                if not route.startswith("slots/"):
                    return mock_request(port, route, body)
                slot = int(route.split("/")[1][0])
                actions.append((slot, route.split("=")[1]))
                self.assertEqual(body["filename"], f"ledger-{slot}.bin")
                return dict(id_slot=slot, n_saved=4032, n_restored=4032)

            def collect(req, timeout, output):
                output.append(1 if mismatch and len(actions) > 4 else 2)
                return event(req, timeout)

            out = io.StringIO()
            with tempfile.TemporaryDirectory() as cache, patch.object(bench.engine, "CACHE", Path(cache)), \
                 patch.object(bench, "stream", side_effect=collect), patch.object(bench.engine, "request", side_effect=request), \
                 redirect_stderr(io.StringIO()), redirect_stdout(out):
                self.assertEqual(bench.run(args), int(mismatch))
                self.assertEqual(list(Path(cache).iterdir()), [])
            self.assertEqual(actions, [(i, action) for action in ("save", "restore") for i in range(4)])
            self.assertEqual(json.loads(out.getvalue())["reference"]["matches"], [not mismatch]*4)

    @patch.dict(os.environ, {})
    @patch.object(bench.engine, "server", return_value=nullcontext())
    @patch.object(bench.engine, "request", side_effect=mock_request)
    def test_residency_overlap_and_retrieval(self, request, server):
        for failure in ["", "serial", "wrong", "cache"]:
            def mock_stream(req, timeout, ids):
                first, end, text, result = event(req, timeout)
                if result["id_slot"] == 0:
                    if failure == "serial":
                        first += 2
                        end += 2
                    if failure == "wrong":
                        text += " 1122334455"
                    if failure == "cache":
                        result["timings"]["cache_n"] = 0
                return first, end, text, result

            out = io.StringIO()
            with patch.object(bench, "stream", side_effect=mock_stream), \
                 redirect_stderr(io.StringIO()), redirect_stdout(out):
                if failure == "cache":
                    with self.assertRaisesRegex(RuntimeError, "unexpected prompt"):
                        bench.run(bench.options([]))
                    continue
                self.assertEqual(bench.run(bench.options([])), int(bool(failure)))
            result = json.loads(out.getvalue())
            self.assertEqual(len({code for session in result["expected"] for code in session}), 12)
            self.assertEqual(result["exact"], [failure != "wrong", True, True, True])
            self.assertEqual(result["answers"]["decode_overlap_s"] > 0, failure != "serial")


if __name__ == "__main__":
    unittest.main()
