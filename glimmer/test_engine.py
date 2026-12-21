import io
import os
import json
import unittest
from contextlib import nullcontext, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import engine
import decode
import verify_rows
import verify_pool


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(ctx=32768, port=18986, kv="f16", tokens=3,
                                    chat=False, repeats=2, sweep=[15])

    def test_trace(self):
        log = "startup\nGLTRACE 0 0 0 -1 2 6.5 3 6\nGLTRACE 1 2 0 3 4 7 3 6\n"
        rows = verify_rows.parse(log, [2, 4])
        ref = [rows[0], dict(rows[1], token=3, score=8)]
        self.assertEqual(verify_rows.compare(ref, rows), dict(block=1, rejected=1, logit=1, token=1))
        for invalid in ["", log.replace("1 2 0", "3 2 0"), log.replace("4 7", "5 7"), log.replace("6.5", "nan")]:
            with self.assertRaises(ValueError):
                verify_rows.parse(invalid, [2, 4])

    def test_profiles(self):
        target = engine.command(self.args, 0)
        draft = engine.command(self.args, 15)
        self.assertEqual(target, draft[:len(target)])
        self.assertNotIn("--model-draft", target)
        self.assertEqual(draft[draft.index("--spec-type")+1], "draft-dflash2")
        self.assertEqual(draft[draft.index("--spec-draft-n-max")+1], "15")
        self.assertTrue(draft[draft.index("--model-draft")+1].endswith("dflash-" + engine.TARGET))

    def test_shared(self):
        self.args.slots, self.args.ctx, self.args.kv = 8, 1048576, "q4_0"
        cmd = engine.command(self.args, 0)
        for flag, value in [("-np", "8"), ("-c", "1048576"), ("-ctk", "q4_0"), ("-ctv", "q4_0")]:
            self.assertEqual(cmd[cmd.index(flag)+1], value)
        self.assertIn("--kv-unified", cmd)
        self.assertIn("--cont-batching", cmd)

    def run_pair(self, last, drafted=16):
        regular = ([1, 2, 3], {"predicted_per_second": 20})
        spec = ([1, 2, 3], {"predicted_per_second": 50, "draft_n": drafted})
        runs = [regular, regular, regular, spec, spec, (last, spec[1])]
        output = io.StringIO()
        with patch.object(engine, "PROMPTS", {"one": "a"}), \
             patch.object(engine, "server", return_value=nullcontext()), \
             patch.object(engine, "generate", side_effect=runs), redirect_stdout(output):
            status = engine.bench(self.args)
        return status, json.loads(output.getvalue().splitlines()[-1])["parity"]

    def test_all_repeats_checked(self):
        self.assertEqual(self.run_pair([1, 2, 3]), (0, "EXACT"))
        self.assertEqual(self.run_pair([1, 0, 3]), (1, "DIFF@1"))

    def test_missing_drafts(self):
        with self.assertRaisesRegex(RuntimeError, "No speculative"):
            self.run_pair([1, 2, 3], 0)

    def test_lookup_can_propose(self):
        # See proofs/GlimmerLookup.lean and common_ngram_simple_draft.
        for flags in decode.PROFILES.values():
            if "ngram-simple" in flags:
                n = int(flags[flags.index("--spec-ngram-simple-size-n") + 1])
                m = int(flags[flags.index("--spec-ngram-simple-size-m") + 1])
                self.assertGreaterEqual(m, n)
                self.assertGreater(n, 0)

    def test_decode_profiles(self):
        self.args.tokens = 2
        self.args.slots = 8
        self.args.uncensored = False
        self.args.profiles = ["ngram"]
        self.args.prompts = ["code"]
        props = {"default_generation_settings": {"params": {"backend_sampling": False}}}
        for last, drafted, expected in [([1, 2], 1, 0), ([1, 3], 1, 1), ([1, 2], 0, 1)]:
            target = ([1, 2], {"predicted_per_second": 20})
            trial = {"predicted_per_second": 30, "draft_n": drafted}
            runs = [None, target, target, None, ([1, 2], trial), (last, trial)]
            with patch.object(engine, "server", return_value=nullcontext()), \
                 patch.object(engine, "request", return_value=props), \
                 patch.object(engine, "generate", side_effect=runs), redirect_stdout(io.StringIO()):
                self.assertEqual(decode.compare(self.args), expected)
            self.assertIn("ngram-simple", engine.command(self.args, 0))

    @patch.dict(os.environ, {"GLIMMER_MMVQ": "1"})
    def test_pair_profile(self):
        self.args.profiles = ["df2"]
        self.args.prompts = ["code"]
        self.args.pair = True
        self.args.slots = 8
        self.args.uncensored = False
        flags = []

        def capture(args, draft):
            flags.append((draft, "GLIMMER_PAIR" in os.environ, "GLIMMER_MMVQ" in os.environ))
            return nullcontext()

        props = {"default_generation_settings": {"params": {"backend_sampling": False}}}
        run = ([1, 2, 3], {"predicted_per_second": 20, "draft_n": 1})
        with patch.object(engine, "server", side_effect=capture), \
             patch.object(engine, "request", return_value=props), \
             patch.object(engine, "generate", return_value=run), redirect_stdout(io.StringIO()):
            self.assertEqual(decode.compare(self.args), 0)
        self.assertEqual(flags, [(0, False, False), (2, True, False)])

    @patch.dict(os.environ, {})
    def test_pool(self):
        self.args.clients = 2
        self.args.uncensored = False
        for changed in [False, True]:
            def generate(args, prompt, count):
                token = int(changed and "GLIMMER_PAIR" in os.environ)
                return [token]*count, {"draft_n": 1}

            with patch.object(engine, "server", return_value=nullcontext()), \
                 patch.object(engine, "generate", side_effect=generate), redirect_stdout(io.StringIO()):
                self.assertEqual(verify_pool.run(self.args), int(changed))

    @patch.dict(os.environ, {"GLIMMER_GREEDY_BENCH": "1", "GLIMMER_EDIT": "stale"})
    def test_shared_sampled_serving(self):
        with patch("sys.argv", ["engine.py", "serve", "--slots", "3", "--draft", "7",
                                "--ctx", "393216", "--kv", "q4_0"]), \
             patch.object(engine, "check_gpu"), patch.object(os, "execv") as launch:
            engine.main()
        cmd = launch.call_args.args[1]
        self.assertEqual(cmd[cmd.index("--spec-type")+1], "draft-dflash2")
        self.assertIn("--kv-unified", cmd)
        self.assertNotIn("GLIMMER_GREEDY_BENCH", os.environ)
        self.assertNotIn("GLIMMER_EDIT", os.environ)

    @patch.dict(os.environ, {"GLIMMER_TRACE": "1", "GLIMMER_MMVQ": "1"})
    def test_serve_pair(self):
        with patch("sys.argv", ["engine.py", "serve", "--slots", "8", "--kv", "q4_0", "--pair"]), \
             patch.object(engine, "require_diagnostics") as require, \
             patch.object(engine, "check_gpu"), patch.object(os, "execv") as launch:
            engine.main()
        require.assert_called_once()
        cmd = launch.call_args.args[1]
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max")+1], "2")
        self.assertEqual(os.environ["GLIMMER_SOLO"], "1")
        self.assertNotIn("GLIMMER_TRACE", os.environ)
        self.assertNotIn("GLIMMER_MMVQ", os.environ)

    def test_short_output(self):
        with patch.object(engine, "request", return_value={"tokens": [1, 2]}):
            with self.assertRaisesRegex(RuntimeError, "Expected 3"):
                engine.generate(self.args, "a", 3)


if __name__ == "__main__":
    unittest.main()
