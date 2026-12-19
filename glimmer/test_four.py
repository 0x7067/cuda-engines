import io
import json
import os
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import engine
import four


class FourTest(unittest.TestCase):
    def test_no_four_serving_profiles(self):
        for mode in ("legacy", "tensor", "adaptive"):
            with patch("sys.argv", ["engine.py", "serve", "--four", mode]), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                engine.main()

    def test_limits(self):
        for extra in [["--clients", "5"], ["--tokens", "1"], ["--repeats", "0"],
                      ["--backend", "tensor", "--reference-binary", "legacy-server"],
                      ["--profiles", "four4"], ["--profiles", "auto24"]]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                four.options(extra)
        for key, (draft, budget) in four.PROFILES.items():
            if budget and not key.startswith("auto"):
                self.assertLessEqual(4 * (draft + 1), budget)

    @patch.dict(os.environ, {"GLIMMER_TENSOR": "1"})
    def test_reference(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "legacy"
            path.write_bytes(b"GLIMMER_EDIT")
            with self.assertRaises(SystemExit):
                engine.fingerprint(path, True)
            path.write_bytes(b"GLIMMER_EDIT\0")
            self.assertEqual(engine.fingerprint(path, True), engine.fingerprint(path, False))
            args = four.options(["--reference-binary", str(path), "--uniform"])
            with patch.object(engine, "server", return_value=nullcontext()) as start:
                with four.configured(args, "pool"):
                    self.assertEqual(engine.command(start.call_args.args[0], 0)[0], str(path))
                    self.assertFalse(any(k.startswith("GLIMMER_") for k in os.environ))
                with four.configured(args, "four2"):
                    self.assertEqual(engine.command(start.call_args.args[0], 2)[0], str(engine.BINARY))
                    self.assertIn("GLIMMER_UNIFORM", os.environ)

    @patch.dict(os.environ, {"GLIMMER_TRACE": "1", "GLIMMER_EDIT": "unused"})
    def test_controls(self):
        args = four.options(["--backend", "tensor", "--fast-host"])
        with patch.object(engine, "server", return_value=nullcontext()):
            for profile, size, fixed in [("pool", None, False), ("four2", "12", True),
                                          ("auto16", "16", False), ("auto24", "24", False)]:
                with four.configured(args, profile):
                    self.assertNotIn("GLIMMER_TRACE", os.environ)
                    self.assertNotIn("GLIMMER_EDIT", os.environ)
                    self.assertEqual(os.environ["GLIMMER_TENSOR"], "1")
                    self.assertEqual(os.environ.get("GLIMMER_ADAPTIVE"), size)
                    self.assertEqual(os.environ.get("GLIMMER_POLICY") == "fixed", fixed)
                    self.assertEqual("GLIMMER_INJECT" in os.environ, size is not None)
        self.assertEqual(os.environ.get("GLIMMER_EDIT"), "unused")
        self.assertEqual(os.environ.get("GLIMMER_TRACE"), "1")

    def test_metrics(self):
        def row(i):
            start = i * 100000000
            return dict(start=start, first=start+500000000, end=start+1500000000,
                        timings=dict(predicted_per_second=2), ids=[0, 1, i])
        stats = four.measure([row(0), row(1)], [[0, 1, 0], [0, 1, 7]])
        self.assertEqual(stats["first_difference"], [None, 2])
        self.assertEqual(stats["overlap_ms"], 900)
        self.assertEqual(stats["stream_tps"], [2, 2])
        self.assertAlmostEqual(stats["decode_tps"], 4/1.1)
        self.assertAlmostEqual(stats["wall_tps"], 6/1.6)
        with self.assertRaises(ValueError):
            four.measure([row(0)], [[0, 1]])

    def test_suite(self):
        with tempfile.TemporaryDirectory() as out:
            args = four.options(["--backend", "tensor", "--suite", out, "--tokens", "2",
                                 "--profiles", "pool", "auto16"])

            def run(args, prompt, barrier, slot):
                return dict(start=1, first=2, end=3, slot=slot, ids=[0, 1],
                            timings=dict(predicted_per_second=1, draft_n=int("GLIMMER_ADAPTIVE" in os.environ)))

            with patch.object(engine, "server", return_value=nullcontext()) as start, \
                 patch.object(engine, "generate", return_value=([0, 1], {})), \
                 patch.object(engine, "request", return_value={"prompt": "test"}), \
                 patch.object(four, "stream", side_effect=run), redirect_stderr(io.StringIO()):
                self.assertEqual(four.run(args), 0)
                self.assertEqual(start.call_count, 2)
                for name in ("chat", "sort", "mixed"):
                    data = (Path(out) / f"stock-{name}.jsonl").read_text().splitlines()
                    self.assertEqual([json.loads(s)["profile"] for s in data], ["serial", "pool", "auto16"])
                with self.assertRaises(FileExistsError):
                    four.run(args)

    def test_suite_selection(self):
        with tempfile.TemporaryDirectory() as out, redirect_stderr(io.StringIO()):
            directory = Path(out)
            self.assertEqual(four.suite_corpora(directory), ("sort", "mixed", "chat"))
            path = directory / "corpora.txt"
            path.write_text("sort\n")
            self.assertEqual(four.suite_corpora(directory), ["sort"])
            for invalid in ("", "sort sort", "../other"):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    four.suite_corpora(directory)

    def test_bad_trial_fails(self):
        args = four.options(["--tokens", "2"])
        refs = {"sort": (["q"]*4, [[0, 1]]*4)}
        for mode in ["different", "serial", "undrafted", "good"]:
            def run(args, prompt, barrier, slot):
                last = slot == 3
                return dict(start=1, first=4 if last and mode == "serial" else 2,
                            end=5 if last else 3, slot=slot,
                            ids=[int(last and mode == "different"), 1],
                            timings=dict(predicted_per_second=1, draft_n=int(not last or mode != "undrafted")))
            with patch.object(four, "stream", side_effect=run), redirect_stderr(io.StringIO()):
                self.assertEqual(four.trial(args, "four2", "sort", refs, io.StringIO()), mode == "good")


if __name__ == "__main__":
    unittest.main()
