"""Exercise the benchmark JSONL contract without a model or server."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import bench_amuse as bench


class AmuseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.report = Path(tmp.name) / "baseline.jsonl"
        self.reference = ["--reference", str(self.report)]
        self.strict = [*self.reference, "--check-sampled"]
        self.changed = None
        self.truncated = None
        self.http = self.enterContext(patch.object(bench, "urlopen", side_effect=self.respond))
        self.rows = self.run_bench("--seeds", "0", "42", "43", "--long")
        self.save()

    def respond(self, request, timeout):
        req = json.loads(request.data)
        if request.full_url.endswith("/apply-template"):
            result = {"prompt": req["messages"][0]["content"]}
        else:
            seed, count = req["seed"], req["n_predict"]
            self.assertTrue(req["return_tokens"])
            ids = [seed, len(req["prompt"])] + list(range(count - 2))
            if self.changed == (seed, req["prompt"]):
                ids[-1] += 1
            if self.truncated == (seed, req["prompt"]):
                ids.pop()
            result = dict(tokens=ids, timings=dict(predicted_n=count, draft_n=int(bool(seed)), predicted_ms=10))
        return io.BytesIO(json.dumps(result).encode())

    def save(self):
        self.report.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        self.http.reset_mock()

    def run_bench(self, *args, error=None):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            if error:
                with self.assertRaises(SystemExit) as exc:
                    bench.main(args)
                self.assertNotEqual(exc.exception.code, 0)
                self.assertIn(error, err.getvalue())
                self.assertNotIn('"output_ids": "EXACT"', out.getvalue())
            else:
                bench.main(args)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_requested_subset_and_fixed_long_seed(self):
        rows = self.run_bench(*self.strict, "--seeds", "43", "0", "--long")
        self.assertIn({"greedy": "EXACT"}, rows)
        self.assertEqual(rows[-2]["seed"], 42)
        self.assertEqual(rows[-2]["task"], "long")
        self.assertEqual(rows[-1], {"output_ids": "EXACT", "cases": 9})
        self.assertEqual(self.run_bench(*self.strict)[-1], {"output_ids": "EXACT", "cases": 4})

    def test_changed_ids(self):
        for seed, task, prompt in [(0, *bench.PROMPTS[0]), (43, *bench.PROMPTS[-1]),
                                  (42, "long", bench.LONG_PROMPT)]:
            with self.subTest(seed=seed, task=task):
                self.changed = seed, prompt
                args = ["--seeds", "0", "42", "43", "--long"]
                error = f"seed {seed} task {task}: token ID mismatch"
                self.run_bench(*self.strict, *args, error=error)
                self.run_bench(*self.reference, *args, error=error if seed == 0 else None)

    def test_preflight_errors(self):
        self.run_bench("--check-sampled", error="requires --reference")
        self.run_bench(*self.reference, error="requires seed 0")
        self.run_bench(*self.strict, "--seeds", "42", "42", error="unique seeds")
        self.http.assert_not_called()
        long = self.rows.pop()
        self.save()
        self.run_bench(*self.strict, "--long", error="missing reference for seed 42 task long")
        self.http.assert_not_called()
        self.rows.extend([long, long])
        self.save()
        self.run_bench(*self.strict, "--long", error="seed 42 task long: duplicate reference")
        self.http.assert_not_called()

    def test_inconsistent_length(self):
        for row in self.rows:
            if row.get("seed") == 42 and row["task"] == "code":
                row["timings"]["predicted_n"] = 383
        self.save()
        self.run_bench(*self.strict, error="seed 42 task code: expected predicted_n=384, got 383")
        self.http.assert_not_called()

    def test_incomplete_response_with_correct_reported_length(self):
        self.truncated = 42, bench.LONG_PROMPT
        self.run_bench(*self.strict, "--long", error="seed 42 task long: expected 128 tokens, got 127 IDs")


if __name__ == "__main__":
    unittest.main()
