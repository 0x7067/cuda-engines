import json
from pathlib import Path
import unittest

from answers import LIMIT, QUESTIONS
from fidelity import leaders, rows


CAPTURES = Path(__file__).resolve().parents[1] / "results" / "strata"


class FidelityTest(unittest.TestCase):
    def test_gaps_ignore_logit_normalization(self):
        ranked = [[2, 4.0], [8, 4.0], [11, 3.75]]
        self.assertEqual(leaders(ranked, 2), [[2, 0], [8, 0], [11, 250000]])
        self.assertEqual(leaders(ranked, 2), leaders([[i, v - 7] for i, v in ranked], 2))
        for invalid in (ranked[::-1], [ranked[0]] * 3, ranked[:2] + [[1, float("nan")]]):
            with self.assertRaises(ValueError):
                leaders(invalid, 2)
        with self.assertRaises(ValueError):
            leaders(ranked, 8)

    def test_weight_round_trip(self):
        audit = json.loads((CAPTURES / "weights.json").read_text())
        self.assertTrue(audit["recoverable"])
        self.assertEqual(audit["weights"], 27853389824)
        self.assertEqual(audit["blocks"] * 256, audit["weights"])
        self.assertEqual(audit["gains"], 1404416)
        for key in ("code_errors", "scale_errors", "gain_errors", "invalid_blocks",
                    "recovered_offset_errors", "recovered_bf16_errors", "heuristic_errors"):
            self.assertEqual(audit[key], 0, key)
        self.assertGreater(audit["bf16_errors"], 0)

    def test_sliding_window(self):
        evidence = json.loads((CAPTURES / "sliding.json").read_text())
        line = evidence["line"]
        self.assertEqual(len(line), 64)
        self.assertEqual(line[:3], [28, 220, 29])
        self.assertEqual(line[-1], 198)
        entries = {(r["model"], r["kv"]): r for r in evidence["runs"]}
        self.assertEqual(len(entries), 4)
        for model in ("stock", "open"):
            replays = rows(CAPTURES / f"replay-{model}.jsonl")
            baseline = entries[model, "baseline"]
            trial = entries[model, "swa"]
            self.assertEqual(baseline["prefix_winners"], {
                r["prompt"]: r["kv"][0][0][0] for r in replays if r["kv"]
            })
            self.assertEqual(trial["prefix_winners"].keys(), baseline["prefix_winners"].keys())
            self.assertEqual(len(baseline["ids"]), 640)
            self.assertEqual(baseline["ids"] == line * 10, model == "open")
            self.assertEqual(trial["ids"], line * 10)

    def test_answers(self):
        prompts = {}
        for model in ("stock", "open"):
            records = rows(CAPTURES / f"answers-{model}.jsonl")
            self.assertEqual([r["question"] for r in records], list(QUESTIONS))
            for r in records:
                name = r["question"]
                self.assertEqual(r["model"], model)
                self.assertRegex(r["input_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(prompts.setdefault(name, r["input_sha256"]), r["input_sha256"])
                # Equal answer strings alone do not establish speculative parity.
                self.assertEqual(r["graph"], r["serial"], name)
                for engine in ("gguf", "serial"):
                    result = r[engine]
                    self.assertTrue(0 < result["n"] < LIMIT)
                    self.assertRegex(result["sha256"], r"^[0-9a-f]{64}$")
                    self.assertEqual(result["answer"], QUESTIONS[name][1], (model, name, engine))


if __name__ == "__main__":
    unittest.main()
