import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import inputs


class InputTest(unittest.TestCase):
    def test_export(self):
        counts = dict(long=13468, edit=439, python=171, design=171, code=18, prose=14, copy=72)
        texts = {**inputs.engine.PROMPTS, **inputs.decode.PROMPTS}
        prefix = "Current date: 2026-12-19.\nReasoning strength: 512.\n"
        expected = {text if name in inputs.engine.PROMPTS else prefix + text: name
                    for name, text in texts.items()}

        def request(port, route, body):
            self.assertEqual(port, 1234)
            if route == "apply-template":
                self.assertEqual(body["reasoning_effort"], "xhigh")
                self.assertEqual(body["chat_template_kwargs"], {"current_date": "2026-12-19"})
                message, = body["messages"]
                self.assertEqual(message["role"], "user")
                return {"prompt": prefix + message["content"]}
            self.assertEqual(route, "tokenize")
            self.assertIs(body["add_special"], True)
            self.assertIs(body["parse_special"], True)
            name = expected.pop(body["content"])
            return {"tokens": list(range(counts[name]))}

        with TemporaryDirectory() as tmp, patch.object(inputs.engine, "request", request):
            out = Path(tmp) / "prompts"
            self.assertEqual(inputs.export(out, 1234), counts)
            self.assertFalse(expected)
            for name, count in counts.items():
                self.assertEqual(json.loads((out / f"{name}.json").read_text()), list(range(count)))

    def test_reject_before_writing(self):
        for ids in ([0], [False] * 13468, [202048] * 13468):
            with self.subTest(first=ids[0]), TemporaryDirectory() as tmp, patch.object(
                inputs.engine, "request", return_value={
                    "prompt": "Current date: 2026-12-19.\nReasoning strength: 512.", "tokens": ids
                }
            ):
                with self.assertRaises(ValueError):
                    inputs.export(Path(tmp), 1234)
                self.assertFalse(list(Path(tmp).iterdir()))

    def test_same_length_different_effort(self):
        with TemporaryDirectory() as tmp, patch.object(
            inputs.engine, "request", return_value={
                "prompt": "Current date: 2026-12-19.\nReasoning strength: 32."
            }
        ):
            with self.assertRaisesRegex(ValueError, "reasoning strength"):
                inputs.export(Path(tmp), 1234)


if __name__ == "__main__":
    unittest.main()
