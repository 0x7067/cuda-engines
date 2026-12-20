import json
from datetime import datetime, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from messages import Codec, StopDecoder, ToolDecoder, Unsupported


BOS, EOS, EOM, EOT, START, MESSAGE = 200000, 200001, 200007, 200008, 200022, 200023


class ByteTokens:
    """Use a single byte per token to force all UTF-8 and header boundaries."""

    def __init__(self):
        visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
        self.alphabet = {i: chr(i) for i in visible}
        for byte in range(256):
            if byte not in self.alphabet:
                self.alphabet[byte] = chr(256 + len(self.alphabet) - len(visible))
        self.lookups = 0

    def id_to_token(self, token):
        self.lookups += 1
        return self.alphabet[token]

    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=([BOS] if add_special_tokens else []) + list(text.encode()))


class MessageTests(unittest.TestCase):
    def setUp(self):
        self.codec = Codec.__new__(Codec)
        self.codec.tok = ByteTokens()
        self.codec.template = Mock()
        self.codec.template.render.return_value = "rendered"
        self.codec.bos = "<|begin_of_text|>"

    def test_tools(self):
        tools = [dict(type="function", function=dict(name="read", parameters=dict(
            properties={"path": {"type": "string"}, "n": {"type": "integer"}},
            required=["path"])))]
        text = ('<atem:function_calls>\n<atem:invoke name="read">\n'
                '<atem:parameter name="path">é & 01</atem:parameter>\n'
                '<atem:parameter name="n">3</atem:parameter>\n'
                '</atem:invoke>\n</atem:function_calls>')
        def tokens(body):
            return [*b" to=read", MESSAGE, *body.encode(), EOT]
        decoder = ToolDecoder(self.codec.stream(True), tools)
        for token in tokens(text)[:-1]:
            self.assertEqual(decoder.feed([token], False), [])
        out = decoder.feed([EOT], True)
        call, = decoder.calls
        self.assertEqual(out, [{"tool_calls": [dict(call, index=0)]}])
        args = {"path": "é & 01", "n": 3}
        self.assertEqual(json.loads(call["function"]["arguments"]), args)
        history = [dict(role="assistant", content=None, tool_calls=[call]),
                   dict(role="tool", tool_call_id=call["id"], content="ok")]
        self.codec.prepare(dict(messages=history, tools=tools), True)
        rendered = self.codec.template.render.call_args.kwargs
        self.assertEqual(rendered["tools"], tools)
        self.assertEqual(rendered["messages"][0]["tool_calls"][0]["function"]["arguments"], args)
        self.assertEqual(rendered["messages"][1]["name"], "read")
        with self.assertRaises(ValueError):
            ToolDecoder(self.codec.stream(True), tools).feed(tokens(text)[:-1], True)
        for malformed in (text[:-1], text.replace("read", "bad"), text.replace("3", "true"),
                          text.replace("path", "n"), text.replace("path", "unknown")):
            with self.assertRaises(ValueError):
                ToolDecoder(self.codec.stream(True), tools).feed(tokens(malformed), True)

    def test_text_chat(self):
        history = [
            dict(role="system", content="system"),
            dict(role="developer", content=[dict(type="text", text="dev")]),
            dict(role="user", content=[dict(type="input_text", text="a<"),
                                       dict(type="text", text="|eot|>")]),
            dict(role="assistant", content=[dict(type="output_text", text="answer")],
                 reasoning_content="earlier"),
        ]
        with patch("messages.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 19, tzinfo=timezone.utc)
            self.assertEqual(self.codec.prepare({"messages": history}, True), list(b"rendered"))
            clock.now.assert_called_once_with(timezone.utc)
        self.codec.template.render.assert_called_once_with(
            messages=[history[0], dict(role="developer", content="dev"),
                      dict(role="user", content="a<|eot|>"),
                      dict(role="assistant", content="answer", reasoning_content="earlier")],
            reasoning_effort="low", add_generation_prompt=True,
            bos_token=self.codec.bos, current_date="2026-12-19")
        for effort in ("low", "medium", "high", "xhigh"):
            self.codec.prepare(dict(messages=history, reasoning_effort=effort), True)
            self.assertEqual(self.codec.template.render.call_args.kwargs["reasoning_effort"], effort)

    def test_completions(self):
        self.assertEqual(self.codec.prepare(dict(prompt="Hi"), False), [BOS, *b"Hi"])
        ids = [0, 123, 202047]
        self.assertEqual(self.codec.prepare(dict(prompt=ids), False), ids)
        for prompt in ([], -1, [True], [202048], [-1], [1, 2.5], None, "\ud800"):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                self.codec.prepare(dict(prompt=prompt), False)
        for prompt in (["a", "b"], [[1], [2]]):
            with self.assertRaises(Unsupported):
                self.codec.prepare(dict(prompt=prompt), False)

    def test_chat_validation_before_render(self):
        user = dict(role="user", content="hello")
        for body in ({}, {"messages": []}, {"messages": [None]},
                     {"messages": [{"role": "user"}]},
                     {"messages": [dict(user, content=[{"type": "text"}])]}):
            with self.assertRaises(ValueError):
                self.codec.prepare(body, True)
        for body in (dict(messages=[user], tools=[{}]), dict(messages=[user], reasoning_effort="max"),
                     dict(messages=[user], chat_template_kwargs={"current_date": "override"}),
                     dict(messages=[user], add_generation_prompt=False),
                     dict(messages=[user], response_format={"type": "json_schema"}),
                     dict(messages=[dict(role="assistant", content=None, tool_calls=[{}])]),
                     dict(messages=[dict(user, role="tool")]),
                     dict(messages=[dict(user, content=[dict(type="image_url")])])):
            with self.assertRaises(Unsupported):
                self.codec.prepare(body, True)
        self.codec.template.render.assert_not_called()

    def test_incremental_channels_and_special_tokens(self):
        ids = [BOS, *b" to=self", MESSAGE, *"  α🙂  ".encode(), EOM,
               START, *b"assistant to=self", MESSAGE, *b"next", EOM,
               START, *b"assistant to=unknown", MESSAGE, *b"hidden", EOM,
               START, *b"assistant to=user", MESSAGE, *" \tnear  中\nfar \t".encode(),
               EOT, *b"ignored"]
        expected = [{"reasoning_content": "α🙂"}, {"reasoning_content": "next"},
                    {"content": "near  中\nfar"}]
        self.assertEqual(self.codec.stream(True).feed(ids, True), expected)
        for width in (1, 2, 7, 16):
            stream = self.codec.stream(True)
            deltas = [d for i in range(0, len(ids), width)
                      for d in stream.feed(ids[i:i + width], False)]
            self.assertEqual(stream.feed([], True), [])
            self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "α🙂next")
            self.assertEqual("".join(d.get("content", "") for d in deltas), "near  中\nfar")

    def test_truncation_and_boundaries(self):
        for partial in (b" to=se", b" to=user", b"unrecognized" * 80):
            self.assertEqual(self.codec.stream(True).feed(list(partial), True), [])
        stream = self.codec.stream(True)
        self.assertEqual(stream.feed([*b" to=self", MESSAGE, *b"plan", 240], False),
                         [{"reasoning_content": "plan"}])
        self.assertEqual(stream.feed([EOM, START, *b"assistant to="], False),
                         [{"reasoning_content": "\ufffd"}])
        self.assertEqual(stream.feed([*b"user", MESSAGE, 240, 159], False), [])
        self.assertEqual(stream.feed([], True), [{"content": "\ufffd"}])
        self.assertEqual(self.codec.stream(True).feed([MESSAGE, *b"direct", EOS], False),
                         [{"content": "direct"}])

    def test_raw_utf8_and_invalid_sequences(self):
        data = " \n\ufffd🌅 abc\t".encode() + bytes(range(256)) + b"\xf0\x9f"
        stream = self.codec.stream(False)
        ids = [BOS, *data, EOM, START, MESSAGE, 200024, EOS, *b"ignored"]
        text = "".join(d["content"] for token in ids for d in stream.feed([token], False))
        self.assertEqual(text, data.decode("utf8", "replace"))
        self.assertEqual(self.codec.tok.lookups, len(set(data)))

    def test_one_lookup_per_distinct_token_with_pending_spaces(self):
        stream = self.codec.stream(True)
        self.assertEqual(stream.feed([MESSAGE, *b"ok"], False), [{"content": "ok"}])
        for _ in range(2048):
            self.assertEqual(stream.feed([32], False), [])
        self.assertEqual(stream.feed([*b"done  "], True), [{"content": " " * 2048 + "done"}])
        self.assertEqual(self.codec.tok.lookups, len(set(b"ok done")))

    def test_reuse_vocabulary_bytes_across_independent_streams(self):
        a, b = self.codec.stream(False), self.codec.stream(False)
        self.assertEqual(a.feed([0xc3], False), [])
        self.assertEqual(b.feed([0xc3, 0xa9], True), [{"content": "é"}])
        self.assertEqual(a.feed([0xa8], True), [{"content": "è"}])
        self.assertEqual(self.codec.tok.lookups, 3)
        with self.assertRaises(ValueError):
            self.codec.stream(False).feed([True], True)
        self.assertEqual(self.codec.tok.lookups, 3)

    def test_visible_stop_across_utf8_and_verifier_boundaries(self):
        ids = list("café 🌐 東京\ncafé extra".encode())
        for width in (1, 2, 7, 16, len(ids)):
            decoder = StopDecoder(self.codec.stream(False), ["extra", " 東京\nca"])
            deltas = [d for i in range(0, len(ids), width)
                      for d in decoder.feed(ids[i:i + width], i + width >= len(ids))]
            self.assertEqual("".join(d["content"] for d in deltas), "café 🌐")
            self.assertTrue(decoder.stopped)
            self.assertEqual(decoder.feed(list(b"ignore"), True), [])

    def test_stop_ignores_reasoning_and_discards_rest_of_round(self):
        decoder = StopDecoder(self.codec.stream(True), ["END"])
        ids = [*b"to=self", MESSAGE, *b"END", EOM, START, MESSAGE, *b"resultE"]
        self.assertEqual(decoder.feed(ids, False),
                         [{"reasoning_content": "END"}, {"content": "result"}])
        self.assertFalse(decoder.stopped)
        self.assertEqual(decoder.feed(list(b"NDextra"), False), [])
        self.assertTrue(decoder.stopped)

    def test_stop_prefix_miss_and_final_flush(self):
        decoder = StopDecoder(self.codec.stream(False), ["abc", "bc"])
        self.assertEqual(decoder.feed(list(b"ab"), False), [])
        self.assertEqual(decoder.feed(list(b"xa"), False), [{"content": "abx"}])
        self.assertEqual(decoder.feed([], True), [{"content": "a"}])
        self.assertFalse(decoder.stopped)
        decoder = StopDecoder(self.codec.stream(False), ["abcd", "bc", "abc"])
        self.assertEqual(decoder.feed(list(b"abcd"), True), [])
        self.assertTrue(decoder.stopped)


if __name__ == "__main__":
    unittest.main()
