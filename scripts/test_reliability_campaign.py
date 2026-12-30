"""Offline reliability campaign checks using HTTP response fixtures."""

from email.message import Message
import io
import json
import unittest
from unittest.mock import patch

import reliability_campaign as campaign


USAGE = {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}
BODY = {"choices": [{"message": {"content": "391"}, "finish_reason": "stop"}], "usage": USAGE}
TEXT = {"choices": [{"delta": {"content": "ação 🚀"}}]}
FINISH = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
TRAILER = {"choices": [], "usage": USAGE}
DONE = b"[DONE]"


class CampaignTests(unittest.TestCase):
    def test_ping_must_be_a_single_call_without_parameters(self):
        ping = {"function": {"name": "ping", "arguments": "{ }"}}
        self.assertTrue(campaign.is_empty_ping([ping]))
        self.assertFalse(campaign.is_empty_ping([ping, ping]))
        for args in ('{"extra": 1}', '[]', ''):
            self.assertFalse(campaign.is_empty_ping([{"function": {"name": "ping", "arguments": args}}]))

    def stream(self, *events):
        response = io.BytesIO(b"".join(
            b"data: " + (event if isinstance(event, bytes) else json.dumps(event, ensure_ascii=False).encode())
            + b"\r\n\r\n" for event in events
        ))
        response.status = 200
        response.headers = Message()
        response.headers["Content-Type"] = "text/event-stream; charset=utf-8"
        payload = {"max_tokens": 2, "stream_options": {"include_usage": True}}
        with patch.object(campaign.http.client, "HTTPConnection") as conn:
            conn.return_value.getresponse.return_value = response
            return campaign.stream_chat("http://localhost", "", payload)

    def test_utf8_and_usage(self):
        result = self.stream(TEXT, FINISH, TRAILER, DONE)
        self.assertTrue(campaign.stream_ok(result))
        self.assertEqual(result["content"], "ação 🚀")
        self.assertEqual(result["usage"], USAGE)

    def test_http_200_does_not_prove_stream_completion(self):
        for events in [
            (TEXT, FINISH, TRAILER),
            (TEXT, DONE),
            (TEXT, FINISH, DONE),
            (TEXT, FINISH, TRAILER, TRAILER, DONE),
            (TEXT, FINISH, TRAILER, DONE, TEXT),
            (TEXT, dict(FINISH, usage=USAGE), DONE),
            (TEXT, {"error": {"message": "failed"}}, FINISH, TRAILER, DONE),
            (TEXT, b"invalid", FINISH, TRAILER, DONE),
            (TEXT, b'"\xff"', FINISH, TRAILER, DONE),
            (TEXT, FINISH, dict(TRAILER, usage=dict(USAGE, total_tokens=12)), DONE),
        ]:
            with self.subTest(events=events):
                self.assertFalse(campaign.stream_ok(self.stream(*events)))

    def test_incomplete_chat_is_a_failed_check_instead_of_a_crash(self):
        for result in [{"error": {}}, {"choices": []}, dict(BODY, usage=None)]:
            with patch.object(campaign.urllib.request, "urlopen") as open_url:
                response = open_url.return_value.__enter__.return_value
                response.status = 200
                response.read.return_value = json.dumps(result).encode()
                status, _, _ = campaign.post_json("http://localhost", "", {})
                self.assertNotEqual(status, 200)

    def test_completion_limits_and_cache_bounds(self):
        campaign.check_completion(BODY, {"max_tokens": 2})
        with self.assertRaises(ValueError):
            campaign.check_completion(BODY, {"max_tokens": 1})
        with self.assertRaises(ValueError):
            campaign.check_usage(dict(USAGE, prompt_tokens_details={"cached_tokens": 10}), 2)

    def test_exact_comparison_and_answer_correctness_are_distinct(self):
        self.assertFalse(campaign.answer_matches("1391", "391"))
        self.assertTrue(campaign.answer_matches(" 2,3,5 ", "2, 3, 5"))
        reference = campaign.greedy_signature(BODY)
        for change in [{"content": "391 "}, {"reasoning_content": "working"}]:
            alt = dict(BODY, choices=[dict(BODY["choices"][0], message={"content": "391", **change})])
            self.assertNotEqual(campaign.greedy_signature(alt), reference)
        cached = dict(BODY, usage=dict(USAGE, prompt_tokens_details={"cached_tokens": 9}))
        self.assertEqual(campaign.greedy_signature(cached), reference)

    def test_missing_or_replaced_pod_cannot_pass_restart_check(self):
        before = {"pod": "llama-1", "restarts": 0}
        self.assertEqual(campaign.restart_delta(before, before), 0)
        self.assertEqual(campaign.restart_delta(before, dict(before, restarts=1)), 1)
        self.assertIsNone(campaign.restart_delta(before, dict(before, pod="llama-2")))
        self.assertIsNone(campaign.restart_delta(before, dict(before, restarts=None)))
        self.assertIsNone(campaign.restart_delta(dict(before, pod=""), dict(before, pod="")))


if __name__ == "__main__":
    unittest.main()
