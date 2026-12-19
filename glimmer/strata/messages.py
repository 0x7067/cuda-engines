"""Text-only OpenAI requests and incremental responses for the pinned Glimmer tokenizer."""

import codecs
from datetime import datetime, timezone
import json
from pathlib import Path
import re


class Unsupported(Exception):
    """The regular backend must handle this request."""


_BOS, _EOS, _EOM, _EOT, _START, _MESSAGE = 200000, 200001, 200007, 200008, 200022, 200023
_VOCAB = 202048


def _fail(_message):
    raise ValueError("invalid Glimmer template input")


def _text(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("expected text or a list of content parts")
    parts = []
    for part in content:
        if not isinstance(part, dict) or not isinstance(part.get("type"), str):
            raise ValueError("invalid content part")
        if part["type"] not in ("text", "input_text", "output_text"):
            raise Unsupported("non-text content")
        if not isinstance(part.get("text"), str):
            raise ValueError("expected a text part")
        parts.append(part["text"])
    # Escape the joined string in the template, including controls split across parts.
    return "".join(parts)


def _message(message):
    if not isinstance(message, dict) or not isinstance(message.get("role"), str):
        raise ValueError("expected a message with a role")
    role = message["role"]
    if role not in ("system", "developer", "user", "assistant"):
        raise Unsupported("unsupported role")
    if message.keys() - {"role", "content", "reasoning", "reasoning_content"}:
        raise Unsupported("unsupported message fields")
    result = {"role": role, "content": _text(message.get("content"))}
    for key in ("reasoning_content", "reasoning"):
        if message.get(key) is not None:
            if role != "assistant" or not isinstance(message[key], str):
                raise Unsupported("unsupported reasoning history")
            result[key] = message[key]
    return result


class Codec:
    def __init__(self, root: Path):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        target = root / "packed-int4"
        self.tok = Tokenizer.from_file(str(target / "tokenizer.json"))
        self.bos = json.loads((target / "tokenizer_config.json").read_text())["bos_token"]
        markers = [self.bos, "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>"]
        if (self.tok.get_vocab_size() != _VOCAB or
                list(map(self.tok.token_to_id, markers)) != [_BOS, _EOS, _EOM, _EOT, _START, _MESSAGE]):
            raise ValueError("unexpected Glimmer tokenizer")
        source = (target / "chat_template.jinja").read_text()
        # As in Strata, remove training span markers without changing whitespace.
        source = re.sub(r"{%- (?:end)?generation %}", "{%- set span = true %}", source)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = _fail
        self.template = env.from_string(source)

    def _encode(self, text, add_bos):
        try:
            return self.tok.encode(text, add_special_tokens=add_bos).ids
        except (TypeError, UnicodeError):
            # tokenizers reports JSON strings with unpaired surrogates as TypeError.
            raise ValueError("expected valid UTF-8 text") from None

    def prepare(self, body: dict, chat: bool) -> list[int]:
        if not isinstance(body, dict):
            raise ValueError("expected an object")
        if any(body.get(k) for k in ("tools", "functions", "tool_choice", "function_call",
                                    "images", "audio", "suffix")):
            raise Unsupported("unsupported template options")
        if body.keys() & {"chat_template", "chat_template_kwargs", "current_date", "cutoff_date",
                          "add_generation_prompt", "continue_final_message"}:
            raise Unsupported("custom template options")
        if body.get("response_format") not in (None, {"type": "text"}):
            raise Unsupported("unsupported response format")
        if not chat:
            prompt = body.get("prompt")
            if isinstance(prompt, str):
                return self._encode(prompt, True)
            if not isinstance(prompt, list) or not prompt:
                raise ValueError("expected a prompt or token IDs")
            if isinstance(prompt[0], (str, list)):
                raise Unsupported("batched prompts")
            if any(type(i) is not int or not 0 <= i < _VOCAB for i in prompt):
                raise ValueError("invalid prompt token IDs")
            return prompt

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("expected nonempty messages")
        effort = body.get("reasoning_effort")
        if effort is None:
            effort = "low"
        if effort not in ("low", "medium", "high", "xhigh"):
            raise Unsupported("unsupported reasoning effort")
        prompt = self.template.render(
            messages=[_message(m) for m in messages], reasoning_effort=effort,
            add_generation_prompt=True, bos_token=self.bos,
            current_date=datetime.now(timezone.utc).date().isoformat())
        return self._encode(prompt, False)

    def stream(self, chat: bool):
        return _Stream(self.tok, chat)


# Invert the ByteLevel alphabet. Non-printing bytes occupy consecutive code points
# from U+0100. Decoding each token separately as UTF-8 would corrupt split scalars.
_BYTES = dict(enumerate((i for i in range(256)
                         if not (33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255)), 256))


class _Stream:
    def __init__(self, tok, chat):
        self.tok = tok
        self.chat = chat
        self.header = bytearray() if chat else None
        self.channel = None if chat else "content"
        self.utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        self.started = self.finished = False
        self.spaces = []

    def _flush(self, data, final, deltas):
        text = self.utf8.decode(data, final=final)
        if self.chat:
            # Match the reference's per-message strip() without rescanning the prefix.
            if not self.started:
                text = text.lstrip()
            body = text.rstrip()
            if body:
                deltas.append({self.channel: "".join(self.spaces) + body})
                self.spaces.clear()
                self.started = True
            if final:
                self.spaces.clear()
                self.started = False
            elif len(body) < len(text):
                self.spaces.append(text[len(body):])
        elif text:
            deltas.append({"content": text})
        data.clear()

    def feed(self, ids: list[int], done: bool) -> list[dict[str, str]]:
        deltas = []
        data = bytearray()
        for token in ids:
            if self.finished:
                break
            if type(token) is not int or not 0 <= token < _VOCAB:
                raise ValueError("invalid generated token")
            if token < _BOS:
                piece = self.tok.id_to_token(token).translate(_BYTES).encode("latin1")
                if self.header is not None:
                    self.header.extend(piece)
                    if len(self.header) > 64:
                        self.header = None  # ignore malformed recipients until the next start
                elif self.channel:
                    data.extend(piece)
            elif token in (_EOS, _EOT):
                done = True
                break
            elif self.chat and token in (_START, _EOM):
                self._flush(data, True, deltas)
                self.header = bytearray() if token == _START else None
                self.channel = None
            elif token == _MESSAGE and self.header is not None:
                recipient = self.header.removeprefix(b"assistant").strip()
                if recipient == b"to=self":
                    self.channel = "reasoning_content"
                elif recipient in (b"to=user", b""):
                    self.channel = "content"
                self.header = None
        self._flush(data, done, deltas)
        self.finished |= done
        return deltas
