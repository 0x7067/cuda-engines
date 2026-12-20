"""Text-only OpenAI requests and incremental responses for the pinned Glimmer tokenizer."""

import codecs
from functools import cache, cached_property
from datetime import datetime, timezone
import json
from pathlib import Path
import re


class Unsupported(Exception):
    """The resident decoder cannot honor this request."""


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


def _function(item):
    if not isinstance(item, dict) or item.get("type") != "function":
        raise Unsupported("expected function tool")
    fn = item.get("function")
    name = fn.get("name") if isinstance(fn, dict) else None
    if (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name)
            or name in ("self", "user", "commentary")):
        raise Unsupported("invalid function name")
    return fn


def _schemas(tools):
    if not isinstance(tools, list):
        raise ValueError("expected tool list")
    result = {}
    for tool in tools:
        fn = _function(tool)
        schema = fn.get("parameters", {})
        if (fn.get("strict") or tool.get("defer_loading") or fn["name"] in result
                or not isinstance(schema, dict) or schema.get("type", "object") != "object"
                or not isinstance(schema.get("properties", {}), dict)
                or not isinstance(schema.get("required", []), list)
                or not all(isinstance(k, str) for k in schema.get("required", []))):
            raise Unsupported("unsupported tool schema")
        result[fn["name"]] = schema
    return result


def _history_call(call):
    fn = _function(call)
    args = fn.get("arguments")
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict) or not isinstance(call.get("id"), str) or not call["id"]:
        raise ValueError("invalid function call history")
    return dict(call, function=dict(fn, arguments=args))


# ATEM values contain literal text (including '<' and '&'), not XML entities.
def _parse_call(name, text, schema):
    import html
    import uuid
    opening = f'<atem:function_calls>\\s*<atem:invoke name="{name}">'
    closing = r'</atem:invoke>\s*</atem:function_calls>'
    match = re.fullmatch(opening + r'(.*?)' + closing, text.strip(), re.S)
    if not match:
        raise ValueError("invalid function call")
    body = match[1].strip()
    args = {}
    parameter = re.compile(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.S)
    pos = 0
    while pos < len(body):
        match = parameter.match(body, pos)
        if not match or "<atem:" in match[2] or "</atem:" in match[2]:
            raise ValueError("invalid function parameter")
        key, value = html.unescape(match[1]), match[2]
        properties = schema.get("properties", {})
        if key in args or (key not in properties and not schema.get("additionalProperties")):
            raise ValueError("unexpected function parameter")
        spec = properties.get(key, {})
        kind = spec.get("type") if isinstance(spec, dict) else None
        if kind in ("integer", "number", "boolean", "object", "array", "null"):
            value = json.loads(value)
            types = {"integer": (int,), "number": (int, float), "boolean": (bool,),
                     "object": (dict,), "array": (list,), "null": (type(None),)}
            if type(value) not in types[kind]:
                raise ValueError("invalid function argument type")
        args[key] = value
        pos = match.end()
        while pos < len(body) and body[pos].isspace():
            pos += 1
    if set(schema.get("required", [])) - args.keys():
        raise ValueError("missing function argument")
    return dict(id="call_" + uuid.uuid4().hex, type="function",
                function=dict(name=name, arguments=json.dumps(args, allow_nan=False)))


class ToolDecoder:
    """Emit complete, validated calls only after the assistant ends its turn."""

    def __init__(self, decoder, tools):
        self.decoder = decoder
        self.schemas = _schemas(tools)
        decoder.tool_names = self.schemas.keys()
        self.calls = []
        self.pending = []
        self.fragments = []

    @property
    def finished(self):
        return self.decoder.finished

    def feed(self, ids, done):
        output = []
        for delta in self.decoder.feed(ids, done):
            if "tool_fragment" in delta:
                self.fragments.append(delta["tool_fragment"])
            elif "tool_end" in delta:
                name = delta["tool_end"]
                self.pending.append(_parse_call(name, "".join(self.fragments), self.schemas[name]))
                self.fragments.clear()
            else:
                output.append(delta)
        if self.finished and self.pending:
            if _EOT not in ids and _EOS not in ids:
                raise ValueError("truncated function turn")
            self.calls, self.pending = self.pending, []
            output.append({"tool_calls": [dict(c, index=i) for i, c in enumerate(self.calls)]})
        return output


def _message(message):
    if not isinstance(message, dict) or not isinstance(message.get("role"), str):
        raise ValueError("expected a message with a role")
    role = message["role"]
    if role == "tool":
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id:
            raise Unsupported("missing tool_call_id")
        return dict(role=role, content=_text(message.get("content")), tool_call_id=call_id)
    if role not in ("system", "developer", "user", "assistant"):
        raise Unsupported("unsupported role")
    allowed = {"role", "content", "reasoning", "reasoning_content"}
    if role == "assistant":
        allowed.add("tool_calls")
    if message.keys() - allowed:
        raise Unsupported("unsupported message fields")
    calls = message.get("tool_calls")
    if calls and not isinstance(calls, list):
        raise ValueError("invalid tool call list")
    result = {"role": role}
    if calls:
        result["tool_calls"] = [_history_call(call) for call in calls]
    content = message.get("content")
    result["content"] = "" if calls and content is None else _text(content)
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
        if any(body.get(k) for k in ("functions", "function_call",
                                    "images", "audio", "suffix")):
            raise Unsupported("unsupported template options")
        if body.keys() & {"chat_template", "chat_template_kwargs", "current_date", "cutoff_date",
                          "add_generation_prompt", "continue_final_message"}:
            raise Unsupported("custom template options")
        if body.get("response_format") not in (None, {"type": "text"}):
            raise Unsupported("unsupported response format")
        tools = body.get("tools") or []
        if (body.get("tool_choice") not in (None, "auto") or
                tools and (not chat or body.get("parallel_tool_calls") is False)):
            raise Unsupported("unsupported tool options")
        _schemas(tools)
        if not chat:
            prompt = body.get("prompt")
            if isinstance(prompt, str):
                return self._encode(prompt, True)
            if not isinstance(prompt, list) or not prompt:
                raise ValueError("expected a prompt or token IDs")
            if isinstance(prompt[0], (str, list)):
                raise Unsupported("batched prompts")
            for token in prompt:
                if type(token) is not int or not 0 <= token < _VOCAB:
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
        history = [_message(m) for m in messages]
        names = {}
        for msg in history:
            for call in msg.get("tool_calls", []):
                if call["id"] in names:
                    raise ValueError("duplicate tool call ID")
                names[call["id"]] = call["function"]["name"]
            if msg["role"] == "tool":
                name = names.pop(msg["tool_call_id"], None)
                if not name:
                    raise ValueError("unknown tool call ID")
                msg["name"] = name
        prompt = self.template.render(
            messages=history, reasoning_effort=effort, **({"tools": tools} if tools else {}),
            add_generation_prompt=True, bos_token=self.bos,
            current_date=datetime.now(timezone.utc).date().isoformat())
        return self._encode(prompt, False)

    @cached_property
    def _piece(self):
        # Only validated ordinary IDs reach this lookup, so the cache is
        # bounded by the vocabulary. UTF-8 state stays local to each stream.
        lookup = self.tok.id_to_token

        @cache
        def piece(token: int) -> bytes:
            return lookup(token).translate(_BYTES).encode("latin1")

        return piece

    def stream(self, chat: bool):
        return _Stream(self._piece, chat)


class StopDecoder:
    """Match stops in visible text after UTF-8 decoding, across verifier rounds."""

    def __init__(self, decoder, stops: list[str]):
        self.decoder = decoder
        self.stops = stops
        self.pending = ""
        self.stopped = False

    def feed(self, ids: list[int], done: bool) -> list[dict[str, str]]:
        if self.stopped:
            return []
        deltas = self.decoder.feed(ids, done)
        if not self.stops:
            return deltas
        output = []
        for delta in deltas:
            if "content" not in delta:
                output.append(delta)
                continue
            text = self.pending + delta["content"]
            # Stop at the first completed match, breaking ties by longest
            # match. This gives the same answer for every chunk size.
            matches = [(i + len(s), i) for s in self.stops if (i := text.find(s)) >= 0]
            if matches:
                self.stopped = True
                _, cut = min(matches)
                if cut:
                    output.append({"content": text[:cut]})
                return output

            # Only a suffix that could still become a stop must be held.
            cut = len(text)
            for stop in self.stops:
                for n in range(min(len(text), len(stop) - 1), len(text) - cut, -1):
                    if text.endswith(stop[:n]):
                        cut = len(text) - n
                        break
            self.pending = text[cut:]
            if cut:
                output.append({"content": text[:cut]})
        if self.pending and (done or self.decoder.finished):
            output.append({"content": self.pending})
            self.pending = ""
        return output


# Invert the ByteLevel alphabet. Non-printing bytes occupy consecutive code points
# from U+0100. Decoding each token separately as UTF-8 would corrupt split scalars.
_BYTES = dict(enumerate((i for i in range(256)
                         if not (33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255)), 256))


class _Stream:
    def __init__(self, piece, chat):
        self.piece = piece
        self.chat = chat
        self.header = bytearray() if chat else None
        self.channel = None if chat else "content"
        self.utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        self.started = self.finished = False
        self.spaces = []
        self.tool_names = None
        self.tool_name = None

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
        if final and self.tool_name:
            deltas.append({"tool_end": self.tool_name})
            self.tool_name = None

    def feed(self, ids: list[int], done: bool) -> list[dict[str, str]]:
        deltas = []
        data = bytearray()
        for token in ids:
            if self.finished:
                break
            if type(token) is not int or not 0 <= token < _VOCAB:
                raise ValueError("invalid generated token")
            if token < _BOS:
                piece = self.piece(token)
                if self.header is not None:
                    self.header.extend(piece)
                    if len(self.header) > 80:
                        if self.tool_names is not None:
                            raise ValueError("invalid recipient")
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
                elif self.tool_names is not None:
                    if recipient == b"to=commentary":
                        self.channel = "content"
                    elif recipient.startswith(b"to=") and recipient[3:].decode() in self.tool_names:
                        self.tool_name = recipient[3:].decode()
                        self.channel = "tool_fragment"
                    else:
                        raise ValueError("unknown function recipient")
                self.header = None
        self._flush(data, done, deltas)
        self.finished |= done
        return deltas
