"""Probe Swift image input with identical prompts and different PNG pixels."""

import argparse
import base64
import json
import struct
import urllib.request
import zlib
from pathlib import Path


def solid_png(rgb, size):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    scanlines = (b"\0" + bytes(rgb) * size) * size
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18749)
    parser.add_argument("--cliproxy", action="store_true")
    args = parser.parse_args()
    headers = {"Content-Type": "application/json"}
    model = "swift-qwen4-35b-a3b"
    if args.cliproxy:
        args.port = 8317
        model = "local/" + model
        key = Path.home() / ".config/cliproxyapi/client-api-key"
        headers["Authorization"] = "Bearer " + key.read_text().strip()

    def chat(content):
        body = dict(model=model, temperature=0, max_tokens=32, enable_thinking=False,
                    reasoning_effort="none" if args.cliproxy else "off",
                    presence_penalty=0, messages=[dict(role="user", content=content)])
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=180) as response:
            data = json.load(response)
        answer = data["choices"][0]["message"]["content"].strip()
        print(model, answer, flush=True)
        return answer.lower().strip(".*! ")

    for name, pixel, size in [("red", (255, 0, 0), 256), ("blue", (0, 0, 255), 1024)]:
        answer = chat([dict(type="image_url", image_url=dict(url=solid_png(pixel, size))),
                       dict(type="text", text="What color fills the picture? Reply with one word.")])
        if answer != name:
            raise SystemExit(f"Expected {name}, got {answer!r}")
    if chat("Reply with only the word OK") != "ok":
        raise SystemExit("Text check failed after image prefill")


if __name__ == "__main__":
    main()
