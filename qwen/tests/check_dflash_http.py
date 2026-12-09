import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:18973")
args = parser.parse_args()


def request(prompt, temperature=0, stream=False):
    body = {
        "model": "terminal-rsi-27b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0,
        "seed": 42,
        "stream": stream,
    }
    query = Request(args.url + "/v1/chat/completions", json.dumps(body).encode(),
                    {"Content-Type": "application/json"})
    with urlopen(query, timeout=120) as response:
        data = response.read().decode()
    if stream:
        assert "data: [DONE]" in data
        chunks = [json.loads(line[6:]) for line in data.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        assert any(chunk.get("choices") for chunk in chunks)
        return data
    result = json.loads(data)
    assert result["usage"]["completion_tokens"] > 0
    assert result["choices"]
    return result


with urlopen(args.url + "/health", timeout=10) as response:
    assert response.status == 200
prompt = ("Use Python standard library only. Keep the code easy to read. " * 40
          + "Write a CLI for computing file checksums.")
first = request(prompt)
request("Explain binary search and give an implementation.")
restored = request(prompt)
assert first["choices"][0]["message"] == restored["choices"][0]["message"]
assert restored["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
with ThreadPoolExecutor(max_workers=2) as executor:
    futures = [executor.submit(request, text, 0.6) for text in
               ["Write a Python Fibonacci function.", "Explain a hash table."]]
    for future in futures:
        future.result()
request("Write a Python function to reverse a string.", 0.6, True)
print("HTTP DFlash health, greedy prefix restore, queued concurrent sampling, SSE: PASS")
print("Restored cached tokens:", restored["usage"]["prompt_tokens_details"]["cached_tokens"])
