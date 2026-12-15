"""Exercise llama-swap's startup probes against a running native server."""
import json
import sys
from http.client import HTTPConnection

for method, path, expected in [
    ("GET", "/health", 200),
    ("GET", "/", 200),
    ("GET", "/missing", 404),
    ("POST", "/", 404),
]:
    conn = HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=10)
    try:
        conn.request(method, path)
        response = conn.getresponse()
        print(method, path, response.status)
        assert response.status == expected
        if expected == 200:
            assert json.load(response) == {"status": "ok"}
    finally:
        conn.close()
