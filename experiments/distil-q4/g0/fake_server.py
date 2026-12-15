#!/usr/bin/env python3
"""DRY-run stand-in for llama-server (g0_entry.sh DRY=1): /health, /v1/chat/completions, /apply-template,
/tokenize and /completion with n_probs, deterministic junk.  Tests plumbing only, never quality."""
import argparse
import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/v1/chat/completions":
            txt = "Working it out.\nAnswer: 42\n\\boxed{42}\n```python\ndef f(*a):\n    return 42\n```"
            self._send({"choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                        "usage": {"completion_tokens": 20, "prompt_tokens": 50}})
        elif self.path == "/apply-template":
            self._send({"prompt": "<|im_start|>user\n" + body["messages"][0]["content"] + "<|im_end|>\n"})
        elif self.path == "/tokenize":
            self._send({"tokens": [ord(c) % 5000 for c in body["content"][:200]]})
        elif self.path == "/completion":
            ids = body["prompt"]
            rng = random.Random(len(ids))
            out = []
            for i in range(body.get("n_predict", 1)):
                tops = sorted(({"id": rng.randrange(100), "logprob": -rng.random() * 5} for _ in range(body.get("n_probs", 20))),
                              key=lambda t: -t["logprob"])
                out.append({"id": tops[0]["id"], "top_logprobs": tops})
            self._send({"content": "x", "completion_probabilities": out})
        else:
            self.send_error(404)


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ThreadingHTTPServer(("127.0.0.1", ap.parse_args().port), H).serve_forever()
