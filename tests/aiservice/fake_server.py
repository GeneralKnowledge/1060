"""A scripted OpenAI-compatible server for the client tests (stdlib, one thread per request).

Each POST /v1/chat/completions takes the next scripted step: a dict reply ("content", "finish_reason", "tool_calls",
"usage", "echo_request_id", "model") or an int HTTP status with an error body. The bodies it received are kept.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeServer:
    def __init__(self, models=("bonsai-9b",), health=200, cancel=True, n_ctx=None):
        self.steps, self.bodies, self.models, self.health, self.cancel, self.n_ctx = [], [], list(models), health, cancel, n_ctx
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path.startswith("/health"):
                    if fake.health is None:
                        return self._json(404, {"error": {"message": "not found"}})
                    return self._json(fake.health, {"status": "ok"} if fake.health == 200 else
                                      {"error": {"code": fake.health, "message": "Loading model"}})
                if self.path.startswith("/v1/models"):
                    return self._json(200, {"object": "list", "data": [
                        {"id": m, "object": "model", **({"meta": {"n_ctx": fake.n_ctx}} if fake.n_ctx else {})}
                        for m in fake.models]})
                return self._json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path.startswith("/v1/cancel"):
                    if not fake.cancel:
                        return self._json(404, {"error": {"message": "not found"}})
                    return self._json(200, {"request_id": body.get("request_id"), "result": "unknown"})
                fake.bodies.append(body)
                step = fake.steps.pop(0) if fake.steps else {"content": "ok"}
                if isinstance(step, int):
                    etype = {503: "server_busy", 409: "cancelled", 400: "invalid_request_error"}.get(step)
                    return self._json(step, {"error": {"message": f"scripted {step}", "type": etype}})
                if step == "drop":
                    self.close_connection = True
                    self.connection.close()
                    return None
                msg = {"role": "assistant", "content": step.get("content", "")}
                if "tool_calls" in step:
                    msg["tool_calls"] = step["tool_calls"]
                if "reasoning" in step:
                    msg["reasoning_content"] = step["reasoning"]
                out = {"id": "chatcmpl-1", "object": "chat.completion", "model": step.get("model", fake.models[0]),
                       "choices": [{"index": 0, "message": msg, "finish_reason": step.get("finish_reason", "stop")}]}
                if step.get("usage", True):
                    out["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
                if step.get("echo_request_id") and body.get("request_id"):
                    out["request_id"] = body["request_id"]
                return self._json(200, out)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
