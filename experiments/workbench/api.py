"""Read-only JSON API over the Workbench journal, for the dashboard (stage 4), the iPhone and Discord (stage 6).

Binds to 127.0.0.1 only (reach it with an SSH tunnel, like the mind dashboard). GET only in stage 1: stepping in
(answers, notes, cancels) goes through wb.py until the dashboard has its own authenticated path.

  GET /api/runs                               runs, newest first
  GET /api/runs/<run>                         run record
  GET /api/runs/<run>/tree                    task tree with attempts, findings and artifacts per task
  GET /api/runs/<run>/events?after=N&limit=M  journal events after seq N (poll with the last seq you saw)
  GET /api/runs/<run>/stream?after=N          server-sent events: the same events as they are written
  GET /api/tasks/<task>                       one task with context_for() (what its worker sees)
  GET /api/library?q=words                    verified / reviewed solutions from every run
  GET /api/stats                              pass rate by role, size and attempt kind
"""
from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from journal import Workbench, WorkbenchError


def handler(wb: Workbench):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _stream(self, run, after):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            idle = 0
            while True:
                evs = wb.events(run, after=after, limit=200)
                for e in evs:
                    self.wfile.write(f"id: {e['seq']}\nevent: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())
                    after = e["seq"]
                if evs:
                    idle = 0
                else:
                    idle += 1
                    if idle % 30 == 0:
                        self.wfile.write(b": keepalive\n\n")
                    if wb.run(run)["state"] != "running":
                        return
                self.wfile.flush()
                time.sleep(0.5)

        def do_GET(self):
            u = urlparse(self.path)
            qs = {k: v[-1] for k, v in parse_qs(u.query).items()}
            parts = [p for p in u.path.split("/") if p]
            try:
                if parts == ["api", "runs"]:
                    return self._json(wb.runs())
                if len(parts) >= 3 and parts[:2] == ["api", "runs"]:
                    run = parts[2]
                    if len(parts) == 3:
                        return self._json(wb.run(run))
                    if parts[3] == "tree":
                        return self._json(wb.tree(run))
                    if parts[3] == "events":
                        return self._json(wb.events(run, after=int(qs.get("after", 0)),
                                                    limit=min(int(qs.get("limit", 500)), 2000)))
                    if parts[3] == "stream":
                        wb.run(run)
                        return self._stream(run, int(self.headers.get("Last-Event-ID") or qs.get("after", 0)))
                if len(parts) == 3 and parts[:2] == ["api", "tasks"]:
                    return self._json({"task": wb.task(parts[2]), "context": wb.context_for(parts[2]),
                                       "attempts": wb.attempts(parts[2])})
                if parts == ["api", "library"]:
                    return self._json(wb.library(qs.get("q")))
                if parts == ["api", "stats"]:
                    return self._json(wb.scale_stats())
                return self._json({"error": "not found"}, 404)
            except WorkbenchError as e:
                return self._json({"error": str(e)}, 404)
            except (BrokenPipeError, ConnectionResetError):
                return None
    return H


def make_server(wb, port=8091, host="127.0.0.1"):
    return ThreadingHTTPServer((host, port), handler(wb))


def serve(wb, port=8091):
    srv = make_server(wb, port)
    print(f"workbench API on http://127.0.0.1:{port}/api/runs")
    srv.serve_forever()
