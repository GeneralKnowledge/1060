"""AI Laboratory Live: the broadcast hub and studio server.

  python3 server.py [--port 8095] [--workbench URL] [--chessbot URL] [--dreamforge DIR] [--git REPO]
                    [--system] [--programme FILE] [--record FILE] [--replay FILE]

Open http://127.0.0.1:8095/ (1920x1080) in a browser or as an OBS Browser Source.

Local only, by design: the server binds to a loopback address and refuses any other (reach it from another machine
with an SSH tunnel). Every request must name a loopback Host (blocks DNS rebinding from a web page). The two
endpoints that change something (POST /api/control, POST /api/events) also need the token from --token-file
(created 0600 at first start) in an X-Broadcast-Token header; /control?token=... passes it to the operator page.
There is no account system: never put this server behind a public address or a reverse proxy.

  GET  /                      the studio (studio/index.html)
  GET  /control               operator page: scene and focus buttons, source health
  GET  /api/state             current on-air state (JSON)
  GET  /api/stream            server-sent events: {"event": ..., "state": ...} on every change
  GET  /api/health            sources and their last error
  POST /api/control           {"scene": "lab|standby|auto", "focus": "ai|chess|dreamforge|engineering|auto"}
  POST /api/events            publish one event (experiment scripts; sources results/programme/operator only)
  GET  /media/dreamforge/...  ops.json files of DreamForge paintings, nothing else

Nothing here streams anywhere: getting the page onto Twitch is a separate, later step (README, "Output").
"""
from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import secrets
import mimetypes
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import events as E  # noqa: E402
from hub import Hub  # noqa: E402

STUDIO = os.path.join(HERE, "studio")


def is_loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def host_of(header):
    """'127.0.0.1:8095' -> '127.0.0.1', '[::1]:8095' -> '::1', 'localhost' -> 'localhost'."""
    h = (header or "").strip()
    if h.startswith("["):
        return h[1:h.find("]")] if "]" in h else ""
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def load_token(path):
    """Read the control token, creating it (0600) the first time."""
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(24) + "\n")
    if os.stat(path).st_mode & 0o077:
        raise SystemExit(f"{path} is readable by other users; chmod 600 it")
    return open(path).read().strip()


def make_handler(hub, sources, token):
    df = next((s for s in sources if s.name == "dreamforge"), None)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path):
            if not path or not os.path.isfile(path):
                return self._send(404, {"error": "not found"})
            ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
            with open(path, "rb") as f:
                self._send(200, f.read(), ctype)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = hub.subscribe()
            try:
                self.wfile.write(f"event: state\ndata: {json.dumps({'event': None, 'state': hub.state()})}\n\n".encode())
                self.wfile.flush()
                while True:
                    try:
                        msg = q.get(timeout=15)
                        self.wfile.write(f"event: state\ndata: {json.dumps(msg, ensure_ascii=False)}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                hub.unsubscribe(q)

        def _host_ok(self):
            if is_loopback(host_of(self.headers.get("Host"))):
                return True
            self._send(403, {"error": "local only"})
            return False

        def do_GET(self):
            if not self._host_ok():
                return
            p = urlparse(self.path).path
            if p == "/control":
                return self._file(os.path.join(STUDIO, "control.html"))
            if p in ("/", "/index.html"):
                return self._file(os.path.join(STUDIO, "index.html"))
            if p.startswith("/studio/"):
                f = os.path.abspath(os.path.join(STUDIO, p[len("/studio/"):]))
                return self._file(f if f.startswith(STUDIO + os.sep) else None)
            if p == "/api/state":
                return self._send(200, hub.state())
            if p == "/api/stream":
                return self._stream()
            if p == "/api/health":
                return self._send(200, {"sources": {s.name: {"alive": s.is_alive(), "error": s.error} for s in sources},
                                        "rejected_events": hub.rejected, "seq": hub.seq})
            if p.startswith("/media/dreamforge/") and df:
                return self._file(df.media_path(p[len("/media/dreamforge/"):]))
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return
            p = urlparse(self.path).path
            if not hmac.compare_digest(self.headers.get("X-Broadcast-Token", ""), token):
                return self._send(401, {"error": "X-Broadcast-Token header missing or wrong"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 256 * 1024:
                    return self._send(413, {"error": "too large"})
                body = json.loads(self.rfile.read(n) or b"{}")
                if p == "/api/control":
                    return self._send(200, hub.control(body.get("scene"), body.get("focus")))
                if p == "/api/events":
                    return self._send(200, hub.publish(body, external=True))
            except (ValueError, E.EventError) as e:
                return self._send(400, {"error": str(e)})
            return self._send(404, {"error": "not found"})
    return H


def build_sources(hub, a):
    out = []
    if a.workbench:
        from sources.workbench import WorkbenchSource
        out.append(WorkbenchSource(hub, a.workbench))
    if a.chessbot:
        from sources.chess_match import ChessSource
        out.append(ChessSource(hub, a.chessbot, move_gap=a.move_gap, standings_path=a.chess_standings,
                               games=a.chess_games))
    if a.dreamforge:
        from sources.dreamforge import DreamForgeSource
        out.append(DreamForgeSource(hub, a.dreamforge, ops_per_s=a.ops_per_s, include_existing=a.dreamforge_existing))
    for repo in a.git or []:
        from sources.git_activity import GitSource
        out.append(GitSource(hub, repo, label=os.path.basename(os.path.abspath(repo)),
                             announce_existing=a.git_announce))
    if a.system:
        from sources.system import SystemSource
        out.append(SystemSource(hub))
    if a.programme:
        from sources.programme import ProgrammeSource
        out.append(ProgrammeSource(hub, a.programme))
    if a.replay:
        from sources.replay import ReplaySource
        out.append(ReplaySource(hub, a.replay, speed=a.replay_speed))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--host", default="127.0.0.1", help="a loopback address; anything else is refused")
    ap.add_argument("--token-file", default="~/.config/lab-broadcast/token",
                    help="token for POST /api/control and /api/events (created 0600 if missing)")
    ap.add_argument("--title", default="BONSAI LABORATORY")
    ap.add_argument("--idle", type=float, default=120.0, help="seconds without activity before standby")
    ap.add_argument("--workbench", help="Workbench API, e.g. http://127.0.0.1:8091")
    ap.add_argument("--chessbot", help="ChessBot service, e.g. http://127.0.0.1:8000")
    ap.add_argument("--chess-games", type=int, help="stop after N games (default: keep playing)")
    ap.add_argument("--chess-standings", help="JSON file that keeps the personality standings")
    ap.add_argument("--move-gap", type=float, default=3.0, help="pause between chess moves (pacing)")
    ap.add_argument("--dreamforge", help="folder DreamForge writes paintings to (ops.json files)")
    ap.add_argument("--dreamforge-existing", action="store_true", help="also play paintings already in the folder")
    ap.add_argument("--ops-per-s", type=float, default=120.0)
    ap.add_argument("--git", action="append", help="repository to watch for commits (repeatable)")
    ap.add_argument("--git-announce", type=int, default=0, help="announce the N latest existing commits at start")
    ap.add_argument("--system", action="store_true", help="GPU/CPU telemetry")
    ap.add_argument("--programme", help="programme.json (planned items, written by a person)")
    ap.add_argument("--record", help="append every accepted event to this JSONL file")
    ap.add_argument("--replay", help="replay a recorded JSONL (shown as REPLAY)")
    ap.add_argument("--replay-speed", type=float, default=1.0)
    a = ap.parse_args(argv)

    if not is_loopback(a.host):
        raise SystemExit(f"refusing to bind {a.host}: the studio has no login; bind 127.0.0.1 and use an SSH tunnel")
    token = load_token(a.token_file)
    hub = Hub(idle_s=a.idle, record_path=a.record, title=a.title)
    sources = build_sources(hub, a)
    for s in sources:
        s.start()

    def ticker():
        while True:
            hub.tick()
            time.sleep(1.0)
    threading.Thread(target=ticker, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(hub, sources, token))
    srv.daemon_threads = True
    print(f"AI Laboratory Live on http://{a.host}:{a.port}/  sources: {', '.join(s.name for s in sources) or 'none'}\n"
          f"operator page: http://{a.host}:{a.port}/control?token=<contents of {a.token_file}>", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
