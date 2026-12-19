"""Broadcast events (broadcast/0.1): the only thing the studio is allowed to show.

The rule (Reuben, 2026-12-19): the broadcast shows real work and never invents activity. So every event that reaches
the screen comes from a source adapter reading something that really happened (a Workbench journal entry, a ChessBot
reply, a DreamForge operation list, a git commit, a sensor reading, a programme entry a person wrote), and carries a
`ref` saying exactly where: "workbench:<run>#<seq>", "chess:<game>#<ply>", "git:<sha>", "system:nvidia-smi". The hub
refuses an event without one. Replayed events keep their original time and are marked `replay`, and the studio says
REPLAY instead of LIVE while it shows them.

Envelope:
  v        "broadcast/0.1"
  seq      hub sequence number (assigned by the hub)
  ts       unix seconds when the hub accepted it
  at       unix seconds when it happened at the source (a replay keeps the recording's value)
  source   one of SOURCES
  kind     one of KINDS[source]
  text     one line for the feed (<= 140 chars, already redacted)
  ref      provenance (required): "<source>:<id>", the prefix must be the event's own source
  level    feed style: info | start | progress | verified | reviewed | failed | finding | result | milestone
  data     source-specific payload for the focus panels (small)
  replay   true when the event comes from a recording (shown as REPLAY)
  archive  true when it presents something that happened earlier (a past result, an earlier painting played back,
           earlier commits): shown as ARCHIVE with its date, never as LIVE
"""
from __future__ import annotations

import re
import time

SCHEMA = "broadcast/0.1"

KINDS = {
    "workbench": ("run_started", "run_finished", "task", "split", "attempt", "check", "diagnosis", "finding",
                  "question", "model", "status"),
    "chess": ("game_started", "move", "analysis", "game_over", "explanation", "status"),
    "dreamforge": ("painting_started", "phase", "painting_done", "status"),
    "git": ("commit", "status"),
    "results": ("result", "card"),
    "system": ("telemetry",),
    "programme": ("schedule",),
    "operator": ("scene", "focus", "message"),
    "commentary": ("line",),
    "director": ("segment",),
}
SOURCES = tuple(KINDS)
LEVELS = ("info", "start", "progress", "verified", "reviewed", "failed", "finding", "result", "milestone")
MAX_TEXT = 140

# Engineering scene rule: nothing sensitive on screen. Applied to every text field before it is accepted.
_REDACT = [
    (re.compile(r"(?i)\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"), "[token]"),
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|live_[0-9]{6,}_[A-Za-z0-9]{20,})"), "[key]"),
    (re.compile(r"(?i)\b(api[_-]?key|token|secret|password|passwd|stream[_-]?key)\s*[:=]\s*\S+"), r"\1=[hidden]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[email]"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[address]"),
    (re.compile(r"/(?:home|Users)/[^/\s]+"), "~"),
    (re.compile(r"\b[A-Za-z0-9+/]{40,}={0,2}"), "[blob]"),
]


class EventError(ValueError):
    pass


def redact(s: str, strict: bool = True) -> str:
    """strict (feed text) also hides IP addresses and long opaque strings; data fields keep them (a FEN or a sha
    is long and opaque too) but still lose tokens, keys, emails and home paths."""
    for i, (rx, rep) in enumerate(_REDACT):
        if strict or i < 4 or i == 5:
            s = rx.sub(rep, s)
    return s


def clip(s: str, n: int = MAX_TEXT) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _clean(obj, depth=0):
    """Redact every string in a payload (focus panels show data fields too)."""
    if depth > 6:
        return None
    if isinstance(obj, str):
        return redact(obj, strict=False)
    if isinstance(obj, dict):
        return {str(k): _clean(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, depth + 1) for v in obj]
    return obj


def make(source, kind, text, ref, level="info", data=None, at=None, archive=False, replay=False):
    """Build an event for the hub (seq and ts are filled in by the hub)."""
    return {"v": SCHEMA, "source": source, "kind": kind, "text": text, "ref": ref, "level": level,
            "data": data or {}, "at": time.time() if at is None else float(at), "archive": archive, "replay": replay}


def validate(ev: dict) -> dict:
    """Check and normalise an event. Raises EventError; never fills in a missing provenance."""
    if not isinstance(ev, dict):
        raise EventError("event must be an object")
    src, kind = ev.get("source"), ev.get("kind")
    if src not in KINDS:
        raise EventError(f"unknown source {src!r}")
    if kind not in KINDS[src]:
        raise EventError(f"unknown kind {kind!r} for {src}")
    ref = ev.get("ref")
    if not isinstance(ref, str) or not ref.strip() or ":" not in ref:
        raise EventError("every event needs a ref saying where it came from (source:id)")
    if not ref.startswith(src + ":") or not ref[len(src) + 1:].strip():
        raise EventError(f"a {src} event's ref must start with '{src}:' and name the item (got {ref[:40]!r})")
    level = ev.get("level", "info")
    if level not in LEVELS:
        raise EventError(f"unknown level {level!r}")
    text = ev.get("text")
    if not isinstance(text, str) or not text.strip():
        raise EventError("text is required")
    data = ev.get("data") or {}
    if not isinstance(data, dict):
        raise EventError("data must be an object")
    at = ev.get("at")
    if not isinstance(at, (int, float)):
        raise EventError("at (when it happened) is required")
    return {"v": SCHEMA, "source": src, "kind": kind, "text": clip(redact(text)), "ref": clip(ref, 200),
            "level": level, "data": _clean(data), "at": float(at), "replay": bool(ev.get("replay", False)),
            "archive": bool(ev.get("archive", False))}
