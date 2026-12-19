"""Usage and error records: one CallRecord per model call, success or failure, in one shape for every consumer.

A record never holds the prompt or the answer: only a sha256 of the request (messages + schema + tools), so repeated
work can be counted without storing user content. A caller that wants the text keeps its own transcript.

Record schema (RECORD_SCHEMA = "aiservice.call/1"), JSON with these keys:
  schema, call_id (call_ + 16 hex), request_id (req_..., sent to serve.py when the profile allows it),
  profile, kind, server, model (as asked), answered_by (model id the server reported),
  started_at (unix s), latency_ms, attempts (1 + technical retries),
  prompt_tokens, completion_tokens, total_tokens (None when the server sent no usage), cost_usd (profile prices; 0 local),
  finish_reason, outcome ("ok" | "error"), error_kind, error_message (<= 300 chars), technical (bool),
  structured ("none" | "json_schema" | "json_object"),
  validation ("full" | "partial": schema had keywords the client can't check, listed in tags.unchecked_keywords |
              "unchecked": check_output=False | "none"), repaired (bool), tool_calls (count), tool_call_errors (count),
  server_request_id (what serve.py echoed, else None), prompt_sha256, tags (caller's dict: role, workload, ...)
"""
from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import os
import secrets
import threading
import time

RECORD_SCHEMA = "aiservice.call/1"


def new_call_id() -> str:
    return "call_" + secrets.token_hex(8)


def new_request_id() -> str:
    return "req_" + secrets.token_hex(8)      # matches serve.py's req_[A-Za-z0-9_-]{4,80}


def prompt_sha256(messages, schema=None, tools=None) -> str:
    return hashlib.sha256(json.dumps([messages, schema, tools], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclasses.dataclass
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @property
    def total_tokens(self):
        if self.prompt_tokens is None and self.completion_tokens is None:
            return None
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)

    def add(self, other: Usage):
        for f in ("prompt_tokens", "completion_tokens"):
            a, b = getattr(self, f), getattr(other, f)
            setattr(self, f, None if a is None and b is None else (a or 0) + (b or 0))


@dataclasses.dataclass
class CallRecord:
    call_id: str
    request_id: str
    profile: str
    kind: str
    server: str
    model: str
    started_at: float
    prompt_sha256: str
    structured: str = "none"
    validation: str = "none"
    answered_by: str | None = None
    latency_ms: int | None = None
    attempts: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float = 0.0
    finish_reason: str | None = None
    outcome: str = "error"
    error_kind: str | None = None
    error_message: str | None = None
    technical: bool = False
    repaired: bool = False
    tool_calls: int = 0
    tool_call_errors: int = 0
    server_request_id: str | None = None
    tags: dict = dataclasses.field(default_factory=dict)
    schema: str = RECORD_SCHEMA

    def set_usage(self, usage: Usage, profile):
        self.prompt_tokens, self.completion_tokens, self.total_tokens = \
            usage.prompt_tokens, usage.completion_tokens, usage.total_tokens
        self.cost_usd = round(((usage.prompt_tokens or 0) * profile.price_in_per_mtok
                               + (usage.completion_tokens or 0) * profile.price_out_per_mtok) / 1e6, 6)

    def finish(self, t0: float):
        self.latency_ms = int((time.time() - t0) * 1000)

    def fail(self, err):
        self.outcome, self.error_kind, self.technical = "error", err.kind, err.technical
        self.error_message = str(err)[:300]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class JsonlSink:
    """Appends records to a JSONL file, one whole line per record, from any number of threads and processes.

    Each record is written under an exclusive flock on the file, in a loop until every byte is out, with O_APPEND:
    whole lines never interleave, whatever their size (tests/aiservice/test_units.py runs 8 processes, including
    records over 1 MB). flock is advisory and local: writers that don't use this class, or a network filesystem
    without lock support, are not covered; give each machine its own file there."""

    def __init__(self, path):
        self.path = str(path)
        self._lock = threading.Lock()
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)

    def __call__(self, record):
        d = record.to_dict() if isinstance(record, CallRecord) else record
        line = (json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n").encode()
        with self._lock:
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                view = memoryview(line)
                while view:
                    view = view[os.write(fd, view):]
            finally:
                os.close(fd)   # closing releases the lock


def read_records(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def summarise(records) -> dict:
    """Totals per profile: calls, errors by kind, tokens, cost, mean latency. Accepts CallRecords or dicts."""
    out = {}
    for r in records:
        r = r.to_dict() if isinstance(r, CallRecord) else r
        s = out.setdefault(r["profile"], {"calls": 0, "ok": 0, "errors": {}, "prompt_tokens": 0,
                                          "completion_tokens": 0, "cost_usd": 0.0, "latency_ms_total": 0})
        s["calls"] += 1
        if r["outcome"] == "ok":
            s["ok"] += 1
        else:
            s["errors"][r["error_kind"]] = s["errors"].get(r["error_kind"], 0) + 1
        s["prompt_tokens"] += r.get("prompt_tokens") or 0
        s["completion_tokens"] += r.get("completion_tokens") or 0
        s["cost_usd"] = round(s["cost_usd"] + (r.get("cost_usd") or 0), 6)
        s["latency_ms_total"] += r.get("latency_ms") or 0
    for s in out.values():
        s["latency_ms_mean"] = round(s.pop("latency_ms_total") / s["calls"]) if s["calls"] else None
    return out
