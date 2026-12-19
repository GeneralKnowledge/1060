"""ModelClient: one OpenAI-compatible chat call, the same way for every consumer.

    from aiservice import ModelClient, get_profile, Tool
    client = ModelClient(get_profile("local-serve"), sink=JsonlSink("runs/ai_calls.jsonl"))
    r = client.chat([{"role": "user", "content": "Name a prime."}], schema={"type": "object", ...})
    r.data, r.usage, r.record

What this stage does: profiles, readiness (readiness.py), OpenAI-compatible requests, structured output (schema sent
to the server AND checked here), tool calls (tools.py), and one CallRecord per call, success or failure.
Not yet (later stages, each to be verified against serve.py before it is relied on): streaming, cancellation
(POST /v1/cancel), Anthropic fallback. request_id is sent to serve.py profiles and its echo is recorded, but the
client never assumes the echo: record.server_request_id is None when the server did not send one.
"""
from __future__ import annotations

import dataclasses
import json
import socket
import threading
import time
import urllib.error
import urllib.request

from .errors import AIServiceError
from .profiles import Profile
from .records import CallRecord, Usage, new_call_id, new_request_id, prompt_sha256
from .structured import extract_json, unsupported_keywords, validate
from .tools import Tool, parse_tool_calls

# activity/1.0 request fields that serve.py accepts (experiments/contracts on the integration line). "cancel" is not
# one: cancelling is POST /v1/cancel {request_id}, a later stage.
ACTIVITY_FIELDS = ("priority", "class", "rank", "deadline_ms", "pausable", "conversation", "keep", "activity_id")

REPAIR = "That was not valid for the requested format ({why}). Reply with the JSON object only."


@dataclasses.dataclass
class Reply:
    text: str                         # the answer (thinking and tool-call blocks removed)
    reasoning: str | None
    finish_reason: str | None
    usage: Usage
    record: CallRecord
    data: object = None               # parsed JSON when a schema / json_object was asked for
    tool_calls: list = dataclasses.field(default_factory=list)   # ToolCall list (each with .errors)
    raw: dict | None = None           # the server's last response body

    @property
    def request_id(self):
        return self.record.request_id


def _http_error(e: urllib.error.HTTPError) -> AIServiceError:
    try:
        body = json.loads(e.read() or b"{}")
        err = body.get("error") or {}
        msg = err.get("message") if isinstance(err, dict) else str(err)
        etype = err.get("type") if isinstance(err, dict) else None
        rid = err.get("request_id") if isinstance(err, dict) else None
    except (ValueError, AttributeError, OSError):
        msg, etype, rid = None, None, None
    msg = f"HTTP {e.code}: {msg or e.reason}"
    if e.code == 409 or etype == "cancelled":
        kind = "cancelled"
    elif e.code in (429, 503) or etype == "server_busy":
        kind = "server_busy"
    elif e.code in (401, 403):
        kind = "auth"
    elif e.code >= 500:
        kind = "server_error"
    else:
        kind = "invalid_request"
    return AIServiceError(kind, msg, status=e.code, request_id=rid)


class ModelClient:
    def __init__(self, profile: Profile, sink=None, transcript_path=None):
        """sink: a callable taking each CallRecord (e.g. records.JsonlSink). transcript_path: opt-in JSONL of the full
        request and answer text, for diagnosing model behaviour; off by default because it holds user content."""
        self.profile = profile
        self.sink = sink
        self.transcript_path = transcript_path
        self._tlock = threading.Lock()

    # ------------------------------------------------------------------ HTTP
    def _headers(self):
        h = {"Content-Type": "application/json"}
        key = self.profile.api_key()
        if key:
            h["Authorization"] = f"Bearer {key}"
        return h

    def request_json(self, method: str, url: str, body=None, timeout=None) -> dict:
        """One HTTP exchange, errors mapped to AIServiceError kinds. Used by chat() and readiness checks."""
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.profile.timeout_s) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raise _http_error(e) from None
        except TimeoutError as e:
            raise AIServiceError("timeout", f"no answer from {url} within {timeout or self.profile.timeout_s} s") from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, (TimeoutError, socket.timeout)):
                raise AIServiceError("timeout", f"no answer from {url}: {e.reason}") from e
            raise AIServiceError("connection", f"{url}: {e.reason}") from e
        except (ConnectionError, OSError) as e:
            raise AIServiceError("connection", f"{url}: {e}") from e
        try:
            return json.loads(raw)
        except ValueError:
            raise AIServiceError("bad_response", f"{url}: answer is not JSON ({raw[:80]!r})") from None

    # ------------------------------------------------------------------ chat
    def build_body(self, messages, *, schema=None, json_object=False, tools=None, max_tokens=None, temperature=None,
                   seed=None, think=None, stop=None, request_id=None, activity=None) -> dict:
        p = self.profile
        body = {"model": p.model, "messages": messages,
                "max_tokens": int(max_tokens if max_tokens is not None else p.max_tokens),
                "temperature": p.temperature if temperature is None else temperature,
                "chat_template_kwargs": {"enable_thinking": p.think if think is None else bool(think)}}
        for k in ("top_p", "top_k"):
            if getattr(p, k) is not None:
                body[k] = getattr(p, k)
        if (seed if seed is not None else p.seed) is not None:
            body["seed"] = seed if seed is not None else p.seed
        if stop:
            body["stop"] = stop
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}
        elif json_object:
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = [t.openai() for t in tools]
        body.update(p.extra_body)
        if p.server == "serve":
            body["request_id"] = request_id
            for k, v in (activity or {}).items():
                if k not in ACTIVITY_FIELDS:
                    raise AIServiceError("invalid_request", f"activity field {k!r} is not one of {', '.join(ACTIVITY_FIELDS)}")
                if v is not None:
                    body[k] = v
        return body

    def _post_chat(self, body, rec: CallRecord) -> dict:
        p = self.profile
        attempt = 0
        while True:
            attempt += 1
            rec.attempts += 1
            try:
                return self.request_json("POST", p.base_url + "/chat/completions", body)
            except AIServiceError as e:
                if not e.technical or attempt > p.retries:
                    raise
                time.sleep(p.retry_backoff_s * attempt)

    @staticmethod
    def _read(out: dict):
        try:
            ch = out["choices"][0]
            msg = ch["message"]
        except (KeyError, IndexError, TypeError):
            raise AIServiceError("bad_response", "the answer has no choices[0].message") from None
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content")
        if reasoning is None and "</think>" in content:
            head, content = content.split("</think>", 1)
            reasoning = head.split("<think>")[-1].strip()
            content = content.lstrip()
        u = out.get("usage") or {}
        usage = Usage(u.get("prompt_tokens"), u.get("completion_tokens"))
        return content, reasoning, ch.get("finish_reason"), usage, msg.get("tool_calls")

    def chat(self, messages: list[dict], *, schema: dict | None = None, json_object: bool = False,
             tools: list[Tool] | None = None, max_tokens: int | None = None, temperature: float | None = None,
             seed: int | None = None, think: bool | None = None, stop=None, request_id: str | None = None,
             activity: dict | None = None, tags: dict | None = None, repair: bool = False,
             strict_tools: bool = False, check_output: bool = True,
             repair_prompt: str | None = None, partial_schema: bool = False) -> Reply:
        """One chat completion. Raises AIServiceError (with .record) on failure; the record goes to the sink either way.
        schema / json_object: the answer must be JSON (and fit the schema): Reply.data. A cut-off answer is a 'length'
        error, an unreadable one 'invalid_json', a misfit 'schema_mismatch'. repair=True allows ONE follow-up turn
        asking for valid JSON (recorded as repaired; never for a cut-off answer); repair_prompt replaces the wording
        ("{why}" is filled with the reason).
        A schema with keywords the local validator doesn't check (e.g. pattern, format) is refused before anything is
        sent ('invalid_request'), so a constraint can never pass unchecked. partial_schema=True sends it anyway and
        records validation="partial" with the unchecked keywords in tags["unchecked_keywords"].
        tools: Reply.tool_calls, each validated; strict_tools=True raises 'invalid_tool_call' if any has errors.
        check_output=False: the schema still goes to the server, but the answer is returned as it came (data parsed
        when possible, else None; no structured error; validation="unchecked"), for callers that grade answers
        themselves."""
        p = self.profile
        request_id = request_id or new_request_id()
        structured = "json_schema" if schema is not None else "json_object" if json_object else "none"
        rec = CallRecord(call_id=new_call_id(), request_id=request_id, profile=p.name, kind=p.kind, server=p.server,
                         model=p.model, started_at=time.time(), structured=structured,
                         prompt_sha256=prompt_sha256(messages, schema, [t.openai() for t in tools or []] or None),
                         tags=dict(tags or {}))
        t0 = time.time()
        usage = Usage()
        out = None
        try:
            if schema is not None and check_output:
                bad = unsupported_keywords(schema)
                if bad and not partial_schema:
                    raise AIServiceError("invalid_request", "schema uses keywords the client cannot check: "
                                         f"{', '.join(sorted(bad))} (pass partial_schema=True to accept a partial check)")
                if bad:
                    rec.tags["unchecked_keywords"] = sorted(bad)
            rec.validation = ("none" if structured == "none" else "unchecked" if not check_output else
                              "partial" if rec.tags.get("unchecked_keywords") else "full")
            body = self.build_body(messages, schema=schema, json_object=json_object, tools=tools, max_tokens=max_tokens,
                                   temperature=temperature, seed=seed, think=think, stop=stop, request_id=request_id,
                                   activity=activity)
            out = self._post_chat(body, rec)
            content, reasoning, finish, u, server_calls = self._read(out)
            usage.add(u)
            rec.answered_by = out.get("model")
            rec.server_request_id = out.get("request_id")
            rec.finish_reason = finish
            self._transcript(rec, body, content, server_calls, finish)
            data = None
            if structured != "none" and not check_output:
                try:
                    data = extract_json(content)
                except ValueError:
                    data = None
            elif structured != "none":
                data, content, finish = self._structured(body, content, finish, schema, repair, rec, usage,
                                                         repair_prompt or REPAIR)
            calls, text = parse_tool_calls(content, server_calls, tools) if tools else ([], content)
            rec.tool_calls = len(calls)
            rec.tool_call_errors = sum(1 for c in calls if c.errors)
            if strict_tools and rec.tool_call_errors:
                bad = next(c for c in calls if c.errors)
                raise AIServiceError("invalid_tool_call", f"{bad.name or '?'}: {'; '.join(bad.errors)[:250]}",
                                     text=content)
            rec.outcome = "ok"
            rec.set_usage(usage, p)
            rec.finish(t0)
            return Reply(text=text if structured == "none" else content, reasoning=reasoning, finish_reason=finish,
                         usage=usage, record=rec, data=data, tool_calls=calls, raw=out)
        except AIServiceError as e:
            rec.fail(e)
            rec.set_usage(usage, p)
            rec.finish(t0)
            e.record = rec
            e.request_id = e.request_id or request_id
            raise
        finally:
            if self.sink:
                self.sink(rec)

    def _structured(self, body, content, finish, schema, repair, rec, usage, repair_prompt):
        for turn in (0, 1):
            if finish == "length":
                raise AIServiceError("length", f"answer cut off at max_tokens={body['max_tokens']}", text=content)
            try:
                data = extract_json(content)
                errs = validate(data, schema) if schema is not None else ([] if isinstance(data, dict) else
                                                                           ["$: expected object"])
                if not errs:
                    return data, content, finish
                kind, why = "schema_mismatch", "; ".join(errs[:5])
            except ValueError as e:
                kind, why = "invalid_json", str(e)
            if not repair or turn == 1:
                raise AIServiceError(kind, why[:300], text=content)
            rec.repaired = True
            body = dict(body, messages=body["messages"] + [{"role": "assistant", "content": content},
                                                           {"role": "user", "content": repair_prompt.replace("{why}", why[:300])}])
            out = self._post_chat(body, rec)
            content, _, finish, u, _ = self._read(out)
            usage.add(u)
            rec.finish_reason = finish
        raise AssertionError("unreachable")

    def _transcript(self, rec, body, content, server_calls, finish):
        if not self.transcript_path:
            return
        line = json.dumps({"call_id": rec.call_id, "request_id": rec.request_id, "at": rec.started_at,
                           "tags": rec.tags, "messages": body["messages"], "schema": "response_format" in body,
                           "tools": [t["function"]["name"] for t in body.get("tools", [])], "reply": content,
                           "tool_calls": server_calls, "finish": finish}, ensure_ascii=False)
        with self._tlock, open(self.transcript_path, "a") as f:
            f.write(line + "\n")
