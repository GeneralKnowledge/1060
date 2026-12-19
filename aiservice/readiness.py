"""Readiness checks: is the profile's server up, serving a model, and (with probe=True) answering?

Steps, each recorded with its time and evidence:
  health   GET {root}/health                       serve.py and llama-server answer {"status": "ok"} once loaded
  models   GET {base}/models                       the served model ids (+ n_ctx from serve.py's meta)
  answer   one tiny chat completion (probe only)   max_tokens 8, temperature 0
  json     one tiny schema-constrained completion (probe only)

Capabilities are reported with a status, never assumed from the interface:
  verified       seen working in this check
  unsupported    the server said no: it rejected the request (4xx), has no such route (404), or plainly doesn't do it
                 in this mode (request_id not echoed)
  probe_failed   the server took the request but the capability could not be demonstrated (e.g. the model's answer
                 was cut off or broke the schema; that says as much about the model as about the server)
  endpoint_only  the endpoint answers, but the behaviour behind it was not exercised (cancel: a random id is
                 answered "unknown"; that proves the route exists, not that cancelling works)
  unverified     not tested (streaming, server-side tool-call parsing, anything when the probe isn't run)
CAPABILITY_STATUSES lists them.
Readiness never cancels or changes anything on the server.

serve.py's /health says "ok" as soon as the HTTP server runs (the engine loads before it binds), so ready = health ok
AND /models lists a model. A different served id is accepted when the server serves exactly one model (serve.py names
it after the GGUF file, whatever "model" the request says); the mismatch is reported.
"""
from __future__ import annotations

import time

from .client import ModelClient
from .errors import AIServiceError
from .records import new_request_id

CAPABILITY_STATUSES = ("verified", "unsupported", "probe_failed", "endpoint_only", "unverified")
# a probe error of these kinds means the server refused; any other means it took the request and it didn't work out
REFUSED = ("invalid_request", "auth")

PROBE_SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
                "additionalProperties": False}


def _step(fn):
    t0 = time.time()
    try:
        out = fn()
        return {"ok": True, "ms": int((time.time() - t0) * 1000), **(out or {})}
    except AIServiceError as e:
        return {"ok": False, "ms": int((time.time() - t0) * 1000), "error_kind": e.kind, "error": str(e)[:300]}


def check_ready(profile, probe: bool = False, timeout: float = 10.0, client: ModelClient | None = None) -> dict:
    c = client or ModelClient(profile)
    rep = {"profile": profile.name, "server": profile.server, "base_url": profile.base_url, "model": profile.model,
           "checked_at": time.time(), "probe": probe}
    rep["health"] = _step(lambda: {"body": c.request_json("GET", profile.root_url + "/health", timeout=timeout)})
    if rep["health"]["ok"] and str(rep["health"]["body"].get("status", "ok")).lower() not in ("ok", "ready"):
        rep["health"].update(ok=False, error_kind="server_busy", error=f"health status {rep['health']['body']}")

    def models():
        out = c.request_json("GET", profile.base_url + "/models", timeout=timeout)
        data = out.get("data") or out.get("models") or []
        ids = [m.get("id") or m.get("name") for m in data if isinstance(m, dict)]
        match = "exact" if profile.model in ids else "single_model_server" if len(ids) == 1 else "missing"
        meta = (data[0].get("meta") or {}) if len(data) == 1 and isinstance(data[0], dict) else {}
        return {"ids": ids, "match": match, "n_ctx": meta.get("n_ctx")}
    rep["models"] = _step(models)
    if rep["models"]["ok"] and rep["models"]["match"] == "missing":
        rep["models"].update(ok=False, error_kind="config",
                             error=f"model {profile.model!r} not served (served: {rep['models']['ids']})")

    caps = {"streaming": {"status": "unverified", "evidence": "not used by this stage"},
            "server_tool_calls": {"status": "unverified",
                                  "evidence": "client parses message.tool_calls and <tool_call> text either way"}}
    rep["capabilities"] = caps
    if probe and rep["models"]["ok"]:
        rid = new_request_id()
        holder = {}

        def answer():
            r = c.chat([{"role": "user", "content": "Reply with the word ok."}], max_tokens=8, temperature=0,
                       request_id=rid, tags={"purpose": "readiness"})
            holder["r"] = r
            return {"finish_reason": r.finish_reason, "answered_by": r.record.answered_by,
                    "completion_tokens": r.usage.completion_tokens, "latency_ms": r.record.latency_ms}
        rep["answer"] = _step(answer)
        if "r" in holder:
            echo = holder["r"].record.server_request_id
            if profile.server != "serve":
                caps["request_id_echo"] = {"status": "unverified", "evidence": "only sent to server=serve profiles"}
            elif echo == rid:
                caps["request_id_echo"] = {"status": "verified", "evidence": f"sent {rid}, echoed"}
            else:
                caps["request_id_echo"] = {"status": "unsupported",
                                           "evidence": f"sent {rid}, echoed {echo!r} (serve.py echoes only with "
                                                       "--agents N --agent-policy)"}
        rep["json"] = _step(lambda: {"data": c.chat([{"role": "user", "content": 'Reply {"ok": true} as JSON.'}],
                                                    schema=PROBE_SCHEMA, max_tokens=32, temperature=0,
                                                    tags={"purpose": "readiness"}).data})
        if rep["json"]["ok"]:
            caps["json_schema"] = {"status": "verified", "evidence": "schema-constrained answer parsed and validated"}
        else:
            caps["json_schema"] = {"status": "unsupported" if rep["json"].get("error_kind") in REFUSED else
                                   "probe_failed", "evidence": f"{rep['json'].get('error_kind')}: "
                                                               f"{rep['json'].get('error', '')[:150]}"}
        if profile.server == "serve":
            def cancel_route():
                out = c.request_json("POST", profile.root_url + "/v1/cancel", {"request_id": new_request_id()},
                                     timeout=timeout)
                return {"result": out.get("result")}
            st = _step(cancel_route)
            caps["cancel"] = ({"status": "endpoint_only", "evidence": f"random id answered {st.get('result')!r}; "
                                                                       "cancelling itself not exercised"}
                              if st["ok"] else
                              {"status": "unsupported" if st.get("error_kind") in REFUSED else "probe_failed",
                               "evidence": st.get("error", "")[:150]})
        else:
            caps["cancel"] = {"status": "unverified", "evidence": "no cancel route in the OpenAI API"}
    else:
        caps.setdefault("cancel", {"status": "unverified", "evidence": "probe not run"})
        caps.setdefault("json_schema", {"status": "unverified", "evidence": "probe not run"})
        caps.setdefault("request_id_echo", {"status": "unverified", "evidence": "probe not run"})

    if rep["health"].get("error_kind") == "server_busy":
        status = "loading"          # llama-server answers /health 503 while the model loads
    elif not rep["health"]["ok"] and not rep["models"]["ok"]:
        status = "unreachable" if rep["health"].get("error_kind") in ("connection", "timeout") else "error"
    elif not rep["models"]["ok"]:
        status = "up_no_model"
    elif probe:
        status = "answers" if rep.get("answer", {}).get("ok") else "not_answering"
    else:
        status = "model_ok"
    rep["status"] = status
    rep["ready"] = status in ("model_ok", "answers")
    warnings = []
    if rep["models"].get("match") == "single_model_server":
        warnings.append(f"profile model {profile.model!r} differs from the served id {rep['models']['ids'][0]!r}")
    if not rep["health"]["ok"] and rep["models"]["ok"]:
        warnings.append("no /health route; readiness taken from /models")
    rep["warnings"] = warnings
    return rep
