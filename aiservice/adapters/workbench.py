"""Research Workbench's Client on the shared client (same contract as experiments/workbench/brain.py Client, wcwgau).

Kept: chat(messages, schema, max_tokens, temperature, seed, metadata, tools) -> (text, usage) with usage keys
prompt_tokens, completion_tokens, finish_reason, ms, tool_calls (the server's own, for bench.parse_native); the
Workbench grades JSON itself, so the answer comes back unchecked (check_output=False) and a cut-off is not an error;
activity/1.0 metadata (request_id, conversation, keep, priority, ...) goes to serve.py only when meta=True;
HTTP failures still raise (the Workbench's journal records them).
New: usage also has call_id, and tool_calls_parsed (the shared parser's ToolCall list, validated).
"""
from __future__ import annotations

from ..client import ModelClient
from ..profiles import Profile
from ..tools import Tool


class WorkbenchClient:
    def __init__(self, url, meta=True, timeout=1800, model="bonsai", sink=None, transcript_path=None):
        prof = Profile("workbench", url.rstrip("/") + "/v1", model, server="serve" if meta else "generic",
                       timeout_s=timeout, top_p=0.95, top_k=20)
        self.client = ModelClient(prof, sink=sink, transcript_path=transcript_path)
        self.url, self.meta, self.timeout, self.model = url.rstrip("/"), meta, timeout, model

    def chat(self, messages, schema, max_tokens, temperature=0.0, seed=1, metadata=None, tools=None):
        md = dict(metadata or {})
        rid = md.pop("request_id", None)
        tool_objs = [Tool(t["function"]["name"], t["function"].get("description", ""),
                          t["function"].get("parameters") or {"type": "object", "properties": {}}) for t in tools or []]
        r = self.client.chat(messages, schema=schema, max_tokens=max_tokens, temperature=temperature, seed=seed,
                             think=False, tools=tool_objs or None, request_id=rid,
                             activity=md if self.meta else None, check_output=False,
                             tags={"app": "workbench", "conversation": md.get("conversation")})
        server_calls = (r.raw or {}).get("choices", [{}])[0].get("message", {}).get("tool_calls")
        text = (r.raw or {}).get("choices", [{}])[0].get("message", {}).get("content") or ""
        return text, {"prompt_tokens": r.usage.prompt_tokens or 0, "completion_tokens": r.usage.completion_tokens or 0,
                      "finish_reason": r.finish_reason, "ms": r.record.latency_ms, "tool_calls": server_calls,
                      "tool_calls_parsed": r.tool_calls, "call_id": r.record.call_id}
