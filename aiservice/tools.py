"""Tool-call handling: define tools once, read the calls back the same way from every server.

Servers differ (checked against the code, 2026-12-19):
  - llama-server (with --jinja) parses calls itself and returns message.tool_calls, arguments as a JSON string.
  - serve.py passes "tools" to the model's chat template but does NOT parse the answer: the calls arrive inside
    message.content as <tool_call> blocks, in Qwen3.5's XML-parameter form
        <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
    or, from other Qwen templates, the JSON form <tool_call>{"name": ..., "arguments": {...}}</tool_call>.
This module reads all three, converts XML parameter text by the tool's own schema (never guessing beyond it), and
validates every call's arguments against that schema. A call that can't be read, names an unknown tool, or breaks the
schema is returned with errors; the caller decides what to do (tell the model, stop). Nothing here runs a tool.
"""
from __future__ import annotations

import dataclasses
import json
import re
import secrets

from .structured import strip_think, validate


@dataclasses.dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict = dataclasses.field(default_factory=lambda: {"type": "object", "properties": {}})

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.name):
            raise ValueError(f"tool name {self.name!r}: 1-64 of [A-Za-z0-9_-]")

    def openai(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@dataclasses.dataclass
class ToolCall:
    id: str
    name: str | None
    arguments: dict | None
    source: str                 # "server" (message.tool_calls) | "xml" | "json" (blocks in the text)
    raw: str = ""
    errors: list = dataclasses.field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors

    def openai(self) -> dict:
        """As an assistant message's tool_calls entry (arguments as a JSON string, the OpenAI form)."""
        return {"id": self.id, "type": "function",
                "function": {"name": self.name, "arguments": json.dumps(self.arguments or {}, ensure_ascii=False)}}


def _call_id():
    return "call_" + secrets.token_hex(8)


def _convert(v: str, s):
    """An XML parameter arrives as text: convert it by the parameter's declared type only."""
    v = v.removeprefix("\n")
    v = v.removesuffix("\n")
    types = (s or {}).get("type")
    types = types if isinstance(types, list) else [types] if types else []
    if types == ["string"] or not types:
        return v if types else _maybe_json(v)
    x = _maybe_json(v)
    return v if (x is v and "string" in types) else x


def _maybe_json(v):
    try:
        return json.loads(v)
    except (json.JSONDecodeError, ValueError):
        return v


_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
_FUNC = re.compile(r"<function=([^>\s]+)>")
_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)


def parse_tool_calls(content: str, server_calls, tools) -> tuple[list[ToolCall], str]:
    """-> (calls, the answer text without the calls). tools: list of Tool (the ones offered in this request)."""
    by_name = {t.name: t for t in tools or []}
    calls: list[ToolCall] = []
    text = strip_think(content or "")
    if server_calls:
        for tc in server_calls:
            f = tc.get("function", tc) if isinstance(tc, dict) else {}
            a = f.get("arguments", {})
            errs = []
            if isinstance(a, str):
                try:
                    a = json.loads(a) if a.strip() else {}
                except json.JSONDecodeError:
                    errs.append("arguments are not valid JSON")
                    a = None
            calls.append(ToolCall(tc.get("id") or _call_id(), f.get("name"), a, "server",
                                  json.dumps(tc, ensure_ascii=False)[:500], errs))
    else:
        for b in _BLOCK.findall(text):
            m = _FUNC.search(b)
            if m:
                name = m.group(1)
                props = (by_name[name].parameters.get("properties") or {}) if name in by_name else {}
                args = {k: _convert(v, props.get(k)) for k, v in _PARAM.findall(b)}
                calls.append(ToolCall(_call_id(), name, args, "xml", b.strip()[:500]))
                continue
            i = b.find("{")
            obj = None
            if i >= 0:
                try:
                    obj, _ = json.JSONDecoder().raw_decode(b[i:])
                except json.JSONDecodeError:
                    obj = None
            if not isinstance(obj, dict) or "name" not in obj:
                calls.append(ToolCall(_call_id(), None, None, "json", b.strip()[:500], ["could not read the <tool_call> block"]))
                continue
            a = obj.get("arguments", obj.get("parameters", {}))
            errs = []
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except json.JSONDecodeError:
                    errs.append("arguments are not valid JSON")
                    a = None
            calls.append(ToolCall(_call_id(), obj["name"], a, "json", b.strip()[:500], errs))
        if calls:
            text = text.split("<tool_call>")[0].strip()
    for c in calls:
        if c.errors:
            continue
        if c.name not in by_name:
            c.errors.append(f"unknown tool {c.name!r}" + (f" (offered: {', '.join(by_name)})" if by_name else ""))
        elif not isinstance(c.arguments, dict):
            c.errors.append("arguments must be an object")
        else:
            c.errors += validate(c.arguments, by_name[c.name].parameters, "args")
    return calls, text


def assistant_message(text: str, calls: list[ToolCall]) -> dict:
    """The assistant turn to put back into the conversation before the tool results."""
    m = {"role": "assistant", "content": text or ""}
    if calls:
        m["tool_calls"] = [c.openai() for c in calls]
    return m


def tool_result_message(call: ToolCall, content) -> dict:
    return {"role": "tool", "tool_call_id": call.id, "name": call.name,
            "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)}
