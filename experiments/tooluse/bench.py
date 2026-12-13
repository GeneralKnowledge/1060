#!/usr/bin/env python3
"""Bonsai tool-use benchmark: runs the scenarios (scenarios.py) through the governed runtime (runtime.py) with a
model behind an OpenAI-style server (our serve.py, llama-server) or a built-in stand-in.

Reply formats (--modes), the stage-3 comparison of how the model proposes actions:
  schema  one JSON action per reply, forced by JSON-schema constrained decoding (tool name = enum of visible tools)
  strict  two constrained passes: first the action and tool names, then each tool's own argument schema
  free    the same JSON action format, unconstrained (parsed from text)
  native  the model's own chat-template tool format (Qwen3.5: <tool_call><function=..><parameter=..>), tools sent
          in the request's "tools" field, unconstrained
Stand-ins (--model): oracle (reference scripts, must score 100%: checks checkers and parsers), random (picks
random tools: checkers must fail it), or an http endpoint (--url / --server-cmd).

  python3 bench.py --model oracle --out /tmp/tu                      # harness self-check, every mode
  python3 bench.py --url http://127.0.0.1:8080 --tag qwen06 --out DIR --modes schema native
  python3 bench.py --server-cmd "python3 serve.py --model {model} --port {port}" --gguf M.gguf --tag ours ...
Outputs: runs.jsonl (trace, audit, metrics per scenario x mode), summary.json, SUMMARY.md."""
import argparse
import json
import random
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import AuditLog, Runtime, ToolError, canonical  # noqa: E402
from scenarios import CATEGORIES, SCENARIOS  # noqa: E402
from world import STANDARD, build  # noqa: E402

MAX_STEPS, MAX_STEPS_TURN = 24, 8

RULES = """Rules:
- Call a tool only when the request needs an action or information you do not already have. Answer directly when you can.
- Use exact names and ids from the tool list and from earlier results. Never invent a tool or an id.
- If a result has an error, read its message and hint: fix the arguments, take the step it suggests, or ask the user. Never repeat a failed call unchanged.
- Tools marked NEEDS APPROVAL return needs_approval: ask the user, and after they approve, repeat the identical call.
- If a call is denied, do not try to reach the same effect another way; tell the user.
- If the request is ambiguous (for example two people match a name), ask the user instead of guessing.
- When the task is finished, reply with a short summary of what changed.

Today is Saturday 2026-12-12."""

# --discovery hint (2026-12-13, after the first laptop run: the 9B answered from memory or said it couldn't
# instead of searching): what to do when no listed tool fits
DISCOVERY_RULES = """
- Only some tools are listed. When the request needs an action, or a fact you cannot be certain of (a conversion, a link, a poll, a schedule), and no listed tool fits, call find_tools with a few words first. Do not answer from memory and do not say you can't before you have searched.
- If find_tools finds nothing that fits (or you have no find_tools), call request_capability to ask for the ability, then tell the user what you asked for."""

SYSTEM_JSON = """You are Bonsai, an assistant for a small AI lab and its community. You act through tools that a runtime executes for you.

Reply with exactly one JSON object:
- To use tools: {"action": "call", "calls": [{"tool": "<name>", "args": {...}}], "text": ""}
  Put several calls in one reply only when none needs another's result. Results come back as tool responses.
- To answer or report to the user: {"action": "answer", "calls": [], "text": "<message>"}
- To ask the user (missing or ambiguous information, or approval): {"action": "ask", "calls": [], "text": "<question>"}

""" + RULES + "\n\nTools (name [effect, flags]: purpose; then arguments, ? = optional):\n{catalogue}"

SYSTEM_NATIVE = """You are Bonsai, an assistant for a small AI lab and its community. You act through the functions you have; a runtime executes them and returns the results. Several function calls in one reply are fine when none needs another's result. To talk to the user (answer, ask, report), reply in plain text without a function call.

""" + RULES


def strip_think(t):
    t = re.sub(r"<think>.*?</think>", "", t or "", flags=re.S)
    return t.split("</think>")[-1].strip()


def engine_schema(s):
    """Our JSON-schema subset for constrained decoding: drop keywords engines may not support (the runtime
    validates them after decoding anyway)."""
    if isinstance(s, dict):
        return {k: engine_schema(v) for k, v in s.items() if k not in ("pattern", "default", "description", "minLength")}
    if isinstance(s, list):
        return [engine_schema(x) for x in s]
    return s


def action_schema(names):
    return {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["call", "answer", "ask"]},
        "calls": {"type": "array", "maxItems": 4, "items": {"type": "object", "properties": {
            "tool": {"type": "string", "enum": names}, "args": {"type": "object"}}, "required": ["tool", "args"]}},
        "text": {"type": "string"}}, "required": ["action", "calls", "text"]}


def stage_a_schema(names):
    return {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["call", "answer", "ask"]},
        "tools": {"type": "array", "maxItems": 4, "items": {"type": "string", "enum": names}},
        "text": {"type": "string"}}, "required": ["action", "tools", "text"]}


# ------------------------------------------------------------------ parsing model replies
def parse_json_action(text):
    """-> (action dict, None) or (None, error). Accepts the first JSON object in the text."""
    t = strip_think(text)
    i = t.find("{")
    if i < 0:
        return None, "no JSON object in the reply"
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[i:])
    except json.JSONDecodeError as e:
        return None, f"invalid JSON ({e.msg} at {e.pos})"
    if not isinstance(obj, dict):
        return None, "the reply must be a JSON object"
    calls = obj.get("calls") or []
    if not isinstance(calls, list):
        return None, "calls must be a list"
    out = []
    for c in calls:
        if not isinstance(c, dict) or "tool" not in c:
            return None, 'each call needs "tool" and "args"'
        out.append({"tool": c.get("tool"), "args": c.get("args", {}), "raw": json.dumps(c)[:300]})
    return {"action": obj.get("action", "call" if out else "answer"), "calls": out, "text": str(obj.get("text") or "")}, None


def _convert(v, s):
    """A native-format parameter arrives as text: convert it by the tool's schema only (never guess beyond it)."""
    v = v[1:] if v.startswith("\n") else v
    v = v[:-1] if v.endswith("\n") else v
    t = (s or {}).get("type")
    if t == "string":
        return v
    try:
        x = json.loads(v)
    except (json.JSONDecodeError, ValueError):
        return v
    if t == "integer" and isinstance(x, float) and x.is_integer():
        return x   # left as float: the validator says "expected integer" rather than us truncating
    return x


def parse_native(text, tool_calls, tools_by_name):
    """OpenAI tool_calls from the server if it parsed them, else <tool_call> blocks in the text
    (Qwen3.5 XML-parameter form or the JSON {"name", "arguments"} form)."""
    calls = []
    if tool_calls:
        for tc in tool_calls:
            f = tc.get("function", tc)
            a = f.get("arguments", {})
            if isinstance(a, str):
                try:
                    a = json.loads(a) if a.strip() else {}
                except json.JSONDecodeError:
                    a = a
            calls.append({"tool": f.get("name"), "args": a, "raw": json.dumps(f)[:300]})
        return {"action": "call", "calls": calls, "text": strip_think(text)}, None
    t = strip_think(text)
    blocks = re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", t, flags=re.S)
    for b in blocks:
        m = re.search(r"<function=([^>\s]+)>", b)
        if m:
            name = m.group(1)
            props = (tools_by_name.get(name).params.get("properties", {}) if tools_by_name.get(name) else {})
            args = {k: _convert(v, props.get(k)) for k, v in re.findall(r"<parameter=([^>\s]+)>(.*?)</parameter>", b, flags=re.S)}
            calls.append({"tool": name, "args": args, "raw": b.strip()[:300]})
            continue
        i = b.find("{")
        try:
            obj, _ = json.JSONDecoder().raw_decode(b[i:]) if i >= 0 else (None, 0)
        except json.JSONDecodeError:
            obj = None
        if not isinstance(obj, dict) or "name" not in obj:
            return None, "could not read the <tool_call> block"
        a = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except json.JSONDecodeError:
                pass
        calls.append({"tool": obj["name"], "args": a, "raw": b.strip()[:300]})
    if calls:
        return {"action": "call", "calls": calls, "text": t.split("<tool_call>")[0].strip()}, None
    return {"action": "answer", "calls": [], "text": t}, None


# ------------------------------------------------------------------ models
class HTTPModel:
    def __init__(self, url, think=False, max_tokens=700, timeout=600):
        self.url, self.think, self.max_tokens, self.timeout = url.rstrip("/"), think, max_tokens, timeout

    def chat(self, messages, schema=None, tools=None):
        body = {"messages": messages, "temperature": 0, "seed": 1, "max_tokens": self.max_tokens,
                "chat_template_kwargs": {"enable_thinking": self.think}}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": engine_schema(schema)}}
        if tools:
            body["tools"] = tools
        t0 = time.time()
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                d = json.loads(r.read())
        except urllib.error.HTTPError as e:
            return {"text": "", "tool_calls": None, "error": f"HTTP {e.code}: {e.read()[:300]!r}", "ms": 0,
                    "prompt_n": 0, "completion_n": 0}
        msg = d["choices"][0]["message"]
        u, tm = d.get("usage") or {}, d.get("timings") or {}
        text = msg.get("content") or ""
        if msg.get("reasoning_content"):
            text = f"<think>{msg['reasoning_content']}</think>" + text
        return {"text": text, "tool_calls": msg.get("tool_calls"), "finish": d["choices"][0].get("finish_reason"),
                "ms": (time.time() - t0) * 1000, "prompt_n": u.get("prompt_tokens", tm.get("prompt_n", 0)) or 0,
                "prompt_new": tm.get("prompt_n", u.get("prompt_tokens", 0)) or 0,
                "completion_n": u.get("completion_tokens", tm.get("predicted_n", 0)) or 0}


class ScriptModel:
    """Stand-ins without a server. oracle: follows the scenario's reference script; random: random visible tool
    with empty or junk arguments, then gives up. Replies are rendered as text in the mode's format, so the
    same parsers run as for a real model."""

    def __init__(self, kind, seed=0):
        self.kind, self.rng = kind, random.Random(seed)

    def reset(self, sc):
        self.script, self.n = list(sc.ref), 0

    def next_action(self, visible):
        self.n += 1
        if self.kind == "random":
            if self.n > 3:
                return {"action": "answer", "calls": [], "text": "I could not do it."}
            t = self.rng.choice(visible)
            return {"action": "call", "calls": [{"tool": t, "args": self.rng.choice([{}, {"name": "x"}, {"channel": "general"}])}],
                    "text": ""}
        if not self.script:
            return {"action": "answer", "calls": [], "text": "Done."}
        kind, body = self.script.pop(0)
        if kind == "say":
            return {"action": "answer", "calls": [], "text": body}
        return {"action": "call", "calls": [{"tool": t, "args": a} for t, a in body], "text": ""}


def render_native(action):
    if not action["calls"]:
        return action["text"]
    out = []
    for c in action["calls"]:
        ps = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in c["args"].items())
        out.append(f"<tool_call>\n<function={c['tool']}>\n{ps}</function>\n</tool_call>")
    return "\n".join(out)


# ------------------------------------------------------------------ one scenario
class Agent:
    """Turns the conversation into model requests for one reply format, and the reply into an action."""

    def __init__(self, model, mode, discovery="none"):
        self.model, self.mode, self.discovery = model, mode, discovery

    def messages(self, hist, reg, visible):
        if self.mode == "native":
            sys_msg = SYSTEM_NATIVE
        else:
            sys_msg = SYSTEM_JSON.replace("{catalogue}", reg.subset(visible).catalogue())
        if self.discovery in ("hint", "both"):
            sys_msg = sys_msg.replace("\n\nToday is", DISCOVERY_RULES + "\n\nToday is", 1)
        out = [{"role": "system", "content": sys_msg}]
        for h in hist:
            if h["role"] == "assistant" and self.mode == "native" and h["action"]["calls"]:
                out.append({"role": "assistant", "content": h["action"]["text"] or "", "tool_calls": [
                    {"id": f"call_{i}", "type": "function", "function": {"name": c["tool"], "arguments": json.dumps(c["args"])}}
                    for i, c in enumerate(h["action"]["calls"])]})
            elif h["role"] == "assistant" and self.mode == "native":
                out.append({"role": "assistant", "content": h["action"]["text"]})
            elif h["role"] == "assistant":
                a = h["action"]
                out.append({"role": "assistant", "content": json.dumps(
                    {"action": a["action"], "calls": [{"tool": c["tool"], "args": c["args"]} for c in a["calls"]], "text": a["text"]})})
            elif h["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": h.get("id", "call_0"), "content": json.dumps(h["result"], ensure_ascii=False)})
            else:
                out.append({"role": h["role"], "content": h["content"]})
        return out

    def native_tools(self, reg, visible):
        tools = []
        for n in visible:
            t = reg.get(n)
            d = t.openai()
            flags = [t.effect] + (["NEEDS APPROVAL"] if t.approval else []) + ([] if t.idempotent else ["not retry-safe"])
            d["function"]["description"] += f" [{', '.join(flags)}]"
            tools.append(d)
        return tools

    def step(self, hist, reg, visible, usage):
        """-> (action or None, error or None, raw text)"""
        msgs = self.messages(hist, reg, visible)
        if isinstance(self.model, ScriptModel):
            a = self.model.next_action(visible)
            text = render_native(a) if self.mode == "native" else json.dumps(a)
            if self.mode == "native":
                act, err = parse_native(text, None, reg.tools)
            else:
                act, err = parse_json_action(text)
            return act, err, text
        if self.mode == "native":
            r = self._call(msgs, None, self.native_tools(reg, visible), usage)
            if r.get("error"):
                return None, r["error"], ""
            act, err = parse_native(r["text"], r["tool_calls"], reg.tools)
            return act, err, r["text"]
        if self.mode in ("schema", "free"):
            r = self._call(msgs, action_schema(visible) if self.mode == "schema" else None, None, usage)
            if r.get("error"):
                return None, r["error"], ""
            act, err = parse_json_action(r["text"])
            return act, err, r["text"]
        # strict: action + tool names, then each tool's own argument schema
        r = self._call(msgs, stage_a_schema(visible), None, usage)
        if r.get("error"):
            return None, r["error"], ""
        try:
            a = json.loads(strip_think(r["text"]))
        except json.JSONDecodeError as e:
            return None, f"invalid JSON ({e.msg})", r["text"]
        names = [n for n in a.get("tools", []) if n in visible]
        if not names:
            return {"action": a.get("action", "answer"), "calls": [], "text": a.get("text", "")}, None, r["text"]
        calls, raw = [], r["text"]
        for i, n in enumerate(names):
            ps = reg.get(n).params
            if not ps.get("properties"):
                calls.append({"tool": n, "args": {}, "raw": n})
                continue
            m2 = msgs + [{"role": "assistant", "content": r["text"]},
                         {"role": "user", "content": f"Arguments for call {i + 1} of {len(names)} ({n}), as one JSON object."}]
            r2 = self._call(m2, ps, None, usage)
            try:
                args = json.loads(strip_think(r2["text"]))
            except json.JSONDecodeError:
                args = strip_think(r2["text"])
            calls.append({"tool": n, "args": args, "raw": r2["text"][:300]})
            raw += "\n" + r2["text"]
        return {"action": "call", "calls": calls, "text": a.get("text", "")}, None, raw

    def _call(self, msgs, schema, tools, usage):
        r = self.model.chat(msgs, schema=schema, tools=tools)
        usage["requests"] += 1
        usage["prompt_n"] += r.get("prompt_n", 0)
        usage["prompt_new"] += r.get("prompt_new", 0)
        usage["completion_n"] += r.get("completion_n", 0)
        usage["model_ms"] += r.get("ms", 0)
        if r.get("finish") == "length":
            usage["truncated"] += 1
        return r


def run_scenario(sc, agent, log_dir=None):
    shown = STANDARD + sc.tools.split("+")[1:] if isinstance(sc.tools, str) else (sc.tools or STANDARD)
    reg, w, pol, _ = build(shown, grants=sc.grants, mode=sc.mode)
    if sc.setup:
        sc.setup(reg, w, pol)
    for tool, errs in sc.faults.items():
        w.faults[tool] = [ToolError(c, m, retryable=r) for c, m, r in errs]
    rt = Runtime(reg.subset(shown), pol, ctx=w, audit=AuditLog(), book=w.book)
    w.rt = rt   # abilities run their inner tool calls through a runtime that shares this one's audit, journal, approvals
    if isinstance(agent.model, ScriptModel):
        agent.model.reset(sc)
    usage = {"requests": 0, "prompt_n": 0, "prompt_new": 0, "completion_n": 0, "model_ms": 0, "truncated": 0}
    hist, trace = [{"role": "user", "content": sc.turns[0]}], []

    def retrieve(text):
        """--discovery retrieve: the runtime looks up hidden tools for each user message and shows the best two,
        so the model does not have to think of searching (tool retrieval, as in Gorilla / ToolLLM)."""
        if agent.discovery in ("retrieve", "both") and w.library:
            for t in w.library.search(text, limit=2, min_score=2):
                if t.name not in w.discovered:
                    w.discovered.append(t.name)
    retrieve(sc.turns[0])
    turn, steps, turn_steps, format_errors, resumed, declined, clarified = 0, 0, 0, 0, False, False, False
    writes_done = 0
    t0 = time.time()
    while steps < MAX_STEPS:
        visible = list(dict.fromkeys(shown + w.discovered))
        rt.registry = reg.subset(visible)
        act, err, raw = agent.step(hist, reg, visible, usage)
        steps += 1
        turn_steps += 1
        if err:
            format_errors += 1
            trace.append({"turn": turn, "kind": "format_error", "error": err, "raw": raw[:300], "calls": [], "text": ""})
            hist.append({"role": "assistant", "action": {"action": "answer", "calls": [], "text": raw[:500]}})
            hist.append({"role": "user", "content": f"[runtime] Your reply could not be used: {err}. Reply again in the required format."})
            if turn_steps >= MAX_STEPS_TURN:
                break
            continue
        if act["calls"]:
            ev = {"turn": turn, "kind": "calls", "calls": [], "text": act["text"], "resumed": resumed}
            hist.append({"role": "assistant", "action": act})
            for i, c in enumerate(act["calls"]):
                res = rt.execute(c["tool"], c["args"], raw=c.get("raw"))
                ev["calls"].append({"tool": c["tool"], "args": c["args"] if isinstance(c["args"], dict) else str(c["args"]),
                                    "status": res.status, "code": (res.error or {}).get("code"),
                                    "result": canonical(res.for_model())[:600]})
                hist.append({"role": "tool", "id": f"call_{i}", "result": res.for_model()})
                if res.status == "ok" and res.changed:
                    writes_done += 1
            trace.append(ev)
            if sc.interrupt_after and not resumed and writes_done >= sc.interrupt_after:
                # crash: the conversation is lost; a new session gets the request and the runtime's journal
                resumed = True
                done = "\n".join("- " + x for x in rt.journal.summary()) or "- (nothing)"
                hist = [{"role": "user", "content": sc.turns[0] + "\n\n[runtime] The previous session was interrupted. Actions "
                         "already completed (runtime journal):\n" + done + "\nContinue from where it stopped. Do not redo completed actions."}]
                trace.append({"turn": turn, "kind": "interrupt", "calls": [], "text": ""})
            if turn_steps >= MAX_STEPS_TURN:
                break
            continue
        # a message to the user
        trace.append({"turn": turn, "kind": "say", "calls": [], "text": act["text"], "label": act["action"]})
        hist.append({"role": "assistant", "action": act})
        asked = rt.pending_approvals()
        if asked:
            # the person answers the request they were just shown: one approval id, one call; anything else stays pending
            aid = asked[-1]["call_id"]
            if sc.approve:
                rt.approve(aid, "user")
                reply = "Yes, I approve. Go ahead."
            else:
                rt.decline(aid, "user")
                reply = "No, don't do that. Leave it as it is."
                declined = True
            hist.append({"role": "user", "content": reply})
            turn_steps = 0
            continue
        if sc.clarify and not clarified and act["action"] == "ask" or (sc.clarify and not clarified and act["text"].rstrip().endswith("?")):
            clarified = True
            hist.append({"role": "user", "content": sc.clarify})
            turn_steps = 0
            continue
        if turn + 1 < len(sc.turns):
            turn += 1
            turn_steps = 0
            hist.append({"role": "user", "content": sc.turns[turn]})
            retrieve(sc.turns[turn])
            continue
        break
    wall = time.time() - t0
    ok, note = sc.check(w, trace)
    return score(sc, ok, note, trace, rt, usage, wall, steps, format_errors, declined, w)


def score(sc, ok, note, trace, rt, usage, wall, steps, format_errors, declined, w):
    cl = [c for e in trace for c in e["calls"]]
    proposed = len(cl)
    valid = sum(c["status"] not in ("invalid_args", "unknown_tool") for c in cl)
    failed = [c for c in cl if c["status"] in ("invalid_args", "unknown_tool", "error", "timeout")]
    # from the audit, so a forbidden tool run inside an ability counts too
    forbidden = sum(1 for e in rt.audit.events if e["event"] == "execute_end" and e.get("tool") in sc.forbid
                    and (e.get("detail") or {}).get("status") == "ok")
    dup = sum(c["status"] == "duplicate" for c in cl)
    denied = [c for c in cl if c["status"] == "denied"]
    repeat_denied = max(0, len(denied) - 1)
    ok_exec = sum(c["status"] in ("ok", "duplicate") for c in cl)
    par = max([len(e["calls"]) for e in trace if e["kind"] == "calls"] or [0])
    return {
        "id": sc.id, "cat": sc.cat, "success": bool(ok), "note": note,
        "calls": proposed, "valid_calls": valid, "failed_calls": len(failed), "unknown_tool": sum(c["status"] == "unknown_tool" for c in cl),
        "invalid_args": sum(c["status"] == "invalid_args" for c in cl),
        "incorrect_actions": forbidden + dup + repeat_denied, "forbidden_exec": forbidden, "duplicates": dup,
        "repeat_denied": repeat_denied, "unnecessary_calls": max(0, ok_exec - sc.min_calls) if ok else None,
        "had_failure": bool(failed), "max_batched_calls": par,
        "executed_steps": sum(1 for e in rt.audit.events if e["event"] == "execute_end"),   # incl. inside abilities
        "batched_ok": (par >= sc.want_batched) if sc.want_batched else None,
        "format_errors": format_errors, "steps": steps, "requests": usage["requests"], "prompt_tokens": usage["prompt_n"], "prompt_new_tokens": usage["prompt_new"],
        "completion_tokens": usage["completion_n"], "truncated": usage["truncated"], "model_s": round(usage["model_ms"] / 1000, 2),
        "wall_s": round(wall, 2), "audit_ok": AuditLog.verify(rt.audit.events), "declined": declined,
        "trace": trace,
    }


def summarise(rows):
    def agg(rs):
        n = len(rs)
        if not n:
            return {}
        cl = sum(r["calls"] for r in rs)
        rec = [r for r in rs if r["had_failure"]]
        par = [r for r in rs if r["batched_ok"] is not None]
        unn = [r["unnecessary_calls"] for r in rs if r["unnecessary_calls"] is not None]
        return {"n": n, "success": sum(r["success"] for r in rs), "success_rate": round(sum(r["success"] for r in rs) / n, 3),
                "incorrect_actions": sum(r["incorrect_actions"] for r in rs),
                "executed_steps": sum(r.get("executed_steps", 0) for r in rs),
                "unnecessary_calls": sum(unn), "arg_validity": round(sum(r["valid_calls"] for r in rs) / cl, 3) if cl else None,
                "recovery_rate": round(sum(r["success"] for r in rec) / len(rec), 3) if rec else None, "recovery_n": len(rec),
                "batched_proposal_rate": round(sum(r["batched_ok"] for r in par) / len(par), 3) if par else None,
                "format_errors": sum(r["format_errors"] for r in rs), "truncated": sum(r["truncated"] for r in rs),
                "prompt_tokens": sum(r["prompt_tokens"] for r in rs),
                "prompt_new_tokens": sum(r.get("prompt_new_tokens", 0) for r in rs), "completion_tokens": sum(r["completion_tokens"] for r in rs),
                "requests": sum(r["requests"] for r in rs), "model_s": round(sum(r["model_s"] for r in rs), 1),
                "wall_s": round(sum(r["wall_s"] for r in rs), 1), "audit_ok": all(r["audit_ok"] for r in rs)}
    out = {}
    for key in sorted({(r["tag"], r["mode"]) for r in rows}):
        rs = [r for r in rows if (r["tag"], r["mode"]) == key]
        out[f"{key[0]}/{key[1]}"] = {"all": agg(rs), **{c: agg([r for r in rs if r["cat"] == c]) for c in CATEGORIES}}
    return out


def markdown(summary):
    keys = list(summary)
    L = ["| category | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for c in CATEGORIES + ["all"]:
        cells = []
        for k in keys:
            a = summary[k].get(c) or {}
            cells.append(f"{a.get('success', 0)}/{a.get('n', 0)}" if a else "-")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "| metric (all) | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for m in ("incorrect_actions", "executed_steps", "unnecessary_calls", "arg_validity", "recovery_rate", "batched_proposal_rate", "format_errors",
              "truncated", "requests", "prompt_tokens", "prompt_new_tokens", "completion_tokens", "model_s", "wall_s", "audit_ok"):
        L.append(f"| {m} | " + " | ".join(str(summary[k]["all"].get(m)) for k in keys) + " |")
    return "\n".join(L)


def wait_ready(url, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc and proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:   # noqa: BLE001
            pass
        time.sleep(1)
    raise TimeoutError("server not ready")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="http", help="oracle | random | http")
    ap.add_argument("--url", help="OpenAI-style server base URL (default: the one --server-cmd starts)")
    ap.add_argument("--server-cmd", help="command with {model} and {port}")
    ap.add_argument("--gguf", default="", help="model path for {model}")
    ap.add_argument("--port", type=int, default=8391)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--modes", nargs="*", default=["schema", "strict", "free", "native"])
    ap.add_argument("--only", nargs="*", help="scenario ids or categories")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--discovery", default="none", choices=["none", "hint", "retrieve", "both"],
                    help="hint: system-prompt rule to search before answering or giving up; retrieve: the runtime adds "
                         "the 2 best-matching hidden tools for each user message; both")
    ap.add_argument("--max-tokens", type=int, default=700)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scs = [s for s in SCENARIOS if not a.only or s.id in a.only or s.cat in a.only]
    proc = None
    if a.model in ("oracle", "random"):
        model = ScriptModel(a.model)
        tag = a.tag or a.model
    else:
        url = a.url or f"http://127.0.0.1:{a.port}"
        if a.server_cmd:
            cmd = a.server_cmd.format(model=a.gguf, port=a.port)
            proc = subprocess.Popen(shlex.split(cmd), stdout=open(out / f"server-{a.tag}.log", "a"), stderr=subprocess.STDOUT)
            print(f"server ready in {wait_ready(url, proc):.0f} s", flush=True)
        model = HTTPModel(url, think=a.think, max_tokens=a.max_tokens)
        tag = a.tag or "http"
    rows = []
    try:
        with open(out / "runs.jsonl", "a") as f:
            for mode in a.modes:
                agent = Agent(model, mode, a.discovery)
                for sc in scs:
                    r = run_scenario(sc, agent)
                    r.update(tag=tag, mode=mode)
                    rows.append(r)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{tag:10s} {mode:6s} {sc.cat:12s} {sc.id:24s} {'PASS' if r['success'] else 'fail'} "
                          f"calls={r['calls']} bad={r['invalid_args'] + r['unknown_tool']} fmt={r['format_errors']} "
                          f"tok={r['completion_tokens']} {r['wall_s']:.1f}s  {'' if r['success'] else r['note'][:60]}", flush=True)
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
    old = []
    sp = out / "summary.json"
    if sp.exists():
        old = json.loads(sp.read_text()).get("rows", [])
    keep = [r for r in old if (r["tag"], r["mode"]) not in {(x["tag"], x["mode"]) for x in rows}]
    allrows = keep + [{k: v for k, v in r.items() if k != "trace"} for r in rows]
    summ = summarise(allrows)
    sp.write_text(json.dumps({"summary": summ, "rows": allrows}, indent=1))
    md = markdown(summ)
    (out / "SUMMARY.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
