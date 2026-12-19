"""The Research Workbench's real tools, run only through the governed tool runtime (experiments/tooluse/runtime.py).

The PR 39 runtime is the one way anything here acts: it validates arguments, applies the permission policy and
per-call approvals, keeps an audit log and a write journal. This file only defines tools and builds one runtime per
task step. Every call is also journaled in the Workbench (tool_call with call id, audit id, argument hash, time).

  read      doc_search, doc_read, calculate, memory_recall, find_tools
  write     memory_note (changes only this project's memory; permission project.memory, granted by default)
  sandbox   python_run (the coding-agent bubblewrap sandbox; refuses when the sandbox is not available)

A task starts with a small visible set (doc_search, doc_read, calculate, find_tools); find_tools reveals the others
for that task when a search names them, so the model is not handed a long fixed list (tool discovery).
Nothing here reaches the network; RW1 has no web tools.
"""
from __future__ import annotations

import ast
import math
import operator
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tooluse"))
import runtime as tr  # noqa: E402

import checks  # noqa: E402

START_VISIBLE = ("doc_search", "doc_read", "calculate", "find_tools")
DEFAULT_GRANTS = ("project.memory",)


# ------------------------------------------------------------------------------------------- calculate
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FN = {"min": min, "max": max, "abs": abs, "round": round, "sqrt": math.sqrt, "log": math.log, "log2": math.log2,
       "log10": math.log10, "exp": math.exp, "ceil": math.ceil, "floor": math.floor, "sum": lambda *a: sum(a)}
_CONST = {"pi": math.pi, "e": math.e}


def safe_eval(expr):
    """Arithmetic only: numbers, + - * / // % **, parentheses, a few math functions. No names, attributes or calls
    to anything else, so the runtime can re-run a model's calculation without a sandbox."""
    expr = str(expr).replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    if len(expr) > 400:
        raise ValueError("expression too long")
    tree = ast.parse(expr, mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 64:
                raise ValueError("exponent too large")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Name) and n.id in _CONST:
            return _CONST[n.id]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FN and not n.keywords:
            return _FN[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(f"not allowed in a calculation: {ast.dump(n)[:60]}")
    v = ev(tree)
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        raise ValueError("result is not a finite number")
    return v


def fmt_num(v):
    if isinstance(v, float):
        return float(f"{v:.6g}")
    return v


# ------------------------------------------------------------------------------------------- the tools
def _search(ctx, query, k=5):
    hits = ctx["project"].corpus.search(query, k=k, run_id=ctx["run_id"], task_id=ctx["task_id"],
                                        scope=ctx.get("scope"))
    if not hits:
        raise tr.ToolError("no_match", f"nothing in the project's documents matches {query!r}",
                           hint="Try other words: names, numbers or terms the documents would use.")
    return [{"chunk": h["chunk_id"], "doc": h["doc"], "section": h["heading"][:80], "snippet": h["snippet"][:240],
             **({"where": h["where"]} if h.get("where") else {})} for h in hits]


def _read(ctx, chunk):
    corpus = ctx["project"].corpus
    c = corpus.read(chunk, run_id=ctx["run_id"], task_id=ctx["task_id"], scope=ctx.get("scope"))
    if not c:
        if corpus.chunk(chunk):
            raise tr.ToolError("beyond_reading_position", f"{chunk} is beyond the reading position of this task",
                               hint="Answer only from the chapters you are allowed to read.")
        raise tr.ToolError("no_chunk", f"no chunk {chunk!r}", hint="Use a chunk id from doc_search, like D3:7.")
    return {"chunk": c["chunk_id"], "doc": c["name"], "section": c["heading"], "text": c["text"][:2400],
            **({"where": c["where"]} if c.get("where") else {}), "next": f"{c['doc_id']}:{c['n'] + 1}"}


def _calc(ctx, expression):
    try:
        return {"expression": expression, "value": fmt_num(safe_eval(expression))}
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError, OverflowError) as e:
        raise tr.ToolError("bad_expression", f"cannot calculate {expression!r}: {e}",
                           hint="Use numbers and + - * / ** ( ) and min, max, round, sqrt, log only.")


def _recall(ctx, query):
    if ctx.get("scope"):
        # memory notes are not tied to chapters yet, so they could carry later chapters past a reading position
        raise tr.ToolError("not_available", "project memory is off for tasks held to a reading position",
                           hint="Use doc_search and doc_read.")
    items = ctx["project"].memory.recall(query, k=6)
    return [{"memory": i["id"], "type": i["type"], "text": i["text"][:300]} for i in items] or \
        {"note": "nothing in project memory matches"}


def _note(ctx, text, kind="fact"):
    iid = ctx["project"].memory.note(kind, text, {"run_id": ctx["run_id"], "task_id": ctx["task_id"],
                                                  "by": "model"}, method="inferred")
    return {"memory": iid, "stored": kind}


def _python(ctx, code):
    ok, why = checks.sandbox_ready()
    if not ok:
        raise tr.ToolError("sandbox_unavailable", "python_run needs the coding-agent sandbox, which is not "
                           f"available here ({why})", hint="Use calculate for arithmetic.")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "main.py").write_text(code)
        code_rc, out = checks.sandbox.run(d, ["main.py"], timeout=30)
    return {"exit_code": code_rc, "output": out[-2000:]}


def _find(ctx, need):
    reg = ctx["registry"]
    found = [t for t in reg.search(need, limit=4) if t.name not in ctx["visible"]]
    for t in found:
        ctx["visible"].append(t.name)
    if not found:
        return {"found": [], "note": "no other tool matches; the visible tools are all there is for that"}
    return {"found": [{"tool": t.name, "purpose": t.description} for t in found],
            "note": "these tools can now be called"}


def S(t="string", **kw):
    return {"type": t, **kw}


def obj(props, req=()):
    return {"type": "object", "properties": props, "required": list(req), "additionalProperties": False}


def registry():
    reg = tr.Registry()
    reg.register(tr.Tool("doc_search", "Search the project's documents (keyword ranking). Returns chunk ids, the "
                         "document, its section and a snippet. Read a chunk with doc_read before you quote it.",
                         obj({"query": S(minLength=2, maxLength=300, description="words the passage would contain"),
                              "k": S("integer", minimum=1, maximum=10, default=5)}, ["query"]), _search,
                         returns="[{chunk, doc, section, snippet}]", tags=("documents", "search", "find", "read")))
    reg.register(tr.Tool("doc_read", "Read one chunk of a project document by its id (e.g. D3:7). Quote from this "
                         "text exactly when you cite it.", obj({"chunk": S(pattern=r"^D\d+:\d+$", maxLength=20)},
                                                               ["chunk"]), _read,
                         returns="{chunk, doc, section, text, next}", tags=("documents", "read", "quote")))
    reg.register(tr.Tool("calculate", "Exact arithmetic: + - * / ** ( ) and min, max, round, sqrt, log. Use it for "
                         "every number you derive instead of working it out yourself.",
                         obj({"expression": S(maxLength=400, description="e.g. (20.3 - 8.3) / 8.3 * 100")},
                             ["expression"]), _calc, returns="{expression, value}",
                         tags=("maths", "numbers", "arithmetic", "percent", "ratio", "convert")))
    reg.register(tr.Tool("memory_recall", "Search this project's memory: earlier decisions, results, facts and open "
                         "questions from previous runs.", obj({"query": S(minLength=2, maxLength=200)}, ["query"]),
                         _recall, returns="[{memory, type, text}]",
                         tags=("memory", "remember", "earlier", "decision", "previous", "history")))
    reg.register(tr.Tool("memory_note", "Store a lasting finding in this project's memory for later runs.",
                         obj({"text": S(minLength=8, maxLength=600),
                              "kind": S(enum=["fact", "result", "open_question"], default="fact")}, ["text"]),
                         _note, effect="write", idempotent=False, permissions=("project.memory",),
                         returns="{memory, stored}", tags=("memory", "remember", "store", "save", "note")))
    reg.register(tr.Tool("python_run", "Run a short Python 3 program in an isolated sandbox (no network, no files "
                         "outside it, 30 s). Prints are returned.", obj({"code": S(maxLength=6000)}, ["code"]), _python,
                         timeout_s=40, returns="{exit_code, output}",
                         tags=("python", "code", "program", "simulate", "compute", "script", "table", "data")))
    reg.register(tr.Tool("find_tools", "Look for a tool you do not have yet (e.g. memory of earlier runs, running "
                         "Python). Found tools become callable.", obj({"need": S(minLength=3, maxLength=200)},
                                                                       ["need"]), _find,
                         returns="{found: [{tool, purpose}]}", tags=("tools", "discover")))
    return reg


class TaskTools:
    """One task step's tool access: a runtime over the shared registry, the step's visible tools, and journaling."""

    def __init__(self, project, run_id, task_id, grants=DEFAULT_GRANTS, read_only=False, scope=None):
        """scope: a reading position (corpus.parse_scope) every search and read of this step is held to."""
        self.project, self.run_id, self.task_id = project, run_id, task_id
        self.registry = registry()
        self.visible = list(START_VISIBLE)
        ctx = {"project": project, "run_id": run_id, "task_id": task_id, "registry": self.registry,
               "visible": self.visible, "scope": scope}
        tdir = project.folder / "tools"
        self.runtime = tr.Runtime(self.registry, tr.Policy(grants, mode="read-only" if read_only else "normal"), ctx,
                                  audit=tr.AuditLog(str(tdir / f"{run_id}.audit.jsonl")), journal=tr.Journal(str(tdir / "journal.jsonl")))
        self.runtime.actor = ("model", task_id)

    def specs(self):
        """OpenAI tool definitions of the currently visible tools."""
        out = []
        for n in self.visible:
            t = self.registry.get(n)
            d = t.openai()
            if t.effect != "read":
                d["function"]["description"] += f" [{t.effect}]"
            out.append(d)
        return out

    def call(self, name, args, raw=None):
        """Run one proposed call through the runtime and journal it. Returns the compact result the model sees."""
        if name not in self.visible and self.registry.get(name):
            r = tr.Result(f"call_hidden_{uuid.uuid4().hex[:8]}", name, "unknown_tool",
                          error={"code": "not_visible", "message": f"{name} is not available yet",
                                 "hint": "Use find_tools to look for it first."})
        else:
            r = self.runtime.execute(name, args, raw=raw)
        ms = (r.ended_at_ms - r.started_at_ms) if (r.ended_at_ms and r.started_at_ms) else None
        self.project.wb.record_tool_call(self.run_id, self.task_id, r.call_id, str(name)[:60], r.status,
                                         effect_status=r.effect_status, audit_id=r.audit_id,
                                         args_sha256=tr.args_sha256(args) if isinstance(args, dict) else None,
                                         ms=ms, error_code=(r.error or {}).get("code"))
        return r.for_model(), r
