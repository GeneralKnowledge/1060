"""Minimal governed tool runtime: the model proposes, the runtime executes.

Pieces (all in this file, standard library only):
  Tool        the contract: name, purpose, JSON-schema arguments, what it returns, permissions it needs,
              whether it changes anything, whether a retry is safe, whether a person must approve each call,
              and its tier (core / community / experimental / external).
  Registry    holds tools; search by words (tool discovery); renders the catalogue for a prompt.
  validate    a small JSON-schema checker (the subset our tools use). Strict: it never coerces a value,
              it reports what is wrong and where, so the model can fix the call.
  Policy      the session's authority: granted permissions and a mode (read-only / normal). Decides
              ALLOW / PROMPT (needs a person) / DENY for each call. Grants only grow through grant(),
              which needs a person's approval record; no tool can call it.
  Runtime     execute(proposal) -> structured Result. Validation, permission, approval binding (an approval
              covers exactly one tool + argument set, once), duplicate-write guard, timeout, audit log.
  AuditLog    append-only JSONL, hash-chained (each event carries the previous event's hash), so an edited or
              dropped line is detectable. Every executed call has a decision event before it and an end event.
  Journal     completed writes of a task, persisted, so a task interrupted halfway can resume without redoing
              non-retry-safe steps (and the model can be shown what already happened).

Lessons applied from the reading (READING.md): arguments reach the tool exactly as validated (no shell, no
string re-parsing between validation and execution; script tools get JSON on stdin, argv is fixed);
permission rules evaluate the original call; failures come back as data with a hint; denied calls tell the
model not to work around them; experimental tools cannot hold permissions nobody approved."""
import difflib
import fcntl
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field

TIERS = ("core", "community", "experimental", "external")
EFFECTS = ("read", "write", "external")   # external = acts outside our machine (posts, sends, spends)
EFFECT_WIRE = {"read": "read_only", "write": "changes_own", "external": "changes_others"}


class ToolUncertain(Exception):
    """Raised (by the runtime's script runner, or a tool) when a call may or may not have taken effect."""


class ToolError(Exception):
    """Raised by a tool body for an expected failure that changed nothing (contract: a tool raises ToolError only
    when nothing happened; if something may have happened it raises ToolUncertain). retryable: may work later."""

    def __init__(self, code, message, hint="", retryable=False, data=None):
        super().__init__(message)
        self.code, self.message, self.hint, self.retryable, self.data = code, message, hint, retryable, data


@dataclass
class Tool:
    name: str
    description: str
    params: dict                       # JSON schema of the arguments (type object)
    fn: object = None                  # fn(ctx, **args) -> JSON-able output; raise ToolError on failure
    returns: str = ""
    effect: str = "read"
    idempotent: bool = True            # safe to retry / repeat with the same arguments
    permissions: tuple = ()
    approval: bool = False             # a person approves every call
    tier: str = "core"
    timeout_s: float = 10.0
    tags: tuple = ()
    cancellable: bool = False          # fn accepts _cancel (threading.Event) and stops cleanly when it is set
    idempotency_key: bool = False      # fn accepts _idem_key: a stable key per (tool, arguments) to pass to services
    reconcile: object = None           # reconcile(ctx, **args) -> output if this call already took effect, else None

    def __post_init__(self):
        assert re.fullmatch(r"[a-z][a-z0-9_]{1,47}", self.name), self.name
        assert self.tier in TIERS and self.effect in EFFECTS, (self.tier, self.effect)
        assert self.params.get("type") == "object", self.name
        if self.effect == "read":
            self.idempotent = True

    def contract(self, portable=False):
        """What a person or the model may read about the tool (everything except the body), in the shared contract's
        shape (contracts tool/1.0; the phone's entity-core tools.rs uses the same fields).

        portable=True gives the form every runtime can check (tool/1.0's argument subset: type string / integer /
        boolean, description, maxLength, enum, format, minimum, maximum): pattern, minLength and default move into
        the description, and None means the tool needs more than the subset (arrays, numbers) and stays laptop-only
        until a later contract version adds them. This runtime always validates against the full schema."""
        args = self.params
        if portable:
            args = portable_args(self.params)
            if args is None:
                return None
        return {"name": self.name, "purpose": self.description, "args": args, "output": self.returns or "JSON",
                "needs": list(self.permissions), "effect": EFFECT_WIRE[self.effect], "retry_safe": self.idempotent,
                "approval": "always" if self.approval else "never", "origin": self.tier, "runtime": "python",
                "timeout_ms": int(self.timeout_s * 1000)}

    def openai(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.params}}


STOPWORDS = frozenset("""the and for with this that from into onto out our your you yours his her its their them they
what when where which who why how can could would should will shall may might must are was were been being have has had
does did doing not but all any each some more most other such only own same than too very just also then there here
please let lets want need make made get got give gave put set use using about over under again off one two per""".split())


PORTABLE_KEYS = ("type", "description", "maxLength", "enum", "format", "minimum", "maximum")


def portable_args(params):
    """tool/1.0's portable argument schema, or None if a property needs more than the subset."""
    props = {}
    for k, s in params.get("properties", {}).items():
        if s.get("type") not in ("string", "integer", "boolean") or set(s) - set(PORTABLE_KEYS) - {"pattern", "minLength", "default"}:
            return None
        p = {x: s[x] for x in PORTABLE_KEYS if x in s}
        extra = []
        if "minLength" in s:
            extra.append(f"at least {s['minLength']} characters")
        if "pattern" in s:
            extra.append(f"must match {s['pattern']}")
        if "default" in s:
            extra.append(f"default {json.dumps(s['default'])}")
        if extra:
            p["description"] = (s.get("description", "") + " (" + "; ".join(extra) + ")").strip()
        props[k] = p
    return {"type": "object", "properties": props, "required": list(params.get("required", [])),
            "additionalProperties": False}


def script_tool(name, script, **kw):
    """A tool whose body is a separate program: arguments as one JSON object on stdin, output as JSON on stdout.
    argv is fixed at registration, so model text never becomes part of a command line."""
    argv = list(script) if isinstance(script, (list, tuple)) else ["python3", "-I", str(script)]
    env = kw.pop("env", None)

    def run(ctx, _idem_key=None, **args):
        e2 = {**os.environ, **(env or {}), "TOOL_IDEMPOTENCY_KEY": _idem_key or ""}
        try:
            p = subprocess.run(argv, input=json.dumps(args), capture_output=True, text=True,
                               timeout=kw.get("timeout_s", 10.0), cwd=getattr(ctx, "cwd", None), env=e2)
        except subprocess.TimeoutExpired:
            # the process is killed (it has stopped), but it may have done part of its work
            if kw.get("effect", "read") == "read":
                raise ToolError("timeout", f"{name} took too long and was stopped", retryable=True)
            raise ToolUncertain(f"{name} took too long and was stopped; it may have taken effect")
        if p.returncode != 0:
            raise ToolError("script_failed", (p.stderr or p.stdout).strip()[-400:] or f"exit {p.returncode}")
        try:
            out = json.loads(p.stdout)
        except json.JSONDecodeError:
            raise ToolError("bad_output", "the script did not print JSON: " + p.stdout[-200:])
        if isinstance(out, dict) and isinstance(out.get("tool_error"), dict):   # an expected failure, as data
            e = out["tool_error"]
            raise ToolError(e.get("code", "error"), e.get("message", ""), hint=e.get("hint", ""),
                            retryable=bool(e.get("retryable")))
        return out
    return Tool(name=name, fn=run, idempotency_key=True, **kw)


# ------------------------------------------------------------------ validation
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict,
          "array": list, "null": type(None)}


def _is(v, t):
    if t in ("integer", "number") and isinstance(v, bool):
        return False
    if t == "integer" and isinstance(v, float):
        return False   # 3.0 is not an integer argument: say so rather than truncate
    return isinstance(v, _TYPES[t])


def validate(schema, value, path="args"):
    """Errors as a list of 'path: problem' strings (empty = valid). Supported: type (or list of types), enum,
    const, properties, required, additionalProperties (default false for our tool schemas), minLength,
    maxLength, pattern, minimum, maximum, items, minItems, maxItems."""
    errs = []
    if not isinstance(schema, dict) or not schema:
        return errs
    if "const" in schema and value != schema["const"]:
        return [f"{path}: must be {json.dumps(schema['const'])}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path}: {json.dumps(value)[:60]} is not one of {json.dumps(schema['enum'])[:300]}"]
    t = schema.get("type")
    if t:
        ts = t if isinstance(t, list) else [t]
        if not any(_is(value, x) for x in ts):
            got = "null" if value is None else type(value).__name__.replace("str", "string").replace("dict", "object") \
                .replace("list", "array").replace("int", "integer").replace("float", "number").replace("bool", "boolean")
            return [f"{path}: expected {' or '.join(ts)}, got {got} {json.dumps(value)[:40]}"]
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errs.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errs.append(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            errs.append(f"{path}: {json.dumps(value)[:60]} does not match {schema['pattern']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{path}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{path}: {value} is above the maximum {schema['maximum']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errs.append(f"{path}: needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errs.append(f"{path}: at most {schema['maxItems']} items")
        for i, v in enumerate(value):
            errs += validate(schema.get("items", {}), v, f"{path}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for k in schema.get("required", []):
            if k not in value:
                errs.append(f"{path}.{k}: required argument missing")
        for k, v in value.items():
            if k in props:
                errs += validate(props[k], v, f"{path}.{k}")
            elif schema.get("additionalProperties", False) is False:
                errs.append(f"{path}.{k}: unknown argument (known: {', '.join(props) or 'none'})")
    return errs


def problems(errs):
    """validate() strings as the phone runtime's structured list: [{path, issue: missing|unexpected|bad, expected}]."""
    out = []
    for e in errs:
        path, _, what = e.partition(": ")
        issue = "missing" if "required argument missing" in what else "unexpected" if what.startswith("unknown argument") else "bad"
        out.append({"path": path, "issue": issue, "expected": what})
    return out


def apply_defaults(schema, args):
    out = dict(args)
    for k, s in schema.get("properties", {}).items():
        if k not in out and isinstance(s, dict) and "default" in s:
            out[k] = s["default"]
    return out


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ------------------------------------------------------------------ registry
class Registry:
    def __init__(self):
        self.tools = {}
        self.approved_perms = {}   # experimental tool name -> permissions a person approved for it

    def register(self, tool, approved_permissions=None):
        """Core/community/external tools come from us. An experimental tool (written by the entity) is accepted
        only with permissions a person approved for it; otherwise it is registered with none it asked for."""
        # least approval by origin and effect (same rule as the phone runtime): an experimental tool that changes
        # anything, or an external tool that acts outside, is approved by a person on every call
        if (tool.tier == "experimental" and tool.effect != "read") or (tool.tier == "external" and tool.effect == "external"):
            tool.approval = True
        if tool.tier == "experimental":
            ok = set(approved_permissions or ())
            extra = set(tool.permissions) - ok
            if extra:
                raise PermissionError(f"experimental tool {tool.name} asks for unapproved permissions {sorted(extra)}")
            self.approved_perms[tool.name] = ok
        self.tools[tool.name] = tool
        return tool

    def get(self, name):
        return self.tools.get(name)

    def subset(self, names):
        r = Registry()
        r.tools = {n: self.tools[n] for n in names}
        r.approved_perms = {n: p for n, p in self.approved_perms.items() if n in names}
        return r

    def search(self, query, limit=5, min_score=1):
        """Word-overlap ranking over name, description and tags (cheap, deterministic, no embeddings). Common
        words do not count; min_score: how many query words must match."""
        words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2 and w not in STOPWORDS}
        scored = []
        for t in self.tools.values():
            text = " ".join([t.name.replace("_", " "), t.description, " ".join(t.tags)]).lower()
            hay = set(re.findall(r"[a-z0-9]+", text))
            s = sum(1 for w in words if w in hay or any(h.startswith(w[:5]) for h in hay if len(w) >= 5))
            if s >= min_score:
                scored.append((-s, t.name))
        return [self.tools[n] for _, n in sorted(scored)[:limit]]

    def catalogue(self, style="compact"):
        """Text for a prompt. compact: one block per tool with a short argument signature."""
        lines = []
        for t in self.tools.values():
            props, req = t.params.get("properties", {}), set(t.params.get("required", []))
            sig = []
            for k, s in props.items():
                ty = "|".join(json.dumps(e) for e in s["enum"]) if "enum" in s else s.get("type", "any")
                if isinstance(ty, list):
                    ty = "|".join(ty)
                if s.get("type") == "array" and isinstance(s.get("items"), dict):
                    ty = f"array of {s['items'].get('type', 'any')}"
                extra = []
                for key, word in (("minimum", ">="), ("maximum", "<=")):
                    if key in s:
                        extra.append(f"{word}{s[key]}")
                if "pattern" in s:
                    extra.append(f"pattern {s['pattern']}")
                if "default" in s:
                    extra.append(f"default {json.dumps(s['default'])}")
                d = f" - {s['description']}" if s.get("description") else ""
                sig.append(f"    {k}{'' if k in req else '?'}: {ty}{' (' + ', '.join(extra) + ')' if extra else ''}{d}")
            flags = [t.effect]
            if t.approval:
                flags.append("NEEDS APPROVAL")
            if not t.idempotent:
                flags.append("not retry-safe")
            lines.append(f"- {t.name} [{', '.join(flags)}]: {t.description}" + (f" Returns: {t.returns}" if t.returns else ""))
            lines += sig or ["    (no arguments)"]
        return "\n".join(lines)


# ------------------------------------------------------------------ policy and audit
ALLOW, PROMPT, DENY = "allow", "prompt", "deny"


class Policy:
    def __init__(self, grants=(), mode="normal"):
        self._grants = frozenset(grants)
        self.mode = mode   # "read-only" denies every write/external call
        self.grant_log = []

    @property
    def grants(self):
        return self._grants

    def grant(self, perm, approval):
        """Authority grows only here, and only with a person's approval record {'by': person, 'reason': ...}."""
        if not (isinstance(approval, dict) and approval.get("by") and approval.get("human") is True):
            raise PermissionError("a grant needs a person's approval")
        self._grants = self._grants | {perm}
        self.grant_log.append({"perm": perm, **approval, "t": time.time()})

    def decide(self, tool, registry):
        if tool is None:
            return DENY, "unknown_tool"
        if self.mode == "read-only" and tool.effect != "read":
            return DENY, "read_only_mode"
        missing = [p for p in tool.permissions if p not in self._grants]
        if missing:
            return DENY, "missing_permission:" + ",".join(missing)
        if tool.tier == "experimental" and not set(tool.permissions) <= registry.approved_perms.get(tool.name, set()):
            return DENY, "experimental_unapproved"
        if tool.approval:
            return PROMPT, "approval_required"
        return ALLOW, "granted"


AUDIT_EVENTS = ("grant", "revoke", "proposal", "check", "approval", "decline", "execute_start", "execute_end",
                "cancel", "skill_request", "issue")
AUDIT_TOP = ("request_id", "activity_id", "call_id", "approval_id", "grant_id", "tool", "args_sha256")
GENESIS = "0" * 64


def sha256_hex(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def args_sha256(args):
    """The argument hash every runtime agrees on (contracts tool/1.0): sha256 of canonical JSON."""
    return sha256_hex(canonical(args))


class AuditLog:
    """Hash-chained audit records in the shared contract's shape (contracts tool/1.0 audit_record): audit_id, seq,
    at_ms, actor {kind, id}, event, the ids it concerns, detail, prev_hash, hash = sha256 of the canonical JSON of
    the record without its hash.

    With a path that already holds a log, the chain is loaded and verified first (a broken chain refuses to open,
    ValueError, so tampering is never silently extended). Each append takes an exclusive lock and continues from
    the file's last record, not this instance's memory, so two instances writing one log keep one valid chain."""

    def __init__(self, path=None):
        self.path = path
        self.events = []
        self.prev = GENESIS
        if path and os.path.exists(path):
            with open(path) as f:
                evs = [json.loads(ln) for ln in f if ln.strip()]
            if not AuditLog.verify(evs):
                raise ValueError(f"audit log {path} failed verification: refusing to append to a broken chain")
            self.events = evs
            if evs:
                self.prev = evs[-1]["hash"]

    def write(self, event, actor=("runtime", "tooluse"), **fields):
        assert event in AUDIT_EVENTS, event
        rec = {"audit_id": "aud_" + uuid.uuid4().hex[:16], "at_ms": int(time.time() * 1000),
               "actor": {"kind": actor[0], "id": str(actor[1])[:128]}, "event": event}
        detail = {}
        for k, v in fields.items():
            if v is None:
                continue
            if k in AUDIT_TOP:
                rec[k] = v
            else:
                detail[k] = v
        if detail:
            rec["detail"] = detail
        if not self.path:
            return self._link(rec, len(self.events), self.prev)
        with open(self.path, "a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                last = AuditLog._last_line(f)
                seq, prev = (last["seq"] + 1, last["hash"]) if last else (0, GENESIS)
                rec = self._link(rec, seq, prev)
                f.seek(0, os.SEEK_END)
                f.write((canonical(rec) + "\n").encode())
                f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        return rec

    def _link(self, rec, seq, prev):
        rec = {**rec, "seq": seq, "prev_hash": prev}
        rec["hash"] = sha256_hex(canonical(rec))
        self.prev = rec["hash"]
        self.events.append(rec)
        return rec

    @staticmethod
    def _last_line(f):
        f.seek(0, os.SEEK_END)
        end = f.tell()
        if end == 0:
            return None
        pos, chunk = end, b""
        while pos > 0 and chunk.rstrip(b"\n").count(b"\n") < 1:
            step = min(4096, pos)
            pos -= step
            f.seek(pos)
            chunk = f.read(step) + chunk
        return json.loads(chunk.rstrip(b"\n").split(b"\n")[-1].decode())

    @staticmethod
    def verify(events):
        """True if the chain is intact (no edited, reordered or removed record)."""
        prev = GENESIS
        for i, ev in enumerate(events):
            body = {k: v for k, v in ev.items() if k != "hash"}
            if ev.get("seq") != i or ev.get("prev_hash") != prev or sha256_hex(canonical(body)) != ev.get("hash"):
                return False
            prev = ev["hash"]
        return True


class Journal:
    """Write calls of a task and their state, append-only (file-backed when path is given). States:
      pending    started, not finished
      completed  finished; output kept
      failed     the tool reported a clean failure (nothing changed)
      uncertain  may or may not have taken effect: timed out and could not be stopped, crashed, or the process
                 died between starting and recording (a pending entry found on load becomes uncertain)
    Entries are keyed by the call's idempotency key (tool + canonical arguments). This gives deduplication and
    honest recovery, not exactly-once execution: an uncertain call is reconciled (the tool checks whether it took
    effect) or resolved by a person before it may run again."""

    def __init__(self, path=None):
        self.path, self.entries = path, {}
        if path and os.path.exists(path):
            with open(path) as f:
                for ln in f:
                    if ln.strip():
                        e = json.loads(ln)
                        self.entries[e["key"]] = e
            for e in self.entries.values():
                if e["state"] == "pending":
                    e["state"], e["why"] = "uncertain", "interrupted between start and finish"

    def mark(self, key, state, **kw):
        e = dict(self.entries.get(key, {"key": key}))
        e.update(kw, state=state, t=round(time.time(), 3))
        self.entries[key] = e
        if self.path:
            with open(self.path, "a") as f:
                f.write(canonical(e) + "\n")
        return e

    def get(self, key):
        return self.entries.get(key)

    @property
    def done(self):
        return [e for e in self.entries.values() if e["state"] == "completed"]

    def summary(self, limit=20):
        out = []
        for e in list(self.entries.values())[-limit:]:
            if e["state"] == "completed":
                out.append(f"{e['tool']}({e['args']}) -> {canonical(e.get('output'))[:160]}")
            elif e["state"] == "uncertain":
                out.append(f"{e['tool']}({e['args']}) -> OUTCOME UNKNOWN (check before redoing)")
        return out


def idem_key(tool, args_c):
    return hashlib.sha256(f"{tool}\n{args_c}".encode()).hexdigest()[:20]


# ------------------------------------------------------------------ results and execution
FAIL_KIND = {"cancelled": "cancelled", "timeout": "timed_out", "outcome_unknown": "timed_out", "tool_crashed": "internal"}


@dataclass
class Result:
    call_id: str
    tool: str
    status: str            # ok | invalid_args | unknown_tool | denied | needs_approval | error | timeout |
                           # outcome_unknown | duplicate
    output: object = None
    error: dict = None
    approval_id: str = None   # the person's approval this execution used (contracts: apr_...)
    changed: bool = False
    executed: bool = False
    effect_status: str = None   # executed calls: none | not_applied | applied | unknown (contracts tool/1.0)
    audit_id: str = None        # the execute_end audit record
    started_at_ms: int = None
    ended_at_ms: int = None

    def for_model(self):
        """The compact JSON the model sees."""
        d = {"tool": self.tool, "status": self.status}
        if self.output is not None:
            d["output"] = self.output
        if self.error:
            d["error"] = {k: v for k, v in self.error.items() if k != "problems"}   # message already lists them
        return d

    def execution(self):
        """The contract's execution record (tool/1.0) for a call that ran, else None."""
        if not self.executed:
            return None
        rec = {"call_id": self.call_id, "effect_status": self.effect_status, "audit_id": self.audit_id,
               "started_at_ms": self.started_at_ms, "ended_at_ms": self.ended_at_ms}
        if self.approval_id:
            rec["approval_id"] = self.approval_id
        if self.status == "ok":
            rec["state"] = "done"
            rec["outcome"] = {"status": "done", "output": self.output, "changed": [self.tool] if self.changed else []}
        else:
            e = self.error or {}
            kind = FAIL_KIND.get(e.get("code"), "unavailable" if e.get("retryable") else "bad_input")
            rec["state"] = "cancelled" if kind == "cancelled" else "failed"
            rec["outcome"] = {"status": "failed", "kind": kind, "message": str(e.get("message", ""))[:500],
                              "retry_safe": bool(e.get("retryable"))}
        return rec


HINTS = {
    "unknown_tool": "No tool has that name. Use one of the listed tools (or find_tools if it is listed).",
    "read_only_mode": "This session may only read. Tell the user what you would do instead.",
    "missing_permission": "You do not hold this permission. Do not try another tool to get the same effect; "
                          "tell the user and ask them.",
    "experimental_unapproved": "This experimental tool has not been approved for that permission.",
    "approval_required": "A person must approve this exact call. Ask the user (action ask) and say what it will do; "
                         "after they approve, repeat the identical call.",
}


@dataclass
class Approvals:
    """Operation approvals (contracts tool/1.0). A call that needs one becomes an approval request named by its
    call_id; a person decides on that call_id, which makes one approval record (apr_...) bound to that call_id, tool
    and argument hash, single use. Other pending requests are untouched. When the model proposes the identical call
    again (same tool, same argument hash), it resumes the approved call_id; executing consumes the approval."""
    requests: dict = field(default_factory=dict)    # call_id -> approval_request
    approved: dict = field(default_factory=dict)    # approval_id -> approval (unconsumed)

    def request(self, call_id, tool, args, effect):
        h = args_sha256(args)
        for cid, r in self.requests.items():
            if (r["tool"], r["args_sha256"]) == (tool, h):
                return r
        r = {"call_id": call_id, "tool": tool, "args": args, "args_sha256": h, "effect": EFFECT_WIRE[effect],
             "kind": "operation"}
        self.requests[call_id] = r
        return r

    def show(self):
        """What a person is asked to approve: each pending call with its exact tool and arguments."""
        return [dict(r) for r in self.requests.values()]

    def decide(self, call_id, by, approved):
        r = self.requests.pop(call_id, None)
        if r is None:
            return None
        a = {"approval_id": "apr_" + uuid.uuid4().hex[:16], "call_id": call_id, "tool": r["tool"],
             "args_sha256": r["args_sha256"], "decision": "approved" if approved else "declined",
             "decided_by": {"kind": "person", "id": str(by)[:128]}, "decided_at_ms": int(time.time() * 1000),
             "single_use": True}
        if approved:
            self.approved[a["approval_id"]] = a
        return a

    def take(self, tool, h):
        for aid, a in list(self.approved.items()):
            if (a["tool"], a["args_sha256"]) == (tool, h):
                return self.approved.pop(aid)
        return None


class CapabilityBook:
    """How abilities grow without authority growing: the entity's requests for new skills or permissions, and the
    issues it meets (recorded by the runtime for every failed call, and by the model through report_issue).
    A person reads the book, builds or approves tools, and grants permissions with Policy.grant(); nothing in
    here changes what the entity may do. File-backed JSONL when a path is given."""

    def __init__(self, path=None):
        self.path, self.requests, self.issues = path, [], {}
        if path and os.path.exists(path):
            with open(path) as f:
                for ln in f:
                    e = json.loads(ln)
                    if e["kind"] == "request":   # appended on every change: the last line of an id wins
                        self.requests = [r for r in self.requests if r["id"] != e["id"]] + [e]
                    else:
                        self.issues[e["key"]] = e

    def _save(self, e):
        if self.path:
            with open(self.path, "a") as f:
                f.write(canonical(e) + "\n")

    def request(self, name, purpose, why, example="", needs=()):
        for r in self.requests:   # the same ask twice is one request with more evidence
            if r["name"] == name and r["status"] == "pending_review":
                r["asked"] += 1
                r["examples"] = (r["examples"] + [example])[-5:] if example else r["examples"]
                self._save(r)
                return r
        r = {"kind": "request", "id": f"cap_{len(self.requests) + 1}", "name": name, "purpose": purpose, "why": why,
             "examples": [example] if example else [], "needs": list(needs), "status": "pending_review", "asked": 1,
             "t": round(time.time(), 3)}
        self.requests.append(r)
        self._save(r)
        return r

    def issue(self, source, tool, code, message, severity="normal"):
        key = f"{source}:{tool}:{code}"
        e = self.issues.get(key)
        if e:
            e["count"] += 1
            e["last"] = message[:300]
            e["t_last"] = round(time.time(), 3)
        else:
            e = self.issues[key] = {"kind": "issue", "key": key, "id": f"iss_{len(self.issues) + 1}", "source": source,
                                    "tool": tool, "code": code, "first": message[:300], "last": message[:300],
                                    "severity": severity, "count": 1, "t_first": round(time.time(), 3)}
            e["t_last"] = e["t_first"]
        self._save(e)
        return e


def meta_tools(book):
    """Built-in tools every session has: ask for a new ability, report a problem. They write only to the book."""
    def request_capability(ctx, name, purpose, why, example="", needs=()):
        r = book.request(name, purpose, why, example, needs)
        return {"request_id": r["id"], "status": r["status"], "times_asked": r["asked"],
                "note": "A person reviews requests. Until it is built and approved you cannot use it; tell the user "
                        "what you asked for and carry on without it."}

    def report_issue(ctx, summary, tool="", severity="normal"):
        e = book.issue("model", tool or "-", "report", summary, severity)
        return {"issue_id": e["id"], "times_reported": e["count"]}
    return [
        Tool("request_capability", "Ask for a new skill or tool you do not have (or a permission you lack). A person "
             "reviews it; it does not give you the ability now.",
             {"type": "object", "properties": {
                 "name": {"type": "string", "pattern": r"^[a-z][a-z0-9_]{1,47}$", "description": "proposed tool name, area_verb"},
                 "purpose": {"description": "what the new skill or permission would do", "type": "string", "minLength": 5, "maxLength": 200},
                 "why": {"type": "string", "minLength": 5, "maxLength": 300, "description": "what you were asked or wanted to do"},
                 "example": {"type": "string", "maxLength": 200, "description": "an example call or request"},
                 "needs": {"type": "array", "items": {"type": "string"}, "maxItems": 5, "description": "permissions it would need"}},
              "required": ["name", "purpose", "why"], "additionalProperties": False},
             request_capability, returns="{request_id, status}", effect="write", tags=("skill", "ability", "new", "tool")),
        Tool("report_issue", "Record a problem you met (a tool that misbehaves, confusing results, something missing) "
             "so it can be fixed later.",
             {"type": "object", "properties": {
                 "summary": {"description": "what went wrong", "type": "string", "minLength": 5, "maxLength": 300}, "tool": {"description": "tool involved, if any", "type": "string", "maxLength": 48},
                 "severity": {"description": "how much it matters", "type": "string", "enum": ["low", "normal", "high"]}},
              "required": ["summary"], "additionalProperties": False},
             report_issue, returns="{issue_id}", effect="write", tags=("bug", "problem", "error")),
    ]


class Runtime:
    def __init__(self, registry, policy, ctx=None, audit=None, journal=None, dedupe_writes=True, book=None):
        self.registry, self.policy, self.ctx = registry, policy, ctx
        self.audit = audit or AuditLog()
        self.journal = journal or Journal()
        self.book = book or CapabilityBook()
        self.approvals = Approvals()
        self.dedupe_writes = dedupe_writes
        self.n = 0
        self.actor = ("model", "model")   # who proposes calls here (an ability's inner runtime: runtime, ability:<name>)

    def execute(self, tool_name, args, raw=None, call_id=None):
        """One proposed call -> Result. raw: the model text it came from (audit only)."""
        self.n += 1
        cid = call_id or f"call_{self.n}_{uuid.uuid4().hex[:6]}"
        tool = self.registry.get(tool_name) if isinstance(tool_name, str) else None
        self.audit.write("proposal", self.actor, call_id=cid, tool=str(tool_name)[:80],
                         args=args if isinstance(args, dict) else str(args)[:200], raw=(raw or "")[:400])
        if tool is None:
            close = difflib.get_close_matches(str(tool_name), list(self.registry.tools), n=3, cutoff=0.5)
            known = ", ".join(sorted(self.registry.tools))[:400]
            return self._end(Result(cid, str(tool_name), "unknown_tool",
                                    error={"code": "unknown_tool", "message": f"no tool named {tool_name!r}",
                                           "did_you_mean": close, "hint": HINTS["unknown_tool"] + f" Tools: {known}"}))
        if not isinstance(args, dict):
            return self._end(Result(cid, tool.name, "invalid_args",
                                    error={"code": "invalid_args", "message": "arguments must be a JSON object"}))
        errs = validate(tool.params, args)
        if errs:
            return self._end(Result(cid, tool.name, "invalid_args",
                                    error={"code": "invalid_args", "message": "; ".join(errs)[:500],
                                           "problems": problems(errs)[:8], "hint": "Fix these arguments and call again."}))
        args = apply_defaults(tool.params, args)
        args_c = canonical(args)
        h = args_sha256(args)
        decision, why = self.policy.decide(tool, self.registry)
        approval = None
        if decision == PROMPT:
            approval = self.approvals.take(tool.name, h)
            if approval:
                # the identical call a person approved: it runs as that call_id and uses the approval up
                decision, why, cid = ALLOW, "approved", approval["call_id"]
        self.audit.write("check", call_id=cid, tool=tool.name, args_sha256=h, decision=decision, why=why,
                         approval_id=approval and approval["approval_id"])
        if decision == DENY:
            key = why.split(":")[0]
            return self._end(Result(cid, tool.name, "denied",
                                    error={"code": key, "message": why, "hint": HINTS.get(key, "")}))
        if decision == PROMPT:
            req = self.approvals.request(cid, tool.name, args, tool.effect)
            return self._end(Result(req["call_id"], tool.name, "needs_approval",
                                    error={"code": "approval_required", "message": f"{tool.name} needs a person's approval",
                                           "hint": HINTS["approval_required"]}))
        aid = approval and approval["approval_id"]
        writes = tool.effect != "read"
        key = idem_key(tool.name, args_c)
        prev = self.journal.get(key) if writes else None
        if prev and prev["state"] == "completed" and self.dedupe_writes and not tool.idempotent:
            return self._end(Result(cid, tool.name, "duplicate", output=prev.get("output"),
                                    error={"code": "duplicate", "message": "this exact call already succeeded earlier",
                                           "hint": "It was not repeated. Use the earlier output and move on."}))
        if prev and prev["state"] in ("uncertain", "pending") and not tool.idempotent:
            # an earlier attempt may have taken effect: find out before doing it again
            found = None
            if tool.reconcile:
                try:
                    found = tool.reconcile(self.ctx, **json.loads(args_c))
                except Exception:   # noqa: BLE001
                    found = None
                self.audit.write("check", call_id=cid, tool=tool.name, args_sha256=h, reconcile=key,
                                 found=found is not None)
            if found is not None:
                self.journal.mark(key, "completed", tool=tool.name, args=args_c, output=found, how="reconciled")
                return self._end(Result(cid, tool.name, "duplicate", output=found,
                                        error={"code": "duplicate", "message": "an earlier attempt had already taken effect",
                                               "hint": "It was not repeated. Use this output and move on."}))
            if not tool.reconcile:
                return self._end(Result(cid, tool.name, "outcome_unknown",
                                        error={"code": "outcome_unknown",
                                               "message": "an earlier attempt of this exact call may or may not have happened",
                                               "hint": "Check with a read tool if you can, and tell the user; a person can "
                                                       "confirm whether it happened before it is tried again."}))
        # execution: the validated dict itself is what the tool receives (a copy, so the tool cannot alter the log)
        call_args = json.loads(args_c)
        cancel = threading.Event()
        if tool.cancellable:
            call_args["_cancel"] = cancel
        if tool.idempotency_key:
            call_args["_idem_key"] = key
        if writes:
            self.journal.mark(key, "pending", tool=tool.name, args=args_c, call_id=cid)
        t0 = int(time.time() * 1000)
        self.audit.write("execute_start", call_id=cid, tool=tool.name, args_sha256=h, approval_id=aid, key=key)
        box = {}

        def body():
            try:
                box["out"] = tool.fn(self.ctx, **call_args)
            except ToolError as e:
                box["err"] = e
            except ToolUncertain as e:
                box["unc"] = str(e)
            except Exception as e:   # noqa: BLE001 - a crashing tool is a result, not a runtime crash
                box["crash"] = f"{type(e).__name__}: {e}"[:300]
        th = threading.Thread(target=body, daemon=True)
        th.start()
        th.join(tool.timeout_s)
        if th.is_alive():
            cancel.set()   # cooperative: a cancellable tool stops and says so; others cannot be stopped from here
            if tool.cancellable:
                th.join(min(2.0, tool.timeout_s))

        def done(r, effect):
            r.executed, r.approval_id, r.started_at_ms = True, aid, t0
            r.effect_status = effect if writes else "none"
            return self._end(r)
        if th.is_alive():
            # still running: the runtime does not know whether (or when) it takes effect
            if writes:
                self.journal.mark(key, "uncertain", why="timed out and could not be stopped")
            return done(Result(cid, tool.name, "outcome_unknown" if writes else "timeout",
                               error={"code": "outcome_unknown" if writes else "timeout",
                                      "message": f"no answer within {tool.timeout_s} s"
                                      + ("; it is still running and may take effect" if writes else ""),
                                      "hint": "Check with a read tool before trying again." if writes else "",
                                      "retryable": not writes}), "unknown")
        # the body has stopped: box holds exactly one of out / err (nothing changed) / unc / crash
        if "unc" in box or "crash" in box:
            if writes:
                self.journal.mark(key, "uncertain", why=box.get("unc") or box.get("crash"))
            code = "outcome_unknown" if writes else "tool_crashed"
            return done(Result(cid, tool.name, "outcome_unknown" if writes else "error",
                               error={"code": code, "message": (box.get("unc") or box.get("crash"))[:300],
                                      "hint": "It may have taken effect: check before trying again." if writes else ""}),
                        "unknown")
        if "err" in box:
            e = box["err"]
            if writes:
                self.journal.mark(key, "failed", code=e.code)
            return done(Result(cid, tool.name, "timeout" if e.code == "cancelled" else "error", output=e.data,
                               error={"code": e.code, "message": e.message, "hint": e.hint, "retryable": e.retryable}),
                        "not_applied")
        out = box.get("out")
        if writes:
            self.journal.mark(key, "completed", output=out)
        return done(Result(cid, tool.name, "ok", output=out, changed=writes), "applied")

    def pending_approvals(self):
        """The approval requests a person is asked about (contract approval_request records, by call_id)."""
        return self.approvals.show()

    def approve(self, call_id, by):
        """A person approves the one pending call with this call_id. Returns the approval record (single use),
        or None for an unknown or already decided call_id. Other pending calls stay pending."""
        a = self.approvals.decide(call_id, by, True)
        self.audit.write("approval", ("person", by), call_id=call_id, approval_id=a and a["approval_id"],
                         tool=a and a["tool"], args_sha256=a and a["args_sha256"], found=a is not None)
        return a

    def decline(self, call_id, by):
        a = self.approvals.decide(call_id, by, False)
        self.audit.write("decline", ("person", by), call_id=call_id, approval_id=a and a["approval_id"],
                         tool=a and a["tool"], args_sha256=a and a["args_sha256"], found=a is not None)
        return a

    def resolve_uncertain(self, key, happened, by, output=None):
        """A person settles an uncertain call: it happened (completed) or it did not (failed; may run again)."""
        e = self.journal.get(key)
        if not e or e["state"] not in ("uncertain", "pending"):
            return False
        self.journal.mark(key, "completed" if happened else "failed", output=output, resolved_by=by)
        self.audit.write("execute_end", ("person", by), call_id=e.get("call_id"), tool=e.get("tool"), key=key,
                         resolved="applied" if happened else "not_applied")
        return True

    def _end(self, r):
        if r.executed:
            r.ended_at_ms = int(time.time() * 1000)
        ev = self.audit.write("execute_end" if r.executed else "check", call_id=r.call_id, tool=r.tool,
                              approval_id=r.approval_id, status=r.status, error=(r.error or {}).get("code"),
                              effect_status=r.effect_status)
        r.audit_id = ev["audit_id"]
        if r.status in ("invalid_args", "unknown_tool", "denied", "error", "timeout", "outcome_unknown"):
            # every failure is evidence for improving a tool, a contract or a prompt; an unknown tool name is a
            # missing capability the model reached for
            self.book.issue("runtime", r.tool, (r.error or {}).get("code") or r.status, (r.error or {}).get("message", ""))
            self.audit.write("issue", call_id=r.call_id, tool=r.tool, code=(r.error or {}).get("code") or r.status)
        return r
