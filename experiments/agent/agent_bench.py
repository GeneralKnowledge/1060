"""C0: can a small local model work as a Python coding agent?

The agent gets an empty project folder and a task, and acts one JSON action at a time
(write / read / run / test / done), each reply forced into that shape by llama-server's
JSON-schema grammar. After it says done or runs out of steps, hidden acceptance tests it
never saw decide the score. This is the loop planned for the iPhone (ixOS Device Lab), run
here on the GTX 1060 first to choose the model and the prompt.

  python3 experiments/agent/agent_bench.py --bin BIN --out DIR --models A.gguf B.gguf
  python3 experiments/agent/agent_bench.py --fake --out DIR      # harness self-check, no model

Code the agent writes runs in a subprocess in a temp dir (10 s timeout). Stdlib only.
"""
import argparse
import difflib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from codebase_tasks import CODEBASE_TASKS
from project_tasks import PROJECT_TASKS
from tasks import TASKS

ALL_TASKS = TASKS + PROJECT_TASKS + CODEBASE_TASKS

PORT = 8098
RT = ["-ngl", "99", "-fa", "on", "-b", "2048", "-ub", "256", "-np", "1"]
RESULT_CHARS = 1500

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string", "maxLength": 400},
        "action": {"enum": ["write", "read", "run", "test", "done"]},
        "path": {"type": "string", "maxLength": 160},
        "content": {"type": "string"},
    },
    "required": ["thought", "action", "path", "content"],
}

# Codebase tasks: the agent changes an existing file, so it also gets `edit` (replace one exact, unique snippet).
EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string", "maxLength": 400},
        "action": {"enum": ["edit", "write", "read", "run", "test", "done"]},
        "path": {"type": "string", "maxLength": 160},
        "old": {"type": "string"},
        "content": {"type": "string"},
    },
    "required": ["thought", "action", "path", "old", "content"],
}

SYSTEM = """You are a coding agent. You work in an empty project folder, and only the Python 3 standard library is available.
Build what the user asks as small Python files, and write unittest tests for it in files named test_*.py.

Every reply is exactly one JSON action:
{"thought": "<one or two short sentences>", "action": "<write|read|run|test|done>", "path": "<file name or empty>", "content": "<file text or empty>"}

- write: create or replace the file `path` with the complete text in `content`.
- read: show the file `path`.
- run: run `python3 path` and show its output. `path` is the file name, optionally followed by arguments
  (e.g. "demo.py" or "tool.py add 5 --verbose").
- test: run all the unittest tests (test_*.py) and show the result.
- done: you have finished. Say done once your tests pass.

Work in small steps: write the module, write the tests, run test, then fix what fails and test again.
When a test fails, first decide which side is wrong: re-read the task. Your own test can be the mistake
(a wrong expected value); then fix the test, not the code. Never repeat an action that just failed the same way."""


EDIT_SYSTEM = """You are a coding agent working in an existing Python project. Only the Python 3 standard library is available.
The project's files are listed after each result. Read the code you need before you change it.

Every reply is exactly one JSON action:
{"thought": "<one or two short sentences>", "action": "<edit|write|read|run|test|done>", "path": "<file name or empty>", "old": "<text or empty>", "content": "<text or empty>"}

- read: show the file `path` with line numbers.
- edit: in file `path`, replace the text `old` with `content`. `old` must be copied exactly from the file
  (same indentation, whole lines, without the line numbers) and appear exactly once; include a few surrounding
  lines to make it unique.
- write: create or replace the whole file `path` with `content` (use it for new files, not to change a big file).
- run: run `python3 path` and show its output (`path` may include arguments).
- test: run all the unittest tests (test_*.py) and show the result.
- done: you have finished. Say done once the tests pass.

Work in small steps: read the code, make one change, run test, then fix what fails and test again.
When a test fails, decide which side is wrong: your own new test can be the mistake. Keep the existing tests passing.
Never repeat an action that just failed the same way."""


# --- the model ---------------------------------------------------------------

def post(body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server did not become ready")


class ServerModel:
    def __init__(self, think, max_tokens, schema=ACTION_SCHEMA):
        self.think, self.max_tokens, self.schema = think, max_tokens, schema

    def __call__(self, messages):
        body = {"messages": messages, "temperature": 0, "seed": 1, "max_tokens": self.max_tokens,
                "chat_template_kwargs": {"enable_thinking": self.think},
                "response_format": {"type": "json_schema", "json_schema": {"name": "action", "schema": self.schema}}}
        r = post(body)
        ch = r["choices"][0]
        tm = r.get("timings", {})
        return (ch["message"].get("content") or "", ch.get("finish_reason"),
                {"prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"),
                 "predicted_ms": tm.get("predicted_ms"), "prompt_ms": tm.get("prompt_ms"),
                 "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted")})


class FakeModel:
    """Writes the task's reference solution, runs the tests, says done: checks the harness."""

    def __init__(self, task, tests_first=False, given=False):
        if task.get("edits"):   # codebase task: read, apply the reference edits, add the hidden tests as own tests
            self.script = [{"thought": "read", "action": "read", "path": "json_constraint.py", "old": "", "content": ""}]
            self.script += [{"thought": "edit", "action": "edit", "path": "json_constraint.py", "old": o, "content": n}
                            for o, n in task["edits"]]
            self.script += [{"thought": "tests", "action": "write", "path": "test_new.py", "old": "", "content": task["hidden"]},
                            {"thought": "test", "action": "test", "path": "", "old": "", "content": ""},
                            {"thought": "finished", "action": "done", "path": "", "old": "", "content": ""}]
            return
        files = list(task["reference"].items())
        if given:
            pass
        elif tests_first:
            files.insert(0, ("test_own.py", task["hidden"]))
        else:
            files.append(("test_own.py", task["hidden"]))
        self.script = [{"thought": "write", "action": "write", "path": p, "content": c} for p, c in files]
        self.script += [{"thought": "test", "action": "test", "path": "", "content": ""},
                        {"thought": "finished", "action": "done", "path": "", "content": ""}]

    def __call__(self, messages):
        return json.dumps(self.script.pop(0)), "stop", {}


# --- the tools ---------------------------------------------------------------

def safe_path(ws, name):
    p = (ws / name).resolve()
    if not name or ws.resolve() not in p.parents:
        raise ValueError(f"bad path {name!r}: use a plain file name inside the project")
    return p


def run_cmd(ws, args, timeout=10):
    try:
        p = subprocess.run([sys.executable, "-E", "-s", *args], cwd=ws, capture_output=True, text=True,
                           timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        return p.returncode, out
    except subprocess.TimeoutExpired:
        return -1, f"timed out after {timeout} s"


def tail(text, n=RESULT_CHARS):
    return text if len(text) <= n else "...\n" + text[-n:]


def files_line(ws):
    names = sorted(p.name for p in ws.iterdir() if p.is_file() and not p.name.startswith("_hidden"))
    return "Files: " + (", ".join(f"{n} ({len((ws / n).read_text().splitlines())} lines)" for n in names) or "none")


NUM_PREFIX = re.compile(r"^\s*\d+ {1,2}")


def _strip_numbers(t):
    """`old` copied from a numbered read ("  12  code"): drop the prefixes if every non-blank line has one."""
    lines = t.splitlines()
    if lines and all(NUM_PREFIX.match(ln) for ln in lines if ln.strip()):
        return "\n".join(NUM_PREFIX.sub("", ln, count=1) for ln in lines) + ("\n" if t.endswith("\n") else "")
    return t


def _indent(ln):
    return len(ln) - len(ln.lstrip(" "))


def apply_edit(text, old, new):
    """Replace `old` with `new` in `text` the way a forgiving agent tool does (cf. Aider): exact unique match first,
    then with line-number prefixes removed, then line by line ignoring indentation and trailing spaces (the new
    lines are shifted by the same indentation difference). Returns (new_text, note) or (None, why)."""
    if not old.strip():
        return None, "`old` is empty. Copy the lines to replace from the file."
    if text.count(old) == 1:
        i = text.index(old)
        return text[:i] + new + text[i + len(old):], f" at line {text[:i].count(chr(10)) + 1}"
    old2, new2 = _strip_numbers(old), _strip_numbers(new)
    if old2 != old and text.count(old2) == 1:
        i = text.index(old2)
        return text[:i] + new2 + text[i + len(old2):], f" at line {text[:i].count(chr(10)) + 1} (line numbers removed)"
    flines = text.splitlines()
    olines = [ln for ln in old2.splitlines()]
    while olines and not olines[0].strip():
        olines.pop(0)
    while olines and not olines[-1].strip():
        olines.pop()
    key = [ln.strip() for ln in olines]
    hits = [i for i in range(len(flines) - len(key) + 1)
            if [ln.strip() for ln in flines[i:i + len(key)]] == key]
    if len(hits) == 1:
        i = hits[0]
        shift = _indent(flines[i]) - _indent(olines[0])
        out = []
        for ln in new2.splitlines():
            if ln.strip() and shift > 0:
                ln = " " * shift + ln
            elif ln.strip() and shift < 0:
                ln = ln[min(-shift, _indent(ln)):]
            out.append(ln)
        res = flines[:i] + out + flines[i + len(key):]
        return "\n".join(res) + ("\n" if text.endswith("\n") else ""), f" at line {i + 1} (matched ignoring indentation)"
    if len(hits) > 1:
        return None, f"`old` matches {len(hits)} places (lines {', '.join(str(h + 1) for h in hits[:5])}). Add surrounding lines to make it unique."
    # show where the first line of `old` is closest, so the model can copy the real text
    first = key[0] if key else ""
    best = max(range(len(flines)), key=lambda i: difflib.SequenceMatcher(None, flines[i].strip(), first).ratio(), default=0)
    lo, hi = max(best - 2, 0), min(best + max(len(key), 1) + 2, len(flines))
    near = "\n".join(f"{i + 1:4d}  {flines[i]}" for i in range(lo, hi))
    return None, ("`old` is not in the file. The closest lines are below; copy them exactly (without the line numbers):\n"
                  + near)


RANGE = re.compile(r"^(.*?)(?::| +)(\d+)\s*-\s*(\d+)$")


def split_range(path):
    """"file.py:120-200" (or "file.py 120-200") -> ("file.py", (120, 200)); anything else -> (path, None)"""
    m = RANGE.match(path.strip())
    if m and m.group(1).endswith(".py"):
        return m.group(1), (int(m.group(2)), int(m.group(3)))
    return path, None


def act(ws, a):
    kind, path = a["action"], a.get("path", "")
    if kind in ("edit", "write"):
        path = split_range(path)[0]
    if kind == "write":
        p = safe_path(ws, path)
        p.write_text(a.get("content", ""))
        return f"Wrote {path}."
    if kind == "edit":
        p = safe_path(ws, path)
        if not p.is_file():
            return f"No file {path}."
        text = p.read_text()
        new_text, how = apply_edit(text, a.get("old", ""), a.get("content", ""))
        if new_text is None:
            return f"Edit refused: {how}"
        p.write_text(new_text)
        return f"Edited {path}{how}."
    if kind == "read":
        path, rng = split_range(path)
        p = safe_path(ws, path)
        if not p.is_file():
            return f"No file {path}."
        if a.get("_numbered"):
            lines = p.read_text().splitlines()
            cap = a.get("_maxlines") or 0
            if not rng and not cap:
                return "\n".join(f"{i + 1:4d}  {ln}" for i, ln in enumerate(lines))
            lo, hi = rng or (1, len(lines))
            lo = min(max(lo, 1), max(len(lines), 1))
            hi = min(max(hi, lo), len(lines))
            if cap and hi - lo + 1 > cap:
                hi = lo + cap - 1
            body = "\n".join(f"{i + 1:4d}  {lines[i]}" for i in range(lo - 1, hi))
            more = (f"\n(lines {lo}-{hi} of {len(lines)}; read {path}:{hi + 1}-{min(hi + cap, len(lines)) if cap else len(lines)} for more)"
                    if hi < len(lines) or lo > 1 else "")
            return body + more
        return tail(p.read_text(), 3000)
    if kind == "run":
        try:
            words = shlex.split(path)
        except ValueError:
            words = path.split()
        # "python3 tool.py add 5": drop anything before the script, keep what follows as arguments
        i = next((k for k, w in enumerate(words) if w.endswith(".py")), 0)
        path, args = (words[i], words[i + 1:]) if words else ("", [])
        p = safe_path(ws, path)
        if not p.is_file():
            return f"No file {path}."
        code, out = run_cmd(ws, [p.name, *args])
        return f"Exit code {code}.\n{tail(out)}"
    if kind == "test":
        code, out = run_cmd(ws, ["-m", "unittest", "discover", "-p", "test*.py"], timeout=30)
        return f"Tests {'passed' if code == 0 else 'FAILED'}.\n{tail(out)}"
    return "Done."


def hidden_score(ws, task):
    (ws / "_hidden_test.py").write_text(task["hidden"])
    code, out = run_cmd(ws, ["-m", "unittest", "-v", "_hidden_test"], timeout=60)
    ran = re.search(r"Ran (\d+) test", out)
    n = int(ran.group(1)) if ran else 0
    bad = re.search(r"FAILED \((.*?)\)", out)
    failed = sum(int(x) for x in re.findall(r"=(\d+)", bad.group(1))) if bad else 0
    return {"hidden_pass": code == 0 and n > 0, "hidden_tests": n, "hidden_failed": failed if n else None,
            "hidden_tail": tail(out, 600)}


READ_LINES = 0   # --read-lines: most lines one numbered read shows (0: the whole file)
KEEP_RECENT = 8  # messages at the end of the conversation that stay in full


def compact(history, shorten_before=None):
    """Save context: older full copies of a file the agent rewrote become a note, and tool results
    (test output, file reads) older than the last KEEP_RECENT messages are cut to their first lines.
    shorten_before: cut the tool results before this index instead (budget mode keeps it fixed between
    compactions, so the prompt only grows at the end and the server can reuse its cached prefix)."""
    if shorten_before is None:
        shorten_before = len(history) - KEEP_RECENT
    last_write = {}
    for i, m in enumerate(history):
        if m["role"] == "assistant" and m.get("_action", {}).get("action") == "write":
            last_write[m["_action"]["path"]] = i
    out = []
    for i, m in enumerate(history):
        a = m.get("_action")
        if a and a.get("action") == "write" and last_write.get(a["path"]) != i:
            short = dict(a, content=f"<{len(a['content'].splitlines())} lines, since replaced>")
            out.append({"role": "assistant", "content": json.dumps(short)})
        elif (m["role"] == "user" and i >= 2 and i < shorten_before
              and len(m["content"].splitlines()) > 4):
            lines = m["content"].splitlines()
            out.append({"role": "user", "content": "\n".join(lines[:3] + [f"<{len(lines) - 3} older lines dropped>"])})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


class Budget:
    """--ctx-budget: keep every prompt under `tokens` (counted by the server's own template and tokenizer) for
    models whose context is small (27B on the 1060: ~5.9K). Compaction is sticky: when a prompt would not fit,
    older results are shortened and, if that is not enough, the oldest steps are dropped, down to `target` of
    the budget; then later steps only append, so a server that checkpoints at the last assistant header
    re-processes just the newest reply and result each step instead of the whole prompt."""

    def __init__(self, tokens, target=0.75, keep=4):
        self.tokens, self.target, self.keep = tokens, target, keep

    def count(self, msgs):
        req = lambda path, body: post_to(path, body)
        prompt = req("/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        return len(req("/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"])

    def view(self, history, rec):
        st = rec.setdefault("_budget", {"cut": 2, "drop": 0})
        msgs = self.render(history, st)
        n = self.count(msgs)
        if n <= self.tokens:
            rec["budget_max"] = max(rec.get("budget_max", 0), n)
            return msgs
        rec["compactions"] = rec.get("compactions", 0) + 1
        goal = int(self.tokens * self.target)
        st["cut"] = max(st["cut"], len(history) - self.keep)
        msgs = self.render(history, st); n = self.count(msgs)
        # drop the oldest whole steps (assistant action + its result) until it fits, keeping the last two messages
        while n > goal and 2 + 2 * (st["drop"] + 1) <= len(history) - 2:
            st["drop"] += 1
            msgs = self.render(history, st); n = self.count(msgs)
        if n > goal:   # still too big: shorten everything but the newest result
            st["cut"] = len(history) - 1
            msgs = self.render(history, st); n = self.count(msgs)
        rec["budget_max"] = max(rec.get("budget_max", 0), n)
        return msgs

    @staticmethod
    def render(history, st):
        msgs = compact(history, shorten_before=st["cut"])
        d = st["drop"]
        if d:
            gone = [m["_action"]["action"] + (f" {m['_action'].get('path')}" if m["_action"].get("path") else "")
                    for m in history[2:2 + 2 * d] if m.get("_action")]
            note = (f"\n\n(Context is short: {d} earlier steps were removed ({', '.join(gone[-12:])}). "
                    "The files hold all changes so far; read them again if you need to.)")
            msgs = msgs[:1] + [dict(msgs[1], content=msgs[1]["content"] + note)] + msgs[2 + 2 * d:]
        return msgs


def post_to(path, body, timeout=120):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


TEST_SYSTEM = """You write unittest tests for a Python task, before anyone writes the code. Only the Python 3
standard library is available. Write ONE file named test_<module>.py that imports the module the task names.
Check only what the task states, with small examples whose expected values you have worked out by hand.
Do not write the module itself.

Reply with exactly one JSON action:
{"thought": "<one or two short sentences>", "action": "write", "path": "test_<module>.py", "content": "<the test file>"}"""

CODE_SYSTEM = """You are a coding agent. You work in a project folder, and only the Python 3 standard library is available.
The tests for the task are already written and locked: you cannot change them. Write the code that makes them pass.

Every reply is exactly one JSON action:
{"thought": "<one or two short sentences>", "action": "<write|read|run|test|done>", "path": "<file name or empty>", "content": "<file text or empty>"}

- write: create or replace the file `path` with the complete text in `content` (not a test_*.py file).
- read: show the file `path`.
- run: run `python3 path` and show its output. `path` is the file name, optionally followed by arguments
  (e.g. "demo.py" or "tool.py add 5 --verbose").
- test: run all the tests and show the result.
- done: you have finished. Say done once the tests pass.

Work in small steps: write the module, run test, read the failures, fix the code and test again.
If you are sure after a few tries that a test contradicts the task, say done and explain why in thought.
Never repeat an action that just failed the same way."""


def agent_loop(model, ws, history, rec, steps, label, locked_tests=False, stop_after_test_write=False):
    budget = getattr(model, "budget", None)
    """Run up to `steps` actions. Returns how it ended: done, tests_written, steps, time or a server error."""
    for _ in range(steps):
        if time.time() > rec.get("deadline", float("inf")):
            return "time"
        rec["steps"] += 1
        try:
            text, finish, tm = model(budget.view(history, rec) if budget else compact(history))
        except urllib.error.HTTPError as e:
            return f"server error {e.code}: {e.read()[:200]!r}"
        rec["gen_tokens"] += tm.get("predicted_n") or 0
        for k in ("predicted_ms", "prompt_n", "prompt_ms", "draft_n", "draft_n_accepted"):
            rec["t_" + k] = rec.get("t_" + k, 0) + (tm.get(k) or 0)
        rec["max_prompt"] = max(rec["max_prompt"], tm.get("prompt_n") or 0)
        try:
            a = json.loads(text)
            assert a.get("action") in ("edit", "write", "read", "run", "test", "done")
        except Exception:
            rec["invalid"] += 1
            history += [{"role": "assistant", "content": text[:2000]},
                        {"role": "user", "content": f"That was not one valid JSON action (finish: {finish}). Reply with one JSON action."}]
            continue
        rec["actions"].append(a["action"] + (f" {a['path']}" if a.get("path") else ""))
        if a["action"] == "read" and rec.get("numbered"):
            a = dict(a, _numbered=True, _maxlines=rec.get("read_lines") or 0)
        history.append({"role": "assistant", "content": json.dumps({k: v for k, v in a.items() if not k.startswith("_")}),
                        "_action": a})
        if a["action"] == "done" and not stop_after_test_write:
            return "done"
        is_test = Path(a.get("path", "")).name.startswith("test")
        if stop_after_test_write and not (a["action"] == "write" and is_test):
            result = "Write the test file now: action write, path test_<module>.py."
        elif locked_tests and a["action"] == "write" and is_test:
            result = "Test files are locked. Change the code, not the tests."
        else:
            try:
                result = act(ws, a)
            except Exception as e:
                result = f"Error: {e}"
            if stop_after_test_write:
                code, out = run_cmd(ws, ["-m", "py_compile", a["path"]])
                if code == 0:
                    print(f"  {label}: wrote {a['path']}", flush=True)
                    return "tests_written"
                result = f"That test file has a syntax error, write it again:\n{tail(out, 600)}"
        prev = [m.get("_action") for m in history[:-1] if m.get("_action")]
        if prev and prev[-1] == a and a["action"] != "write":
            result += "\nYou just did exactly this. Do something different."
        history.append({"role": "user", "content": f"{result}\n{files_line(ws)}"})
        print(f"  {label} step {rec['steps']}: {rec['actions'][-1]} -> {result.splitlines()[0][:80]}", flush=True)
    return "steps"


def run_task(model, task, max_steps, log, tests_first=False, max_task_s=None, given_tests=False):
    max_steps = task.get("max_steps", max_steps)
    ws = Path(tempfile.mkdtemp(prefix=f"agent-{task['id']}-"))
    rec = {"task": task["id"], "level": task["level"], "steps": 0, "invalid": 0, "finished": "steps",
           "gen_tokens": 0, "max_prompt": 0, "actions": [], "mode": "given_tests" if given_tests else "tests_first" if tests_first else "single"}
    if task.get("max_s") or max_task_s:
        rec["deadline"] = time.time() + (task.get("max_s") or max_task_s)
    transcripts = []
    t0 = time.time()
    try:
        if given_tests:
            # The acceptance tests are handed over up front (as a person would write or approve them), locked.
            (ws / "test_acceptance.py").write_text(task["hidden"])
            h = [{"role": "system", "content": CODE_SYSTEM},
                 {"role": "user", "content": f"{task['spec']}\n\ntest_acceptance.py (locked):\n```python\n{task['hidden']}\n```"}]
            rec["finished"] = agent_loop(model, ws, h, rec, max_steps, task["id"], locked_tests=True)
            transcripts.append(h)
        elif task.get("files"):
            # Codebase task: the project already has files (our real code), the agent changes them.
            for name, text in task["files"]().items():
                (ws / name).write_text(text)
            rec["numbered"] = True
            rec["read_lines"] = READ_LINES
            h = [{"role": "system", "content": EDIT_SYSTEM}, {"role": "user", "content": f"{task['spec']}\n\n{files_line(ws)}"}]
            rec["finished"] = agent_loop(model, ws, h, rec, max_steps, task["id"])
            transcripts.append(h)
        elif tests_first:
            # Step 1: tests from the task alone, in their own conversation (at most 3 tries).
            h1 = [{"role": "system", "content": TEST_SYSTEM}, {"role": "user", "content": task["spec"]}]
            end1 = agent_loop(model, ws, h1, rec, 3, f"{task['id']} tests", stop_after_test_write=True)
            transcripts.append(h1)
            rec["test_steps"] = rec["steps"]
            tests = {p.name: p.read_text() for p in sorted(ws.glob("test*.py"))}
            if end1 != "tests_written" or not tests:
                rec["finished"] = "no tests" if end1 == "steps" else end1
            else:
                # Step 2: a fresh conversation that sees the task and the locked tests, and writes the code.
                shown = "\n\n".join(f"{n} (locked):\n```python\n{c}\n```" for n, c in tests.items())
                h2 = [{"role": "system", "content": CODE_SYSTEM},
                      {"role": "user", "content": f"{task['spec']}\n\n{shown}"}]
                rec["finished"] = agent_loop(model, ws, h2, rec, max_steps - rec["steps"], task["id"], locked_tests=True)
                transcripts.append(h2)
                if any((ws / n).read_text() != c for n, c in tests.items() if (ws / n).exists()):
                    rec["tests_changed"] = True  # should never happen: writes to tests are refused
        else:
            h = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["spec"]}]
            rec["finished"] = agent_loop(model, ws, h, rec, max_steps, task["id"])
            transcripts.append(h)
        rec["wall_s"] = round(time.time() - t0, 1)
        rec.pop("deadline", None)
        if "_budget" in rec:
            rec["budget_state"] = rec.pop("_budget")
        if rec.get("t_predicted_ms"):
            rec["gen_tok_s"] = round(rec["gen_tokens"] / rec["t_predicted_ms"] * 1000, 1)
        if rec.get("t_draft_n"):
            rec["draft_accept"] = round(rec["t_draft_n_accepted"] / rec["t_draft_n"], 3)
        code, out = run_cmd(ws, ["-m", "unittest", "discover", "-p", "test*.py"], timeout=30)
        rec["own_tests_pass"] = code == 0 and "Ran 0 tests" not in out
        rec.update(hidden_score(ws, task))
        rec["files"] = {p.name: p.read_text() for p in ws.iterdir()
                        if p.is_file() and p.suffix == ".py" and not p.name.startswith("_hidden")}
        log.write(json.dumps({"task": task["id"], "transcript": [[{"role": m["role"], "content": m["content"]}
                                                                    for m in h] for h in transcripts]}) + "\n")
    finally:
        shutil.rmtree(ws, ignore_errors=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", help="llama.cpp build/bin with llama-server")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--tasks", nargs="*", help="task ids (default: all)")
    ap.add_argument("--max-steps", type=int, default=14)
    ap.add_argument("--max-task-s", type=float, help="stop a task after this many seconds")
    ap.add_argument("--tag", help="name for this model run in the outputs")
    ap.add_argument("--given-tests", action="store_true",
                    help="hand the agent the acceptance tests (locked) instead of having it write its own")
    ap.add_argument("--max-tokens", type=int, default=3000, help="per reply")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--think", action="store_true", help="thinking on (default off)")
    ap.add_argument("--server-args", default=" ".join(RT))
    ap.add_argument("--server-cmd", help="start this server instead of llama-server (e.g. our serve.py); "
                    "{model} and {port} are filled in; it must answer /health and /v1/chat/completions")
    ap.add_argument("--ctx-budget", help="keep each prompt under this many tokens (sticky compaction, see Budget); "
                    "'auto' = the server's n_ctx (GET /props) minus --max-tokens minus 64")
    ap.add_argument("--read-lines", type=int, default=0, help="codebase tasks: a read shows at most this many lines and "
                    "accepts a range (file.py:120-200); 0 = whole file (default)")
    ap.add_argument("--fake", action="store_true", help="scripted reference solutions, no model")
    ap.add_argument("--tests-first", action="store_true",
                    help="write the tests from the task first, then the code against locked tests")
    a = ap.parse_args()
    global READ_LINES, EDIT_SYSTEM
    if a.read_lines:
        READ_LINES = a.read_lines
        EDIT_SYSTEM = EDIT_SYSTEM.replace(
            "- read: show the file `path` with line numbers.",
            f"- read: show the file `path` with line numbers, at most {a.read_lines} lines at a time; `path` may end with a\n"
            "  line range to read, e.g. \"json_constraint.py:120-200\".")
    tasks = [t for t in ALL_TASKS if (t["id"] in a.tasks if a.tasks else t in TASKS)]
    if a.tasks:  # keep the order given on the command line
        tasks.sort(key=lambda t: a.tasks.index(t["id"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = ["fake"] if a.fake else a.models
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    with open(out / "runs.jsonl", "a") as fo, open(out / "transcripts.jsonl", "a") as log:
        for model_path in runs:
            tag = a.tag or (("fake" if a.fake else Path(model_path).stem + ("-think" if a.think else "")) +
                            ("-testsfirst" if a.tests_first else ""))
            proc = None
            if not a.fake:
                slog = open(out / f"server_{tag}.log", "w")
                if a.server_cmd:
                    cmd = shlex.split(a.server_cmd.format(model=model_path, port=PORT))
                else:
                    cmd = [str(Path(a.bin) / "llama-server"), "-m", model_path, "-c", str(a.ctx), "--jinja",
                           "--host", "127.0.0.1", "--port", str(PORT), *a.server_args.split()]
                proc = subprocess.Popen(cmd, stdout=slog, stderr=subprocess.STDOUT, start_new_session=True)
            t0 = time.time()
            recs = []
            try:
                load_s = wait_ready(proc) if proc else 0
                budget = None
                if a.ctx_budget and not a.fake:
                    n_ctx = None
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props", timeout=10) as r:
                            n_ctx = json.loads(r.read()).get("n_ctx")
                    except Exception as e:   # noqa: BLE001
                        print(f"[{tag}] /props failed: {e}", flush=True)
                    bt = (int(n_ctx) - a.max_tokens - 64) if a.ctx_budget == "auto" else int(a.ctx_budget)
                    if n_ctx and bt + a.max_tokens > int(n_ctx):
                        bt = int(n_ctx) - a.max_tokens - 64
                    budget = Budget(bt)
                    print(f"[{tag}] server context {n_ctx}, prompt budget {bt} tokens, replies up to {a.max_tokens}", flush=True)
                for task in tasks:
                    model = FakeModel(task, a.tests_first and not a.given_tests, given=a.given_tests) if a.fake else ServerModel(a.think, a.max_tokens, EDIT_SCHEMA if task.get("files") else ACTION_SCHEMA)
                    model.budget = budget if not a.fake else None
                    print(f"[{tag}] {task['id']}", flush=True)
                    rec = run_task(model, task, a.max_steps, log, a.tests_first, a.max_task_s, a.given_tests)
                    rec["model"] = tag
                    recs.append(rec)
                    fo.write(json.dumps(rec) + "\n")
                    fo.flush()
                    print(f"[{tag}] {task['id']}: hidden {'PASS' if rec['hidden_pass'] else 'FAIL'} "
                          f"({rec['hidden_tests']} tests, {rec['hidden_failed']} failed), {rec['steps']} steps, "
                          f"{rec['finished']}, {rec['wall_s']} s", flush=True)
            finally:
                if proc:   # the whole group: our serve.py runs the bonsai_serve engine as a child
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=120)  # the GPU driver can hold it for a while
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=120)
                    for _ in range(60):   # until the engine child is gone too
                        try:
                            os.killpg(proc.pid, 0)
                        except ProcessLookupError:
                            break
                        time.sleep(1)
            summary[tag] = {
                "hidden_pass": sum(r["hidden_pass"] for r in recs), "tasks": len(recs),
                "by_level": {lv: f"{sum(r['hidden_pass'] for r in recs if r['level'] == lv)}/{sum(1 for r in recs if r['level'] == lv)}"
                             for lv in sorted({r["level"] for r in recs})},
                "said_done": sum(r["finished"] == "done" for r in recs),
                "no_tests": sum(r["finished"] == "no tests" for r in recs),
                "own_tests_pass": sum(r["own_tests_pass"] for r in recs),
                "invalid_actions": sum(r["invalid"] for r in recs),
                "mean_steps": round(sum(r["steps"] for r in recs) / max(len(recs), 1), 1),
                "gen_tokens": sum(r["gen_tokens"] for r in recs),
                "max_prompt_tokens": max((r["max_prompt"] for r in recs), default=0),
                "gen_tok_s": round(sum(r["gen_tokens"] for r in recs) /
                                   max(sum(r.get("t_predicted_ms", 0) for r in recs), 1) * 1000, 1),
                "draft_accept": (round(sum(r.get("t_draft_n_accepted", 0) for r in recs) /
                                       sum(r.get("t_draft_n", 0) for r in recs), 3)
                                 if sum(r.get("t_draft_n", 0) for r in recs) else None),
                "load_s": round(load_s, 1), "wall_s": round(time.time() - t0, 1),
                "ctx_budget": budget.tokens if budget else None,
                "budget_max_prompt": max((r.get("budget_max", 0) for r in recs), default=0),
                "compactions": sum(r.get("compactions", 0) for r in recs),
                "prompt_tokens_processed": sum(r.get("t_prompt_n", 0) for r in recs),
                "prompt_s": round(sum(r.get("t_prompt_ms", 0) for r in recs) / 1000, 1),
            }
            print(tag, json.dumps(summary[tag]), flush=True)
            (out / "summary.json").write_text(json.dumps(summary, indent=2))  # after each model


if __name__ == "__main__":
    main()
