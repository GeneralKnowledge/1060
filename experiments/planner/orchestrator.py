#!/usr/bin/env python3
"""27B planner + 9B workers, steps 2-4 (thread "Build a 27B planner with 9B worker agents", PROTOCOL.md).

  planner  Bonsai-27B on the CPU (llama-server, patched fork, -ub 64). Writes one JSON event per line under a GBNF
           grammar, in short turns. When workers report evidence while it is writing, the stream is closed at the
           next complete line and the evidence becomes the next user message (llama.cpp's prompt cache keeps the rest).
  workers  Bonsai-9B agents on the GPU (serve.py --agents N). Each TASK/VERIFY line is dispatched the moment it is
           complete (after its `after` ids finish), to an agent loop from experiments/agent/agent_bench.py
           (read/edit/write/run/test actions under a JSON schema) in its OWN copy of the project.
  merges   a coder's changes go into the shared project only if the visible tests pass in its copy and the files
           it changed are unchanged in the project since it started (else: conflict, reported). Tool/verifier copies
           are thrown away. Nothing outside the temp project is touched.
  start    at t=0, before the 27B has read the task, one worker surveys the code (orient task), so the GPU starts
           at once and the planner's first evidence is ready early.

  python3 orchestrator.py --task json_enums --planner-url http://127.0.0.1:8097 --worker-url http://127.0.0.1:8098 --out DIR
  python3 orchestrator.py --task json_enums --fake --out DIR     # flow self-check, no models
Result: DIR/events.jsonl (every event, timed), DIR/summary.json (hidden tests, timings, counts).
"""
import argparse, difflib, json, os, queue, re, shutil, sys, tempfile, threading, time, urllib.error, urllib.request
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parent.parent / "agent"
sys.path.insert(0, str(AGENT_DIR))
import agent_bench as AB  # noqa: E402
from codebase_tasks import CODEBASE_TASKS  # noqa: E402

TASKS = {t["id"]: t for t in CODEBASE_TASKS}

GBNF = r'''
root    ::= event+
event   ::= "{\"ev\":\"" evtype "\",\"id\":\"" id "\"" deps? cancel? to? ",\"text\":\"" text "\"}\n"
evtype  ::= "PLAN" | "HYPOTHESIS" | "TASK" | "VERIFY" | "READ" | "REVISE" | "WAIT" | "COMPLETE"
deps    ::= ",\"after\":[" ( "\"" id "\"" ( ",\"" id "\"" )* )? "]"
cancel  ::= ",\"cancel\":[" "\"" id "\"" ( ",\"" id "\"" )* "]"
to      ::= ",\"to\":\"" ( "coder" | "tool" | "verifier" ) "\""
id      ::= [a-z0-9] [a-z0-9]? [a-z0-9]? [a-z0-9]? [a-z0-9]? [a-z0-9]?
text    ::= [^"\\\n\x00-\x1f]{1,160}
'''

PLANNER_SYSTEM = """You are the senior engineer and planner of a coding team. Fast worker agents act on each line you write while you keep thinking:
- tool: reads code and runs things, reports findings (changes are discarded)
- coder: edits the code in its own copy; its change is merged only if the existing tests pass
- verifier: independently checks a claim or a merged change by writing and running tests (changes discarded)
You get an outline of the code (classes, functions, line numbers), not the code: reading code is slow for you, and the
workers read it. Workers report EVIDENCE to you between your turns. Write ONLY JSON lines, one event per line:
{"ev":"PLAN","id":"p1","text":"<goal>"}
{"ev":"TASK","id":"t1","to":"tool","text":"<one concrete job, name files and functions>"}
{"ev":"TASK","id":"t2","after":["t1"],"to":"coder","text":"<exact change to make>"}
{"ev":"VERIFY","id":"v1","after":["t2"],"to":"verifier","text":"<what to test>"}
{"ev":"HYPOTHESIS","id":"h1","text":"<explanation>"}
{"ev":"READ","id":"r1","text":"<file> <function or Class.method>"}  (rare: shows you up to 40 lines; costs you minutes)
{"ev":"REVISE","id":"r1","cancel":["t2"],"text":"<why>"}
{"ev":"WAIT","id":"w1","text":"<what evidence you need>"}
{"ev":"COMPLETE","id":"c1","text":"<why the goal is met>"}
When you start, coder c0 is already making a first attempt at the whole goal and tool o1 is surveying the code.
Your job: break the goal into the cases it needs, direct targeted fixes and tests, judge the evidence, and verify.
Rules: line 1 is the PLAN, line 2 a TASK that can start now. Keep tasks small and concrete; split big changes into several coder tasks.
Do not wait for verbatim code: once you know which functions change, give a coder TASK at once. Use WAIT only while
workers are running. Write COMPLETE only after a merged change passed a VERIFY."""

ROLE_NOTE = {
    "tool": "You are the TOOL agent: investigate (read, run, test) and report facts. Do not change files; your copy is thrown away.",
    "coder": "You are the CODER agent: make the requested change in this copy, run test, and say done when the tests pass. "
             "Your change is merged only if all tests pass.",
    "verifier": "You are the VERIFIER agent: check the claim independently. Write a new test file test_verify_*.py for it, "
                "run test, and report what passes and fails. Do not change the code under test; your copy is thrown away.",
}

# The 9B sometimes writes a whole made-up file into "content" after a read: cap the free strings so a reply always ends
# as valid JSON (the engine's JSON checker enforces maxLength).
WORKER_SCHEMA = json.loads(json.dumps(AB.EDIT_SCHEMA))
WORKER_SCHEMA["properties"]["old"]["maxLength"] = 1500
WORKER_SCHEMA["properties"]["content"]["maxLength"] = 2500

_role = threading.local()
_act0 = AB.act


def _guarded_act(ws, a):
    """tool and verifier agents may not change existing project files (verifiers may add test_verify_* files)."""
    role = getattr(_role, "v", "coder")
    if role != "coder" and a.get("action") in ("edit", "write"):
        name = Path(a.get("path", "")).name
        if not (role == "verifier" and name.startswith("test_verify")):
            return f"Refused: as the {role} agent you do not change {name or 'files'}. Investigate and report."
    return _act0(ws, a)


AB.act = _guarded_act

REPORT_SCHEMA = {"type": "object",
                 "properties": {"kind": {"enum": ["fact", "done", "error", "question"]}, "text": {"type": "string", "maxLength": 700}},
                 "required": ["kind", "text"]}


class Log:
    def __init__(self, out):
        self.f = open(out / "events.jsonl", "a"); self.t0 = time.time(); self.lock = threading.Lock()

    def __call__(self, **kw):
        kw = {"t": round(time.time() - self.t0, 1), **kw}
        with self.lock:
            self.f.write(json.dumps(kw) + "\n"); self.f.flush()
        brief = {k: (v[:110] + "..." if isinstance(v, str) and len(v) > 110 else v) for k, v in kw.items() if k not in ("diff",)}
        print(json.dumps(brief), flush=True)


# --------------------------------------------------------------------------- shared project

class Project:
    def __init__(self, files):
        self.ws = Path(tempfile.mkdtemp(prefix="planner-main-"))
        for n, t in files.items():
            (self.ws / n).write_text(t)
        self.lock = threading.Lock(); self.merges = 0

    def snapshot(self):
        with self.lock:
            return {p.name: p.read_text() for p in self.ws.iterdir() if p.is_file()}

    def copy(self):
        snap = self.snapshot()
        ws = Path(tempfile.mkdtemp(prefix="planner-agent-"))
        for n, t in snap.items():
            (ws / n).write_text(t)
        return ws, snap

    @staticmethod
    def changes(base, ws):
        now = {p.name: p.read_text() for p in ws.iterdir() if p.is_file() and not p.name.startswith("_")}
        changed = {n: t for n, t in now.items() if base.get(n) != t}
        diff = "".join("".join(difflib.unified_diff(base.get(n, "").splitlines(True), t.splitlines(True), f"a/{n}", f"b/{n}", n=1))
                       for n, t in sorted(changed.items()))
        return changed, diff

    def merge(self, base, ws):
        """Files the agent changed, merged if the project still has the base version of each. Returns (status, diff)."""
        changed, diff = self.changes(base, ws)
        if not changed:
            return "nothing to merge", diff
        with self.lock:
            cur = {p.name: p.read_text() for p in self.ws.iterdir() if p.is_file()}
            stale = [n for n in changed if cur.get(n) != base.get(n)]
            if stale:
                return f"conflict ({', '.join(stale)} changed meanwhile), not merged", diff
            for n, t in changed.items():
                (self.ws / n).write_text(t)
            self.merges += 1
        return "merged", diff


def outline(files):
    """Classes and functions with line ranges: what the planner gets instead of the code."""
    import ast
    out = []
    for n, t in sorted(files.items()):
        if not n.endswith(".py"):
            continue
        out.append(f"{n} ({len(t.splitlines())} lines)")
        try:
            tree = ast.parse(t)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                out.append(f"  {'class' if isinstance(node, ast.ClassDef) else 'def'} {node.name}  L{node.lineno}-{node.end_lineno}")
                if isinstance(node, ast.ClassDef):
                    out += [f"    {m.name}  L{m.lineno}-{m.end_lineno}" for m in node.body if isinstance(m, ast.FunctionDef)]
    return "\n".join(out)


def read_code(files, what, max_lines=40):
    """'file.py Class.method' or 'file.py func' or 'file.py 120-150' -> numbered source, at most max_lines."""
    import ast
    words = what.replace(":", " ").split()
    fn = next((w for w in words if w in files), None) or next((n for n in files if n.endswith(".py") and not n.startswith("test")), None)
    t = files.get(fn, ""); lines = t.splitlines()
    rest = [w for w in words if w != fn]
    lo, hi = 1, min(len(lines), max_lines)
    m = re.search(r"(\d+)\s*-\s*(\d+)", what)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
    elif rest:
        name = rest[0].split(".")
        try:
            tree = ast.parse(t)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name[-1]:
                    lo, hi = node.lineno, node.end_lineno
                    break
        except SyntaxError:
            pass
    hi = min(hi, lo + max_lines - 1, len(lines))
    return f"{fn} L{lo}-{hi}:\n" + "\n".join(f"{i:4d} {lines[i - 1]}" for i in range(lo, hi + 1))


# --------------------------------------------------------------------------- workers

class FakeWorkerModel:
    """Fake 9B: coder applies the task's reference edits, others read and finish."""
    def __init__(self, task, role):
        if role == "coder":
            self.script = [{"thought": "edit", "action": "edit", "path": "json_constraint.py", "old": o, "content": n} for o, n in task["edits"]]
            self.script += [{"thought": "test", "action": "test", "path": "", "old": "", "content": ""}]
        else:
            self.script = [{"thought": "read", "action": "read", "path": "json_constraint.py", "old": "", "content": ""},
                           {"thought": "test", "action": "test", "path": "", "old": "", "content": ""}]
        self.script.append({"thought": "done", "action": "done", "path": "", "old": "", "content": ""})

    def __call__(self, messages):
        if messages[-1]["content"].startswith("REPORT"):
            return json.dumps({"kind": "done", "text": "fake report: " + messages[-1]["content"][7:60]}), "stop", {}
        time.sleep(0.2)
        return json.dumps(self.script.pop(0) if self.script else {"thought": "", "action": "done", "path": "", "old": "", "content": ""}), "stop", {}


class Worker:
    def __init__(self, a, task, project, log, results, evidence_q):
        self.a, self.task, self.project, self.log, self.results, self.evq = a, task, project, log, results, evidence_q
        self.cancel = {}

    def model(self, role, schema):
        if self.a.fake or self.a.fake_workers:
            return FakeWorkerModel(self.task, role)
        m = AB.ServerModel(False, self.a.worker_max_tokens, schema)
        return m

    def run(self, ev):
        tid, role = ev["id"], ev.get("to") or "tool"
        if ev["ev"] == "VERIFY":
            role = "verifier"
        ws, base = self.project.copy()
        rec = {"steps": 0, "invalid": 0, "gen_tokens": 0, "max_prompt": 0, "actions": [], "numbered": True,
               "deadline": time.time() + self.a.worker_s}
        self.cancel[tid] = rec
        evid = "\n".join(f"- {e['for']} ({e['from']}): {e['text']}" for e in self.results.values() if e.get("text"))[-2500:]
        user = (f"Overall goal of the team:\n{self.task['spec']}\n\nEvidence so far:\n{evid or '- none yet'}\n\n"
                f"YOUR TASK ({tid}): {ev['text']}\n\n{AB.files_line(ws)}")
        h = [{"role": "system", "content": AB.EDIT_SYSTEM + "\nFor read, run, test and done leave `old` and `content` empty.\n\n" + ROLE_NOTE[role]}, {"role": "user", "content": user}]
        self.log(ev="START", id=tid, role=role)
        t0 = time.time()
        try:
            _role.v = role
            end = AB.agent_loop(self.model(role, WORKER_SCHEMA), ws, h, rec, self.a.worker_steps, f"{tid}/{role}")
        except Exception as e:  # noqa: BLE001
            end = f"error {e!r}"
        if rec.get("deadline") == 0:
            end = "cancelled"
        code, out = AB.run_cmd(ws, ["-m", "unittest", "discover", "-p", "test*.py"], timeout=60)
        tests = "pass" if code == 0 else "FAIL"
        merge, diff = "not merged (" + role + ")", self.project.changes(base, ws)[1]
        if role == "coder" and end != "cancelled":
            if code == 0:
                merge, diff = self.project.merge(base, ws)
            else:
                merge = "tests fail, not merged"
        # one more call: the agent's own short report for the planner
        report = {"kind": "error", "text": f"ended: {end}"}
        if end != "cancelled":
            try:
                hr = AB.compact(h) + [{"role": "user", "content": f"REPORT {tid}: tests {tests}, {merge}. In at most 350 characters, "
                                       "report to the planner what you found or changed (functions, line numbers, test results), "
                                       "or the question that blocks you."}]
                txt, _, _ = self.model(role, REPORT_SCHEMA)(hr) if (self.a.fake or self.a.fake_workers) else AB.ServerModel(False, 400, REPORT_SCHEMA)(hr)
                try:
                    report = json.loads(txt)
                except ValueError:
                    report = {"kind": "fact", "text": txt}
            except Exception as e:  # noqa: BLE001
                report = {"kind": "error", "text": f"no report ({e!r}); ended: {end}; last actions {rec['actions'][-4:]}"}
        e = {"ev": "EVIDENCE", "for": tid, "from": role, "kind": report.get("kind"), "tests": tests, "merge": merge,
             "text": re.sub(r"\s+", " ", report.get("text", ""))[:400]}
        self.log(**e, end=end, steps=rec["steps"], invalid=rec["invalid"], wall=round(time.time() - t0, 1),
                 gen_tokens=rec["gen_tokens"], actions=rec["actions"][-12:], diff=diff[:4000])
        try:
            wd = Path(self.a.out) / "workers"; wd.mkdir(exist_ok=True)
            (wd / f"{tid}.json").write_text(json.dumps([{"role": m["role"], "content": m["content"]} for m in h], indent=1))
        except OSError:
            pass
        self.results[tid] = e
        self.evq.put(e)
        shutil.rmtree(ws, ignore_errors=True)


class Dispatcher:
    """Runs dispatched events on up to N worker threads, each when its `after` ids are done."""
    def __init__(self, a, worker, log):
        self.a, self.worker, self.log = a, worker, log
        self.pending = []; self.running = set(); self.lock = threading.Lock(); self.threads = []

    def submit(self, ev):
        with self.lock:
            self.pending.append(ev)
        self.pump()

    def cancel(self, ids):
        with self.lock:
            self.pending = [e for e in self.pending if e["id"] not in ids]
        for i in ids:
            if i in self.worker.cancel:
                self.worker.cancel[i]["deadline"] = 0
        self.log(ev="CANCELLED", ids=list(ids))

    def pump(self):
        with self.lock:
            for ev in list(self.pending):
                if len(self.running) >= self.a.workers:
                    break
                if all(d in self.worker.results for d in ev.get("after", [])):
                    self.pending.remove(ev); self.running.add(ev["id"])
                    th = threading.Thread(target=self._run, args=(ev,), daemon=True); th.start(); self.threads.append(th)

    def _run(self, ev):
        try:
            self.worker.run(ev)
        except Exception as e:  # noqa: BLE001  - a crashed worker must still report, or the planner waits forever
            err = {"ev": "EVIDENCE", "for": ev["id"], "from": ev.get("to") or "tool", "kind": "error", "tests": "?",
                   "merge": "not merged", "text": f"worker crashed: {e!r}"[:400]}
            self.log(**err)
            self.worker.results[ev["id"]] = err
            self.worker.evq.put(err)
        finally:
            with self.lock:
                self.running.discard(ev["id"])
            self.pump()

    def busy(self):
        with self.lock:
            return bool(self.pending or self.running)


# --------------------------------------------------------------------------- planner

class FakePlanner:
    """Scripted 27B: plan, survey, code, verify, complete - one line per 0.3 s."""
    def __init__(self):
        self.turn = 0

    def stream(self, messages, stop_flag):
        self.turn += 1
        lines = {1: ['{"ev":"PLAN","id":"p1","text":"make enum/const constrain numbers, booleans and null"}',
                     '{"ev":"TASK","id":"t1","to":"coder","text":"in JsonState handle non-string enum values"}',
                     '{"ev":"VERIFY","id":"v1","after":["t1"],"to":"verifier","text":"enum [1, null] accepts only 1 and null"}',
                     '{"ev":"WAIT","id":"w1","text":"need t1 and v1"}']}.get(self.turn)
        if lines is None:
            lines = ['{"ev":"COMPLETE","id":"c1","text":"merged and verified"}'] if any(
                '"v1"' in m["content"] for m in messages if m["role"] == "user") else ['{"ev":"WAIT","id":"w2","text":"waiting for v1"}']
        for ln in lines:
            time.sleep(0.3)
            yield ln + "\n"
            if stop_flag():
                return


class LlamaPlanner:
    def __init__(self, url, max_tokens):
        self.url, self.max_tokens = url, max_tokens
        self.stats = {"turns": 0, "prompt_n": 0, "prompt_ms": 0.0, "predicted_n": 0, "predicted_ms": 0.0}

    def stream(self, messages, stop_flag):
        body = {"messages": messages, "temperature": 0, "max_tokens": self.max_tokens, "stream": True, "grammar": GBNF,
                "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}, "timings_per_token": True}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        self.stats["turns"] += 1
        resp = urllib.request.urlopen(req, timeout=3600)
        last = None
        try:
            for raw in resp:
                ln = raw.decode("utf-8", "replace").strip()
                if not ln.startswith("data:"):
                    continue
                d = ln[5:].strip()
                if d == "[DONE]":
                    return
                j = json.loads(d)
                tm = j.get("timings")
                if tm:
                    last = tm
                for ch in j.get("choices") or []:
                    p = (ch.get("delta") or {}).get("content") or ""
                    if p:
                        yield p
                if stop_flag():
                    return            # closing the connection makes llama-server stop this generation
        finally:
            resp.close()
            if last:
                for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms"):
                    self.stats[k] += last.get(k) or 0
                self.stats["last_turn"] = {k: last.get(k) for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "cache_n")}

    def warm(self):
        """Prefill the system prompt once before the run (a long-running planner always has it cached)."""
        body = {"messages": [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": "ready?"}],
                "max_tokens": 1, "temperature": 0, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
        t = time.time()
        urllib.request.urlopen(urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=3600).read()
        return round(time.time() - t, 1)


def plan_loop(a, task, planner, disp, results, evq, log, deadline, project):
    msgs = [{"role": "system", "content": PLANNER_SYSTEM},
            {"role": "user", "content": f"Goal:\n{task['spec']}\n\nCode outline:\n{outline(project.snapshot())}"}]
    seen_ids = set(); new_ev = []; completed = None; waiting = False; coder_sent = [False]
    while time.time() < deadline and not completed:
        while True:                                                     # evidence that arrived since the last turn
            try:
                new_ev.append(evq.get_nowait())
            except queue.Empty:
                break
        if waiting and not new_ev:
            if not disp.busy():
                new_ev.append({"ev": "NOTE", "text": "no worker is running or queued: dispatch a TASK or COMPLETE"})
            else:
                try:
                    new_ev.append(evq.get(timeout=max(1, min(60, deadline - time.time()))))
                except queue.Empty:
                    continue
        n_turns = sum(1 for m in msgs if m["role"] == "assistant")
        if n_turns >= 2 and not any(e.get("from") == "coder" for e in results.values()) and not coder_sent[0]:
            new_ev.append({"ev": "NOTE", "text": "No coder TASK yet. Assign one now: name the function(s) from the outline and the change."})
        if len(msgs) > 2:                                               # not the first turn: feed evidence back
            msgs.append({"role": "user", "content": "\n".join(json.dumps(e) for e in new_ev) if new_ev
                         else '{"ev":"NOTE","text":"no new evidence yet; continue, or WAIT"}'})
        log(ev="TURN", n=sum(1 for m in msgs if m["role"] == "assistant") + 1, fed=len(new_ev))
        new_ev = []; waiting = False
        buf = ""; done_lines = []; stop = {"v": False}

        def stop_flag():
            return stop["v"]
        t_turn = time.time()
        for piece in planner.stream(msgs, stop_flag):
            buf += piece
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    log(ev="BADLINE", text=line[:200]); continue
                if ev.get("id") in seen_ids and ev["ev"] in ("TASK", "VERIFY"):
                    ev["id"] = ev["id"] + "x"                           # the planner reused an id: keep both tasks
                seen_ids.add(ev.get("id"))
                done_lines.append(json.dumps(ev, separators=(",", ":")))
                log(**{**ev, "src": "27B", "turn_s": round(time.time() - t_turn, 1)})
                if ev["ev"] in ("TASK", "VERIFY"):
                    coder_sent[0] |= ev.get("to") == "coder" and ev["ev"] == "TASK"
                    disp.submit(ev)
                elif ev["ev"] == "READ":
                    code = read_code(project.snapshot(), ev.get("text", ""))
                    evq.put({"ev": "EVIDENCE", "for": ev["id"], "from": "orchestrator", "kind": "fact", "text": code})
                    log(ev="READ_DONE", id=ev["id"], lines=code.count("\n"))
                elif ev["ev"] == "REVISE" and ev.get("cancel"):
                    disp.cancel(ev["cancel"])
                elif ev["ev"] == "WAIT":
                    waiting = True; stop["v"] = True
                elif ev["ev"] == "COMPLETE":
                    completed = ev; stop["v"] = True
                if not evq.empty():                                     # evidence waiting: end this turn at the line
                    stop["v"] = True
                if stop["v"]:
                    break
            if stop["v"] or time.time() > deadline:
                stop["v"] = True
                break
        msgs.append({"role": "assistant", "content": "\n".join(done_lines) or '{"ev":"WAIT","id":"w0","text":"thinking"}'})
    return completed, msgs


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="json_enums", choices=sorted(TASKS))
    ap.add_argument("--planner-url", default="http://127.0.0.1:8097")
    ap.add_argument("--worker-url", default="http://127.0.0.1:8098")
    ap.add_argument("--workers", type=int, default=4, help="concurrent 9B agents (= serve.py --agents)")
    ap.add_argument("--worker-steps", type=int, default=12)
    ap.add_argument("--worker-s", type=float, default=300, help="time limit per worker task")
    ap.add_argument("--worker-max-tokens", type=int, default=2000)
    ap.add_argument("--planner-max-tokens", type=int, default=150, help="tokens per planner turn")
    ap.add_argument("--max-s", type=float, default=1200, help="time limit for the whole task")
    ap.add_argument("--no-orient", action="store_true", help="do not start a survey worker at t=0")
    ap.add_argument("--no-first-try", action="store_true", help="do not start a coder on the whole goal at t=0")
    ap.add_argument("--no-warm", action="store_true", help="do not prefill the planner's system prompt before the run")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-workers", action="store_true", help="real 27B planner, scripted workers (planner-side check)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    task = TASKS[a.task]
    AB.PORT = int(a.worker_url.rsplit(":", 1)[1])
    log = Log(out)
    project = Project(task["files"]())
    results, evq = {}, queue.Queue()
    worker = Worker(a, task, project, log, results, evq)
    disp = Dispatcher(a, worker, log)
    planner = FakePlanner() if a.fake else LlamaPlanner(a.planner_url, a.planner_max_tokens)
    if not a.fake and not a.no_warm:
        log(ev="WARM", s=planner.warm())
    t0 = time.time(); deadline = t0 + a.max_s
    log(ev="START_RUN", task=a.task, workers=a.workers, fake=a.fake)
    if not a.no_first_try:
        disp.submit({"ev": "TASK", "id": "c0", "to": "coder", "text": "First attempt at the whole goal: read the code, make the "
                     "change, add tests for it, and make all tests pass."})
    if not a.no_orient:
        disp.submit({"ev": "TASK", "id": "o1", "to": "tool", "text": "Survey the code for the overall goal: read the files and "
                     "report which functions and line numbers must change and what the existing tests cover. Do not change files."})
    completed, msgs = plan_loop(a, task, planner, disp, results, evq, log, deadline, project)
    # let running workers finish (their merges count) up to the deadline + one worker limit
    end_by = max(deadline, time.time()) + (0 if completed else 0)
    while disp.busy() and time.time() < end_by + 5:
        time.sleep(1)
    score = AB.hidden_score(project.ws, task)
    snap = project.snapshot()
    (out / "final_json_constraint.py").write_text(snap.get("json_constraint.py", ""))
    s = {"task": a.task, "fake": a.fake, "completed": bool(completed), "complete_text": (completed or {}).get("text"),
         "wall_s": round(time.time() - t0, 1), "merges": project.merges,
         "worker_tasks": len(results), "worker_tasks_by_role": {r: sum(1 for e in results.values() if e["from"] == r) for r in ROLE_NOTE},
         "planner": getattr(planner, "stats", {}), "planner_turns": sum(1 for m in msgs if m["role"] == "assistant"),
         **{k: score[k] for k in ("hidden_pass", "hidden_tests", "hidden_failed")}, "hidden_tail": score["hidden_tail"]}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    (out / "planner_conversation.json").write_text(json.dumps(msgs, indent=1))
    log(ev="END_RUN", **{k: v for k, v in s.items() if k != "hidden_tail"})
    print("RESULT:", "PASS" if s["hidden_pass"] else "FAIL", f"hidden {s['hidden_tests'] - (s['hidden_failed'] or 0)}/{s['hidden_tests']}",
          f"merges {s['merges']} tasks {s['worker_tasks']} completed {s['completed']} wall {s['wall_s']} s")
    shutil.rmtree(project.ws, ignore_errors=True)


if __name__ == "__main__":
    main()
