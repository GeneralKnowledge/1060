"""Diagnostics (RW1): what happened, what broke, and how much work was done twice.

Everything is derived from records that already exist: the Workbench journal (model_call, tool_call, attempts,
evaluations, diagnoses, task ends), the corpus's retrieval and ingestion logs, the claims files and the resource
sampler. Nothing here asks a model; a fault class is read off runtime evidence, never off the model's opinion.

Fault classes (one per failed attempt or failed task, first match wins):
    runtime_or_hardware   the attempt was cut off by an engine/HTTP error, a crash or a restart (infrastructure)
    context_exhaustion    a model call in the attempt stopped at its length limit
    tool_failure          a tool call in the attempt ended in error / timeout / outcome_unknown
    verification_failure  a required objective check could not run (no sandbox) or errored
    retrieval_failure     a research attempt whose claims cite nothing that checks out, or whose searches all missed
    model_failure         a valid reply that failed its checks or review, with none of the above
The Workbench's own diagnosis (too_large, wrong_approach, boundary, ...) says what the solver did next; the fault
class says what broke.

Work done twice: identical model requests (same prompt hash), identical tool operations (same tool + argument
hash), repeated searches (same normalised query in a run), subtasks with the same normalised title in a run, and
re-ingestion of unchanged files. Reported as counts and as tokens / milliseconds, with their share of the total.
"""
from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import threading
import time
from collections import Counter, defaultdict

import claims as C
from journal import norm_approach

FAULTS = ("runtime_or_hardware", "context_exhaustion", "tool_failure", "verification_failure", "retrieval_failure",
          "model_failure")
TOOL_FAIL = ("error", "timeout", "outcome_unknown")


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    f = int(k)
    return round(xs[f] + (xs[min(f + 1, len(xs) - 1)] - xs[f]) * (k - f), 1)


def _windows(evs):
    """(task_id, attempt n) -> the events of that attempt, by journal order."""
    cur, out = {}, defaultdict(list)
    for e in evs:
        t = e.get("task_id")
        if not t:
            continue
        if e["type"] == "attempt_started":
            cur[t] = e["data"]["attempt"]
        if t in cur:
            out[(t, cur[t])].append(e)
    return out


def classify(win, task, attempt_row):
    """Fault class of one failed attempt (attempt_row from the attempts table, win: its events)."""
    types = [e["type"] for e in win]
    if attempt_row.get("aborted") or (task.get("reason_kind") == "infrastructure"):
        return "runtime_or_hardware"
    if any(e["type"] == "model_call" and e["data"].get("finish_reason") == "length" for e in win):
        return "context_exhaustion"
    if any(e["type"] == "tool_call" and e["data"]["status"] in TOOL_FAIL for e in win):
        return "tool_failure"
    for e in win:
        if e["type"] == "evaluation":
            for c in e["data"]["checks"]:
                ev = c.get("evidence") or {}
                if c.get("kind") in ("test", "command", "assert") and (ev.get("runner") == "none"
                                                                       or "checker error" in c.get("detail", "")):
                    return "verification_failure"
            for c in e["data"]["checks"]:
                if c.get("kind") == "assert" and "cites-sources" in c.get("name", "") and not c["passed"]:
                    return "retrieval_failure"
    searches = [e for e in win if e["type"] == "tool_call" and e["data"]["tool"] == "doc_search"]
    if searches and all(e["data"]["status"] != "ok" for e in searches):
        return "retrieval_failure"
    if "evaluation" in types or "attempt_finished" in types:
        return "model_failure"
    return "runtime_or_hardware"


def run_diag(project, run_id):
    wb = project.wb
    evs = wb.events(run_id, limit=1_000_000)
    tasks = {t["task_id"]: t for t in wb.tasks(run_id)}
    mc = [e for e in evs if e["type"] == "model_call"]
    tc = [e for e in evs if e["type"] == "tool_call"]
    d = {"run_id": run_id, "goal": wb.run(run_id)["goal"][:200], "outcome": wb.run(run_id)["state"]}

    # ---- model calls: speed per workload, latency, truncation
    by_w = defaultdict(lambda: {"calls": 0, "tokens_in": 0, "tokens_out": 0, "ms": 0, "length_stops": 0})
    for e in mc:
        x = by_w[e["data"].get("workload") or "workbench"]
        x["calls"] += 1
        x["tokens_in"] += e["data"]["tokens_in"]
        x["tokens_out"] += e["data"]["tokens_out"]
        x["ms"] += e["data"].get("ms") or 0
        x["length_stops"] += e["data"].get("finish_reason") == "length"
    for x in by_w.values():
        x["gen_tok_s"] = round(x["tokens_out"] / (x["ms"] / 1000), 1) if x["ms"] else None
    lat = [e["data"].get("ms") for e in mc if e["data"].get("ms") is not None]
    d["model"] = {"calls": len(mc), "by_workload": dict(by_w), "latency_ms_p50": pct(lat, 50),
                  "latency_ms_p95": pct(lat, 95),
                  "by_role": dict(Counter(e["data"].get("role") or "?" for e in mc))}

    # ---- tools
    tl = [e["data"].get("ms") for e in tc if e["data"].get("ms") is not None]
    d["tools"] = {"calls": len(tc), "by_tool": dict(Counter(e["data"]["tool"] for e in tc)),
                  "by_status": dict(Counter(e["data"]["status"] for e in tc)),
                  "latency_ms_p50": pct(tl, 50), "latency_ms_p95": pct(tl, 95)}

    # ---- tasks: completion, verification, durations
    dur = [(t["ended_at_ms"] - t["started_at_ms"]) / 1000 for t in tasks.values()
           if t["ended_at_ms"] and t["started_at_ms"]]
    st = Counter(t["state"] for t in tasks.values())
    done = [t for t in tasks.values() if t["state"] == "done"]
    d["tasks"] = {"total": len(tasks), "by_state": dict(st), "done_rate": round(len(done) / len(tasks), 3) if tasks else 0,
                  "verified_rate": round(sum(t["level"] == "verified" for t in done) / len(tasks), 3) if tasks else 0,
                  "levels": dict(Counter(t["level"] for t in done)), "duration_s_p50": pct(dur, 50),
                  "duration_s_p95": pct(dur, 95),
                  "tokens_per_done_task": round(sum(t["tokens"] for t in tasks.values()) / len(done)) if done else None}

    # ---- faults
    win = _windows(evs)
    faults, fault_list = Counter(), []
    for t in tasks.values():
        for a in wb.attempts(t["task_id"]):
            if not (a["passed"] == 0 or a["claim"] == "unsolved" or a["aborted"]):
                continue   # passed, or still open
            if a["aborted"] and t["state"] == "cancelled" and t.get("reason_kind") != "infrastructure":
                faults["cancelled_by_run"] += 1   # stopped because the run ended elsewhere: not a fault of its own
                continue
            f = classify(win.get((t["task_id"], a["n"]), []), t if a["aborted"] else {}, a)
            faults[f] += 1
            fault_list.append({"task": t["title"][:80], "attempt": a["n"], "fault": f,
                               "diagnosis": a["diagnosis"], "explanation": (a["explanation"] or "")[:160]})
    d["faults"] = {"by_class": {k: faults.get(k, 0) for k in FAULTS}, "attempts": fault_list[:50],
                   "cancelled_by_run": faults.get("cancelled_by_run", 0)}
    disagree = 0
    for e in evs:
        if e["type"] == "evaluation":
            obj = [c["passed"] for c in e["data"]["checks"] if c.get("kind") in ("test", "command", "assert")]
            rev = [c["passed"] for c in e["data"]["checks"] if c.get("kind") not in ("test", "command", "assert")]
            if obj and rev and all(obj) != all(rev):
                disagree += 1
    d["disagreements"] = {"evaluations": sum(e["type"] == "evaluation" for e in evs),
                          "checks_vs_review": disagree}

    # ---- work done twice
    tok_total = sum(e["data"]["tokens_in"] + e["data"]["tokens_out"] for e in mc) or 1
    seen, rep_calls, rep_tokens = set(), 0, 0
    for e in mc:
        h = e["data"].get("prompt_sha256")
        if not h:
            continue
        if h in seen:
            rep_calls += 1
            rep_tokens += e["data"]["tokens_in"] + e["data"]["tokens_out"]
        seen.add(h)
    seen, rep_ops, rep_ms = set(), 0, 0
    tool_ms_total = sum(e["data"].get("ms") or 0 for e in tc) or 1
    for e in tc:
        k = (e["data"]["tool"], e["data"].get("args_sha256"))
        if k[1] and k in seen:
            rep_ops += 1
            rep_ms += e["data"].get("ms") or 0
        seen.add(k)
    rq = project.corpus.retrievals(run_id)
    nq = Counter(r["norm"] for r in rq)
    titles = Counter(norm_approach(t["title"]) for t in tasks.values() if t["depth"] > 0)
    d["repeats"] = {"model_calls": rep_calls, "model_tokens": rep_tokens,
                    "model_token_share": round(rep_tokens / tok_total, 3),
                    "tool_ops": rep_ops, "tool_ms": rep_ms, "tool_ms_share": round(rep_ms / tool_ms_total, 3),
                    "searches": sum(n - 1 for n in nq.values() if n > 1), "searches_total": len(rq),
                    "same_subtask_titles": sum(n - 1 for n in titles.values() if n > 1)}

    # ---- retrieval usefulness: of the chunks searches returned, how many were read, and how many cited (checked)
    returned = {c for r in rq for c in json.loads(r["results"])}
    read = {r["chunk_id"] for r in project.corpus.reads(run_id)}
    cited = set()
    for a in wb.artifacts(run_id, latest=False):
        if a["path"].startswith("claims/"):
            try:
                data = C.load(wb.read_artifact(run_id, a["path"]).decode("utf-8", "replace")) or []
            except OSError:
                continue
            res, _ = C.check(project.corpus, data)
            cited |= {r["chunk"] for r in res if any(x.startswith("source") for x in r["evidence"])}
    d["retrieval"] = {"chunks_returned": len(returned), "read": len(read & returned) if returned else len(read),
                      "cited_checked": len(cited), "useful_share": round(len(cited & returned) / len(returned), 3)
                      if returned else None}
    return d


def project_diag(project):
    runs = [r["run_id"] for r in project.wb.runs()]
    out = {"project": project.name, "runs": [run_diag(project, r) for r in runs]}
    ing = project.corpus.ingest_log()
    out["ingest"] = {"files": len(ing), "unchanged_repeats": sum(i["outcome"] == "unchanged" for i in ing)}
    return out


def text(d):
    """A short human summary of one run's diagnostics."""
    m, t, r, f = d["model"], d["tasks"], d["repeats"], d["faults"]["by_class"]
    w = ", ".join(f"{k} {v['gen_tok_s']} tok/s ({v['calls']} calls)" for k, v in m["by_workload"].items())
    return "\n".join([
        f"run {d['run_id']}: {d['outcome']} · {d['goal'][:100]}",
        f"  tasks {t['total']} {t['by_state']} · done {t['done_rate']:.0%} · verified {t['verified_rate']:.0%} · "
        f"task p50/p95 {t['duration_s_p50']}/{t['duration_s_p95']} s · tokens/done task {t['tokens_per_done_task']}",
        f"  model {m['calls']} calls · {w} · call p50/p95 {m['latency_ms_p50']}/{m['latency_ms_p95']} ms",
        f"  tools {d['tools']['calls']} calls {d['tools']['by_status']} · p50/p95 {d['tools']['latency_ms_p50']}/"
        f"{d['tools']['latency_ms_p95']} ms",
        f"  faults {', '.join(f'{k} {v}' for k, v in f.items() if v) or 'none'} · checks vs review disagree "
        f"{d['disagreements']['checks_vs_review']}/{d['disagreements']['evaluations']}",
        f"  done twice: {r['model_calls']} model calls ({r['model_token_share']:.1%} of tokens), {r['tool_ops']} tool "
        f"ops, {r['searches']}/{r['searches_total']} searches, {r['same_subtask_titles']} same-title subtasks",
        f"  retrieval: {d['retrieval']['chunks_returned']} chunks returned, {d['retrieval']['read']} read, "
        f"{d['retrieval']['cited_checked']} cited and checked (useful share {d['retrieval']['useful_share']})"])


# ---------------------------------------------------------------------------------------------- resources
class Sampler:
    """Every interval_s: GPU (nvidia-smi, when present), RAM, CPU temperature and load, into a CSV. Started by the
    dispatcher; a missing tool just leaves its columns empty."""

    COLS = ("t", "gpu_mem_used_mb", "gpu_temp_c", "gpu_power_w", "gpu_util", "gpu_sm_clock", "ram_used_mb",
            "ram_avail_mb", "cpu_temp_c", "load1")

    def __init__(self, path, interval_s=5.0):
        self.path, self.interval = path, interval_s
        self._stop = threading.Event()
        self.th = None

    def sample(self):
        row = {"t": round(time.time(), 1)}
        if shutil.which("nvidia-smi"):
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,power.draw,utilization.gpu,"
                                    "clocks.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                   timeout=10)
                v = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
                row.update(zip(self.COLS[1:6], v))
            except (subprocess.SubprocessError, IndexError, OSError):
                pass
        try:
            mi = {ln.split(":")[0]: int(ln.split()[1]) for ln in open("/proc/meminfo") if ln.split()[1].isdigit()}
            row["ram_used_mb"] = (mi["MemTotal"] - mi["MemAvailable"]) // 1024
            row["ram_avail_mb"] = mi["MemAvailable"] // 1024
        except (OSError, KeyError, ValueError):
            pass
        temps = []
        for z in sorted(os.listdir("/sys/class/thermal")) if os.path.isdir("/sys/class/thermal") else []:
            try:
                temps.append(int(open(f"/sys/class/thermal/{z}/temp").read()) / 1000)
            except (OSError, ValueError):
                pass
        if temps:
            row["cpu_temp_c"] = max(temps)
        try:
            row["load1"] = os.getloadavg()[0]
        except OSError:
            pass
        return row

    def _loop(self):
        new = not os.path.exists(self.path)
        with open(self.path, "a") as f:
            if new:
                f.write(",".join(self.COLS) + "\n")
            while not self._stop.is_set():
                r = self.sample()
                f.write(",".join(str(r.get(c, "")) for c in self.COLS) + "\n")
                f.flush()
                self._stop.wait(self.interval)

    def start(self):
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        return self

    def stop(self):
        self._stop.set()


def resources(path, since=None):
    """Summary of the sampler CSV: peaks and means per column (since: unix time)."""
    if not os.path.exists(path):
        return {}
    rows = []
    with open(path) as f:
        head = f.readline().strip().split(",")
        for ln in f:
            v = dict(zip(head, ln.strip().split(",")))
            if since and float(v.get("t") or 0) < since:
                continue
            rows.append(v)
    out = {"samples": len(rows)}
    for c in head[1:]:
        xs = []
        for r in rows:
            try:
                xs.append(float(r.get(c, "")))
            except ValueError:
                pass
        if xs:
            out[c] = {"max": max(xs), "mean": round(statistics.mean(xs), 1)}
    return out

