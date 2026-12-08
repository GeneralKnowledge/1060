#!/usr/bin/env python3
"""Step 1 of the 27B-planner / 9B-workers system: feasibility probes (thread "Build a 27B planner with 9B worker agents").

Subcommands (all write one JSON line per result to --out):
  mon      sample memory every second until killed: MemAvailable, swap, major faults (system), and per process
           (by name) RssAnon / RssFile / VmHWM / own major faults. Guard: if MemAvailable stays under --guard-mib
           for 5 s, SIGTERM the processes named in --guard-kill (the 27B server) so the laptop never thrashes.
  plan     stream one 27B planner request (OpenAI API). Records TTFT, decode tok/s, inter-token gaps, and when each
           complete protocol event line arrived (the thing the 9B side would act on). --grammar constrains the
           output to JSON-lines events (llama.cpp GBNF), so every line parses.
  load     N concurrent 9B streams, repeated until --seconds pass: aggregate and per-stream tok/s.
  summary  read the JSON lines and print the feasibility table.
"""
import argparse, json, os, signal, statistics, sys, threading, time, urllib.request

EVENTS = ("PLAN", "HYPOTHESIS", "TASK", "TOOL_REQUEST", "REVISE", "VERIFY", "COMPLETE")
ROLES = ("orchestrator", "coder", "tool", "verifier")

# Grammar for planner output: one JSON object per line. Free text is limited to safe characters so a line always
# parses; ids are short. This is the format proposed in PROTOCOL.md for events the 27B emits.
GBNF = r'''
root   ::= event+
event  ::= "{\"ev\":\"" evtype "\",\"id\":\"" id "\"" deps? to? ",\"text\":\"" text "\"}\n"
evtype ::= "PLAN" | "HYPOTHESIS" | "TASK" | "TOOL_REQUEST" | "REVISE" | "VERIFY" | "COMPLETE"
deps   ::= ",\"after\":[" ( "\"" id "\"" ( ",\"" id "\"" )* )? "]"
to     ::= ",\"to\":\"" ( "orchestrator" | "coder" | "tool" | "verifier" ) "\""
id     ::= [a-z0-9] [a-z0-9]? [a-z0-9]? [a-z0-9]? [a-z0-9]? [a-z0-9]?
text   ::= [^"\\\n\x00-\x1f]{1,120}
'''

SYSTEM = (
    "You are the planner of a two-tier coding system. Fast worker agents (coder, tool, verifier, coordinated by an "
    "orchestrator) start work on each line you emit while you keep thinking, so emit small actionable events early "
    "and refine later. Output ONLY JSON lines, one event per line, no prose, no code fences:\n"
    '{"ev":"PLAN","id":"p1","text":"<goal>"}\n'
    '{"ev":"HYPOTHESIS","id":"h1","text":"<explanation to investigate>"}\n'
    '{"ev":"TASK","id":"t1","to":"tool","text":"<one concrete action>"}\n'
    '{"ev":"TASK","id":"t2","after":["t1"],"to":"coder","text":"<edit to make>"}\n'
    '{"ev":"VERIFY","id":"v1","after":["t2"],"to":"verifier","text":"<test that proves it>"}\n'
    '{"ev":"COMPLETE","id":"c1","text":"<done when>"}\n'
    "Event types: PLAN, HYPOTHESIS, TASK, TOOL_REQUEST, REVISE, VERIFY, COMPLETE. Roles: orchestrator, coder, tool, verifier. "
    "Line 1 is the PLAN. Line 2 MUST be a TASK a worker can start right now. Keep every text under 120 characters. "
    "Then more TASKs, hypotheses and dependent tasks."
)

TASK = (
    "Repository: a Python OpenAI-compatible server (serve.py, about 1500 lines) for a local LLM engine. It supports "
    "response_format json_schema through a token-level constraint state machine (classes JsonState and Constraint, "
    "about 275 lines). Bug report: a request whose schema contains {\"enum\": [\"auto\", null]} crashes the server with "
    "AttributeError: 'NoneType' object has no attribute 'startswith'. Also, enums of numbers or booleans are not "
    "constrained at all. Plan the investigation, the fix and the verification. Tests are run with "
    "`python3 serve_selftest/run.py`."
)


def rd(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def meminfo():
    m = {}
    for ln in rd("/proc/meminfo").splitlines():
        k, v = ln.split(":", 1)
        m[k] = int(v.split()[0]) // 1024
    return m


def vmstat(key):
    for ln in rd("/proc/vmstat").splitlines():
        if ln.startswith(key + " "):
            return int(ln.split()[1])
    return 0


def procs(names):
    out = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        comm = rd(f"/proc/{pid}/comm").strip()
        if comm not in names:
            continue
        st = {}
        for ln in rd(f"/proc/{pid}/status").splitlines():
            if ln.startswith(("RssAnon", "RssFile", "VmHWM", "VmRSS")):
                k, v = ln.split(":", 1)
                st[k] = int(v.split()[0]) // 1024
        stat = rd(f"/proc/{pid}/stat")
        try:
            f = stat.rsplit(")", 1)[1].split()
            st["majflt"] = int(f[9])
            st["cpu_s"] = (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
        except (IndexError, ValueError):
            pass
        st["pid"] = int(pid)
        out[comm] = st
    return out


def cmd_mon(a):
    names = set(a.procs.split(","))
    low_since = None
    with open(a.out, "a") as f:
        while True:
            m = meminfo()
            row = {"kind": "mon", "t": round(time.time(), 1), "phase": rd(a.phase_file).strip() if a.phase_file else "",
                   "avail": m.get("MemAvailable", 0), "cached": m.get("Cached", 0),
                   "swap": m.get("SwapTotal", 0) - m.get("SwapFree", 0), "pgmajfault": vmstat("pgmajfault"),
                   "procs": procs(names)}
            if row["avail"] < a.guard_mib:
                low_since = low_since or time.time()
                if time.time() - low_since >= 5:
                    for n, p in row["procs"].items():
                        if n in a.guard_kill.split(","):
                            try:
                                os.kill(p["pid"], signal.SIGTERM)
                            except OSError:
                                pass
                    row["guard"] = f"MemAvailable < {a.guard_mib} MiB for 5 s: killed {a.guard_kill}"
                    low_since = None
            else:
                low_since = None
            f.write(json.dumps(row) + "\n"); f.flush()
            time.sleep(1)


def post(url, body, timeout=1800):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def stream(url, messages, gen, extra=None, on_piece=None):
    b = {"model": "x", "messages": messages, "temperature": 0, "max_tokens": gen, "stream": True,
         "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
    b.update(extra or {})
    t0 = time.time(); times = []; text = []; usage = None; timings = None
    with post(url, b) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            d = ln[5:].strip()
            if d == "[DONE]":
                break
            j = json.loads(d)
            usage = j.get("usage") or usage
            timings = j.get("timings") or timings
            for ch in j.get("choices") or []:
                p = (ch.get("delta") or {}).get("content") or ""
                if p:
                    times.append(time.time() - t0); text.append(p)
                    if on_piece:
                        on_piece(times[-1], "".join(text))
    return t0, times, "".join(text), usage, timings


def relay_task(url, ev, t_plan0, out, lock, gen):
    """Hand one TASK/VERIFY event to a 9B worker the moment its line is complete (the simplest receiver)."""
    r = {"id": ev.get("id"), "to": ev.get("to"), "sent": round(time.time() - t_plan0, 2)}
    try:
        msg = (f"You are the {ev.get('to') or 'coder'} agent. The planner assigned you this task: {ev['text']}\n"
               "Reply with what you would do first and what evidence you would return, in under 120 words.")
        _, times, text, usage, _ = stream(url, [{"role": "user", "content": msg}], gen)
        r.update(first=round(r["sent"] + times[0], 2) if times else None, done=round(time.time() - t_plan0, 2),
                 tokens=(usage or {}).get("completion_tokens") or len(times), reply=text[:300])
    except Exception as e:  # noqa: BLE001
        r["error"] = repr(e)
    with lock:
        out.append(r)


def cmd_plan(a):
    events = []
    seen = [0]
    relays = []; rlock = threading.Lock(); rthreads = []; t_plan0 = time.time()

    def on_piece(t, txt):
        lines = txt.split("\n")
        for ln in lines[seen[0]:-1]:            # complete lines only
            ok, ev = False, None
            try:
                j = json.loads(ln)
                ok = isinstance(j, dict) and j.get("ev") in EVENTS and isinstance(j.get("text"), str)
                ev = j.get("ev")
            except ValueError:
                pass
            if ln.strip():
                events.append({"t": round(t, 2), "ok": ok, "ev": ev})
            if ok and a.relay_url and ev in ("TASK", "VERIFY", "TOOL_REQUEST"):
                th = threading.Thread(target=relay_task, args=(a.relay_url, j, t_plan0, relays, rlock, a.relay_gen))
                th.start(); rthreads.append(th)
        seen[0] = len(lines) - 1

    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
    extra = {"grammar": GBNF} if a.grammar else {}
    row = {"kind": "plan", "label": a.label, "grammar": a.grammar, "ok": False}
    try:
        t0, times, text, usage, timings = stream(a.url, msgs, a.gen, extra, on_piece)
        on_piece(times[-1] if times else 0, text + "\n")
        t_end27 = times[-1] if times else 0
        for th in rthreads:
            th.join(timeout=600)
        if a.relay_url:
            row.update(relays=relays, relayed=len(relays),
                       relay_done_before_27b_end=sum(1 for r in relays if r.get("done") and r["done"] <= t_end27))
        n = (usage or {}).get("completion_tokens") or len(times)
        gaps = [y - x for x, y in zip(times, times[1:])]
        row.update(ok=bool(times), ttft=round(times[0], 2) if times else None, tokens=n, pieces=len(times),
                   wall=round(times[-1], 1) if times else None,
                   decode=round((n - 1) / (times[-1] - times[0]), 2) if len(times) > 1 and times[-1] > times[0] else None,
                   gap_p50=round(statistics.median(gaps), 3) if gaps else None,
                   gap_p95=round(sorted(gaps)[int(0.95 * (len(gaps) - 1))], 3) if gaps else None,
                   gap_max=round(max(gaps), 2) if gaps else None,
                   prompt_tokens=(usage or {}).get("prompt_tokens"),
                   server_pp=(timings or {}).get("prompt_per_second"), server_tg=(timings or {}).get("predicted_per_second"),
                   events=len(events), events_ok=sum(e["ok"] for e in events),
                   first_event_s=events[0]["t"] if events else None,
                   first_task_s=next((e["t"] for e in events if e["ev"] == "TASK"), None),
                   event_times=[e["t"] for e in events][:40], text=text)
    except Exception as e:  # noqa: BLE001
        row["error"] = repr(e)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    show = {k: v for k, v in row.items() if k not in ("text", "event_times", "relays")}
    print("PLAN", json.dumps(show))
    if row.get("text"):
        print("---- 27B output (first 1200 chars) ----\n" + row["text"][:1200] + "\n----")
    for r in row.get("relays") or []:
        print(f"RELAY {r.get('id')} to={r.get('to')} sent {r.get('sent')} s, 9B first token {r.get('first')} s, done {r.get('done')} s, "
              f"{r.get('tokens')} tok {r.get('error', '')}: {(r.get('reply') or '')[:160]!r}")


NINE_PROMPTS = [
    "Read this function and list three edge cases a unit test should cover: def clamp(x, lo, hi): return max(lo, min(x, hi))",
    "Write a Python function that parses 'key=value' lines into a dict, ignoring blank lines and # comments.",
    "A test fails with KeyError: 'st' inside JsonState.step. List the likely causes, most likely first.",
    "Write pytest tests for a function is_valid_enum(value, allowed) that must accept None when None is in allowed.",
]


def cmd_load(a):
    end = time.time() + a.seconds
    res = []; lock = threading.Lock()

    def worker(i):
        while time.time() < end:
            try:
                t0, times, text, usage, _ = stream(a.url, [{"role": "user", "content": NINE_PROMPTS[i % 4]}], a.gen)
                n = (usage or {}).get("completion_tokens") or len(times)
                with lock:
                    res.append({"i": i, "n": n, "start": t0, "first": t0 + times[0] if times else None,
                                "last": t0 + times[-1] if times else None})
            except Exception as e:  # noqa: BLE001
                with lock:
                    res.append({"i": i, "error": repr(e)})
                time.sleep(1)

    t_start = time.time()
    th = [threading.Thread(target=worker, args=(i,)) for i in range(a.conc)]
    [t.start() for t in th]; [t.join() for t in th]
    good = [r for r in res if r.get("last")]
    toks = sum(r["n"] for r in good); span = (max(r["last"] for r in good) - t_start) if good else 0
    per = [(r["n"] - 1) / (r["last"] - r["first"]) for r in good if r["last"] > r["first"]]
    row = {"kind": "load", "label": a.label, "conc": a.conc, "requests": len(good), "errors": len(res) - len(good),
           "tokens": toks, "agg": round(toks / span, 1) if span else None,
           "per_stream_med": round(statistics.median(per), 1) if per else None,
           "ttft_med": round(statistics.median(r["first"] - r["start"] for r in good), 2) if good else None}
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("LOAD", json.dumps(row))


def cmd_summary(a):
    rows = [json.loads(l) for l in open(a.out) if l.strip()]
    mon = [r for r in rows if r["kind"] == "mon"]
    print("## 27B planner feasibility (step 1)\n")
    print("| run | grammar | TTFT s | decode tok/s | gap p50/p95/max s | first event s | first TASK s | events ok/all | 27B end s | 9B relays done before 27B end |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["kind"] == "plan":
            if not r.get("ok"):
                print(f"| {r['label']} | {r['grammar']} | FAIL {r.get('error', '')[:60]} |||||| ")
                continue
            print(f"| {r['label']} | {'yes' if r['grammar'] else 'no'} | {r['ttft']} | {r['decode']} | "
                  f"{r['gap_p50']}/{r['gap_p95']}/{r['gap_max']} | {r['first_event_s']} | {r['first_task_s']} | "
                  f"{r['events_ok']}/{r['events']} | {r['wall']} | "
                  f"{str(r.get('relay_done_before_27b_end', '-')) + '/' + str(r.get('relayed', '-'))} |")
    print("\n| 9B load | streams | requests | aggregate tok/s | per stream median | TTFT median s |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        if r["kind"] == "load":
            print(f"| {r['label']} | {r['conc']} | {r['requests']} (+{r['errors']} err) | {r['agg']} | {r['per_stream_med']} | {r['ttft_med']} |")
    if mon:
        print("\n| phase | min MemAvailable MiB | max swap MiB | major faults (system) | 27B RssAnon/RssFile max MiB | 9B host RssAnon max MiB |")
        print("|---|---|---|---|---|---|")
        phases = []
        for r in mon:
            if r["phase"] and r["phase"] not in phases:
                phases.append(r["phase"])
        for ph in phases:
            ms = [r for r in mon if r["phase"] == ph]
            l27 = [r["procs"].get("llama-server", {}) for r in ms]
            b9 = [r["procs"].get("bonsai_serve", {}) for r in ms]
            print(f"| {ph} | {min(r['avail'] for r in ms)} | {max(r['swap'] for r in ms)} | "
                  f"{ms[-1]['pgmajfault'] - ms[0]['pgmajfault']} | "
                  f"{max((p.get('RssAnon', 0) for p in l27), default=0)}/{max((p.get('RssFile', 0) for p in l27), default=0)} | "
                  f"{max((p.get('RssAnon', 0) for p in b9), default=0)} |")
        g = [r for r in mon if r.get("guard")]
        if g:
            print(f"\nMEMORY GUARD FIRED {len(g)}x: {g[0]['guard']} (phase {g[0]['phase']})")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("mon"); m.add_argument("--out", required=True); m.add_argument("--procs", default="llama-server,bonsai_serve,python3")
    m.add_argument("--phase-file", default=""); m.add_argument("--guard-mib", type=int, default=250); m.add_argument("--guard-kill", default="llama-server")
    p = sp.add_parser("plan"); p.add_argument("--url", required=True); p.add_argument("--out", required=True)
    p.add_argument("--label", required=True); p.add_argument("--gen", type=int, default=160); p.add_argument("--grammar", action="store_true")
    p.add_argument("--relay-url", default="", help="9B server: hand each TASK/VERIFY line to it as soon as the line is complete")
    p.add_argument("--relay-gen", type=int, default=128)
    l = sp.add_parser("load"); l.add_argument("--url", required=True); l.add_argument("--out", required=True)
    l.add_argument("--label", required=True); l.add_argument("--conc", type=int, default=4); l.add_argument("--gen", type=int, default=192)
    l.add_argument("--seconds", type=float, default=45)
    s = sp.add_parser("summary"); s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"mon": cmd_mon, "plan": cmd_plan, "load": cmd_load, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
