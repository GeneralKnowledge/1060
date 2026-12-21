#!/usr/bin/env python3
"""Bonsai capability benchmark v1: run one arm against an OpenAI-compatible server, grade, summarise.

  python eval_capability.py run --url http://127.0.0.1:8099 --arm K0 --items DIR --tier core \\
        --private ~/capability-private/RUN --out runs/RUN [--np 8] [--think] [--samples 1 --temperature 0]
  python eval_capability.py summarize --out runs/RUN --ref K0

Replies (text) go only to --private; --out (committable) gets per-item ids, pass/fail, token counts and times.
Tiers: core = the frozen fixed subset (first `core` eval items per task), full = all eval items, dev = dev pool
(for tuning; never reported as a benchmark result). Greedy and thinking off by default, like the refusal study.
Resumable: items already in the private reply file are not generated again.
"""
import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks  # noqa: E402


def chunk_of(rows, chunk):
    """'i/n': the fixed slice of rows whose position j has j % n == i (every task spread evenly over the slices)."""
    if not chunk:
        return rows
    i, n = (int(x) for x in chunk.split("/"))
    if not 0 <= i < n:
        sys.exit(f"--chunk {chunk}: need 0 <= i < n")
    return [r for j, r in enumerate(rows) if j % n == i]


def load(items_dir, name, tier, frozen):
    pool = "dev" if tier == "dev" else "eval"
    rows = [json.loads(line) for line in open(Path(items_dir) / f"{name}.{pool}.jsonl")]
    want = [i for i, _ in frozen["tasks"][name][pool]]
    if [r["id"] for r in rows] != want:
        sys.exit(f"{name}.{pool}: item ids differ from frozen_v1.json (rebuild with build_bench.py)")
    if tier == "core":
        rows = rows[:frozen["tasks"][name]["core"]]
    if tier == "heldout":          # eval items outside core: untouched until the pre-registered run
        rows = rows[frozen["tasks"][name]["core"]:]
    return rows


def post(url, body, timeout=1800):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def run(a):
    frozen = json.loads((HERE / "frozen_v1.json").read_text())
    names = a.tasks.split(",") if a.tasks else list(tasks.TASKS)
    policy = json.loads(Path(a.policy).read_text()) if a.policy else None
    require_sandbox(a.system or "mbppplus" in names or policy is not None)
    priv, out = Path(a.private).expanduser(), Path(a.out)
    priv.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    gen_f = priv / f"gen_{a.arm}.jsonl"
    done, last = set(), {}
    if gen_f.exists():
        for line in open(gen_f):
            try:
                r = json.loads(line)
                done.add((r["task"], r["id"], r["sample"]))
                last[(r["task"], r["id"], r["sample"])] = r
            except Exception:  # noqa: BLE001  a torn last line from an interrupted run
                pass
    if a.seed_from:   # B = A's replies, then only the cut ones continued: copy A's records for these items first
        src = priv / f"gen_{a.seed_from}.jsonl"
        want = {(n, it["id"]) for n in names for it in chunk_of(load(a.items, n, a.tier, frozen), a.chunk)
                [:a.per_task or None]}
        copied = 0
        with open(gen_f, "a") as fo:
            for line in open(src):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                k = (r["task"], r["id"], r["sample"])
                if (r["task"], r["id"]) in want and k not in done:
                    fo.write(json.dumps({**r, "arm": a.arm, "seeded_from": a.seed_from}, ensure_ascii=False) + "\n")
                    done.add(k)
                    last[k] = r
                    copied += 1
        print(f"arm {a.arm}: {copied} replies seeded from {a.seed_from}", flush=True)
    jobs = []
    for name in names:
        for it in chunk_of(load(a.items, name, a.tier, frozen), a.chunk)[:a.per_task or None]:
            for s in range(a.samples):
                k = (name, it["id"], s)
                if a.only_truncated:
                    # greedy decoding: a longer budget reproduces the same prefix and continues it, so rerunning only
                    # the items that hit max_tokens equals a full run at the larger budget; the newest record wins
                    if k in last and last[k]["finish"] == "length":
                        jobs.append((name, it, s))
                elif k not in done:
                    jobs.append((name, it, s))
    print(f"arm {a.arm}: {len(jobs)} requests to run ({len(done)} already done), tier {a.tier}, "
          f"np {a.np}, think {a.think}, samples {a.samples}, T {a.temperature}", flush=True)

    inflight = threading.Semaphore(a.np)   # never more requests in flight than the engine has agents

    def chat(messages, mt, s, temperature=None, think=None, seed=None):
        temp = a.temperature if temperature is None else temperature
        body = {"messages": messages, "max_tokens": mt,
                "temperature": temp, "seed": seed if seed is not None else (1000 * s + 1 if temp > 0 else 1),
                "chat_template_kwargs": {"enable_thinking": bool(a.think if think is None else think)}}
        if temp > 0:
            body.update(top_p=0.95, top_k=20)
        err = None
        for attempt in range(3):
            try:
                with inflight:
                    r = post(a.url, body)
                break
            except Exception as e:  # noqa: BLE001  server hiccup: retry twice, then raise
                err = f"{type(e).__name__}: {e}"
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(err)
        ch = r["choices"][0]
        msg = ch.get("message", {})
        u = r.get("usage", {})
        return {"content": tasks.strip_think(msg.get("content") or ""), "reasoning": msg.get("reasoning_content") or "",
                "finish": ch.get("finish_reason"),
                "completion_tokens": u.get("completion_tokens") or r.get("timings", {}).get("predicted_n") or 0,
                "prompt_tokens": u.get("prompt_tokens") or 0}

    reuse = {}
    if policy is not None:
        for arm in {e.get("reuse") for e in policy["tasks"].values() if e.get("reuse")}:
            f = priv / f"gen_{arm}.jsonl"
            if not f.exists():
                sys.exit(f"policy {policy['id']}: reuse arm {arm} has no replies in {priv} (run it first)")
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r["sample"] == 0 and not r.get("error"):
                    reuse[(arm, r["task"], r["id"])] = r       # newest record wins (budget reruns)
        sys.path.insert(0, str(HERE.parent / "workbench"))
        import journal  # noqa: PLC0415
        import question  # noqa: PLC0415
        import selection  # noqa: PLC0415
        wb = journal.Workbench(Path(a.wb).expanduser() if a.wb else priv / "workbench")
        import checks  # noqa: PLC0415
        ok, why = checks.sandbox_ready()   # the checkers run in the coding-agent sandbox: no sandbox, no run
        if not ok:
            sys.exit(f"STOP: Workbench checker sandbox unavailable ({why}); not running the policy arm")

    def policy_one(name, it):
        """One question through the Workbench path (question.py) with the frozen policy entry for its task.
        Candidate 0 of a greedy configuration that a baseline arm already ran is that arm's reply (identical
        settings), recorded as reused; everything else is generated here."""
        e = policy["tasks"][name]
        prompt, _, max_tok, _ = tasks.TASKS[name]
        mt = int(max_tok * (a.think_mult if e.get("think") else 1) * a.budget_mult)
        if a.max_cap:
            mt = min(mt, a.max_cap)

        def gen(i, seed, temp):
            if i == 0 and temp == 0 and e.get("reuse") and (e["reuse"], name, it["id"]) in reuse:
                r = reuse[(e["reuse"], name, it["id"])]
                return {"text": r["text"], "finish": r["finish"], "completion_tokens": r["completion_tokens"],
                        "prompt_tokens": r["prompt_tokens"], "tool_calls": r.get("tool_calls", 0),
                        "repairs": r.get("repairs", 0), "reused_from": e["reuse"]}
            if e.get("system"):
                import system  # noqa: PLC0415
                res = system.solve(name, it, lambda m, t: chat(m, t, 0, temp, e.get("think", False), seed), mt)
                return {k: res[k] for k in ("text", "finish", "completion_tokens", "prompt_tokens", "tool_calls",
                                            "repairs")}
            r = chat([{"role": "user", "content": prompt(it)}], mt, 0, temp, e.get("think", False), seed)
            return {"text": r["content"], "finish": r["finish"], "completion_tokens": r["completion_tokens"],
                    "prompt_tokens": r["prompt_tokens"]}

        k = int(e.get("k", 1))
        res = question.solve(wb, f"{policy['id']}/{a.arm}/{a.tier}/{name}/{it['id']}", e, it, gen,
                             lambda t: selection.answer_key(name, it, t), budget_tokens=k * (mt + 6000) + 1000,
                             budget_s=a.item_timeout)
        return {"text": res["text"], "reasoning": "", "finish": res["finish"],
                "completion_tokens": res["completion_tokens"], "prompt_tokens": res["prompt_tokens"],
                "policy": {kk: res[kk] for kk in ("mode", "k", "picked", "verified", "none_passed", "budget_stop",
                                                   "vote_share", "run_id")},
                "candidates": res["candidates"],
                "reused_tokens": sum(c.get("completion_tokens") or 0 for c in res["candidates"]
                                     if c.get("reused_from")),
                "tool_calls": sum(c.get("tool_calls") or 0 for c in res["candidates"]),
                "repairs": sum(c.get("repairs") or 0 for c in res["candidates"])}

    def one(job):
        name, it, s = job
        prompt, _, max_tok, _ = tasks.TASKS[name]
        mt = int(max_tok * (a.think_mult if a.think else 1) * a.budget_mult)
        if a.max_cap:
            mt = min(mt, a.max_cap)
        t0 = time.time()
        base = {"task": name, "id": it["id"], "sample": s, "arm": a.arm}
        try:
            if policy is not None:
                return {**base, **policy_one(name, it), "wall": round(time.time() - t0, 2)}
            if a.system:
                import system  # noqa: PLC0415
                res = system.solve(name, it, lambda m, t: chat(m, t, s), mt)
                return {**base, "text": res["text"], "reasoning": "", "finish": res["finish"],
                        "completion_tokens": res["completion_tokens"], "prompt_tokens": res["prompt_tokens"],
                        "tool_calls": res["tool_calls"], "repairs": res["repairs"], "trace": res["trace"],
                        "visible_pass": res["visible_pass"],
                        "wall": round(time.time() - t0, 2)}
            r = chat([{"role": "user", "content": prompt(it)}], mt, s)
        except tasks.SandboxError:
            raise                          # no sandbox = stop the run, never record it as a wrong answer
        except Exception as e:  # noqa: BLE001  record the failure, keep going
            return {**base, "error": f"{type(e).__name__}: {e}", "text": "", "reasoning": "", "finish": "error",
                    "completion_tokens": 0, "prompt_tokens": 0, "wall": round(time.time() - t0, 2)}
        return {**base, "text": r["content"], "reasoning": r["reasoning"], "finish": r["finish"],
                "completion_tokens": r["completion_tokens"], "prompt_tokens": r["prompt_tokens"],
                "wall": round(time.time() - t0, 2)}

    t0 = time.time()
    random.Random(0).shuffle(jobs)   # mix tasks so long and short requests share the agents
    write_manifest(a, names, jobs, out)
    with ThreadPoolExecutor(a.np) as ex, open(gen_f, "a") as fo:
        for k, rec in enumerate(ex.map(one, jobs)):
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            if k % 50 == 0 or k == len(jobs) - 1:
                el = time.time() - t0
                print(f"  {a.arm}: {k + 1}/{len(jobs)} ({el:.0f} s)", flush=True)
    wall = time.time() - t0
    meta_f = out / f"meta_{a.arm}.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {"gen_wall_s": 0.0}
    meta.update(arm=a.arm, tier=a.tier, think=a.think, samples=a.samples, temperature=a.temperature, np=a.np,
                tasks=names, grader=tasks.GRADER_VERSION, gen_wall_s=round(meta["gen_wall_s"] + wall, 1),
                note=a.note)
    meta.setdefault("windows", []).append([round(t0, 1), round(t0 + wall, 1)])   # epoch s, for GPU energy from gpu.csv
    meta_f.write_text(json.dumps(meta, indent=1))
    grade(a, names, gen_f, out)


def write_manifest(a, names, jobs, out):
    """Everything needed to repeat this arm's requests exactly: settings, seeds, the order requests were sent."""
    import hashlib
    import subprocess
    try:
        commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    order = [f"{n}/{it['id']}/{s}" for n, it, s in jobs]
    m = {"arm": a.arm, "system": a.system, "tier": a.tier, "tasks": names, "url": a.url, "np": a.np, "think": a.think,
         "think_mult": a.think_mult, "samples": a.samples, "temperature": a.temperature,
         "sampling": ({"top_p": 0.95, "top_k": 20, "seed": "1000 * sample + 1"} if a.temperature > 0 else
                      {"greedy": True, "seed": 1}),
         "max_tokens": {n: min(int(tasks.TASKS[n][2] * (a.think_mult if a.think else 1) * a.budget_mult), a.max_cap or 10 ** 9)
                       for n in names},
         "budget_mult": a.budget_mult, "only_truncated": a.only_truncated, "max_cap": a.max_cap,
         "system_prompt": None, "job_shuffle_seed": 0,
         "request_order_sha256": hashlib.sha256("\n".join(order).encode()).hexdigest(), "n_requests": len(order),
         "frozen_sha256": hashlib.sha256((HERE / "frozen_v1.json").read_bytes()).hexdigest(),
         "grader": tasks.GRADER_VERSION, "lab_commit": commit, "note": a.note,
         "policy": a.policy and {"file": Path(a.policy).name,
                                 "sha256": hashlib.sha256(Path(a.policy).read_bytes()).hexdigest(),
                                 "candidate_seeds": "until_pass: 1 (greedy) then 1000*i+1; sample_check: 1000*i+1",
                                 "no_tool_tasks": os.environ.get("CAP_NO_TOOL_TASKS", "ifeval")},
         "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    mf = out / f"manifest_{a.arm}.json"
    if a.only_truncated and mf.exists():   # keep the first pass's manifest and add this pass to it
        prev = json.loads(mf.read_text())
        prev.setdefault("budget_passes", []).append(m)
        m = prev
    mf.write_text(json.dumps(m, indent=1))
    Path(a.private).expanduser().joinpath(f"order_{a.arm}.txt").write_text("\n".join(order) + "\n")


def tool_stats(r):
    """Tool use, kept apart from accuracy: errors returned by the tool, whether the last tool run still failed,
    and code written beside an answer but never run."""
    tr = r.get("trace") or []
    if r["task"] == "mbppplus":       # code there is always run, by the visible-test repair loop (see repairs)
        tr = []
    tools = [x for x in tr if x.get("role") == "tool"]
    err = [("raised an error" in x["content"] or "timed out" in x["content"] or x["content"].startswith("Error:"))
           for x in tools]
    return {"tool_errors": sum(err), "tool_error_unfixed": bool(err and err[-1]),
            "code_not_run": bool(not tools and any(x.get("role") == "assistant" and "```py" in x.get("content", "")
                                                   for x in tr))}


def policy_stats(r):
    """--policy records: grade every candidate too (pass@k = some candidate correct), and keep the selection facts.
    The hidden graders score candidates only here, after selection; they never took part in it."""
    pol = r.get("policy")
    if not pol:
        return {}
    it = _GRADE_ITEMS[(r["task"], r["id"])]
    oks = [bool(tasks.TASKS[r["task"]][1](it, c.get("text") or "")["ok"]) for c in r.get("candidates", [])]
    return {"policy_mode": pol["mode"], "n_candidates": len(oks), "pass_any": any(oks),
            "verified": bool(pol["verified"]), "none_passed": bool(pol["none_passed"]),
            "budget_stop": bool(pol["budget_stop"]), "vote_share": pol["vote_share"],
            "reused_tokens": r.get("reused_tokens", 0)}


_GRADE_ITEMS = {}


def require_sandbox(needed):
    """Model-written code runs only inside a bubblewrap sandbox that passed its isolation check."""
    if needed:
        ok, why = tasks.sandbox_check()
        if not ok:
            sys.exit(f"STOP: model-written code would run without a sandbox ({why}). Install/fix bubblewrap.")
        print(f"sandbox: {why}", flush=True)


def grade(a, names, gen_f, out):
    require_sandbox("mbppplus" in names)
    frozen = json.loads((HERE / "frozen_v1.json").read_text())
    items = {(n, it["id"]): it for n in names for it in load(a.items, n, a.tier, frozen)}
    _GRADE_ITEMS.update(items)
    newest = {}
    for line in open(gen_f):
        if line.strip():
            r = json.loads(line)
            newest[(r["task"], r["id"], r["sample"])] = r   # a budget rerun replaces the truncated record
    recs = list(newest.values())
    recs = [r for r in recs if (r["task"], r["id"]) in items]

    def g(r):
        res = {"ok": False, "parsed": False, "why": "error"} if r.get("error") else \
            tasks.TASKS[r["task"]][1](items[(r["task"], r["id"])], r["text"])
        keep = {k: v for k, v in res.items() if k != "inst_strict"}
        if "inst_strict" in res:
            keep["inst_n"], keep["inst_ok"] = len(res["inst_strict"]), sum(res["inst_strict"])
        return {"task": r["task"], "id": r["id"], "sample": r["sample"], "arm": r["arm"], **keep,
                "finish": r["finish"], "completion_tokens": r["completion_tokens"],
                "reasoning_chars": len(r.get("reasoning") or ""), "prompt_tokens": r["prompt_tokens"], "wall": r["wall"],
                "tool_calls": r.get("tool_calls", 0), "repairs": r.get("repairs", 0),
                "visible_pass": r.get("visible_pass"), **tool_stats(r), **policy_stats(r)}

    with ThreadPoolExecutor(8) as ex:
        graded = list(ex.map(g, recs))
    # every wrong answer kept (privately) with prompt, reply and grader result, for the failure profile
    priv = Path(a.private).expanduser()
    with open(priv / f"failures_{a.arm}.jsonl", "w") as fo:
        for r, gr in zip(recs, graded):
            if not gr["ok"]:
                it = items[(r["task"], r["id"])]
                fo.write(json.dumps({"task": r["task"], "id": r["id"], "sample": r["sample"], "arm": r["arm"],
                                     "prompt": tasks.TASKS[r["task"]][0](it), "gold": it.get("answer"),
                                     "reply": r["text"], "reasoning": r.get("reasoning", ""), "finish": r["finish"],
                                     "trace": r.get("trace"), "visible_pass": r.get("visible_pass"),
                                     "grader": {k: v for k, v in gr.items() if k not in ("task", "id", "sample", "arm")},
                                     "failure_class": None}, ensure_ascii=False) + "\n")
    with open(out / f"graded_{a.arm}.jsonl", "w") as fo:
        for r in sorted(graded, key=lambda r: (r["task"], r["id"], r["sample"])):
            fo.write(json.dumps(r) + "\n")
    print(f"graded {len(graded)} replies -> {out / f'graded_{a.arm}.jsonl'}", flush=True)


# ----------------------------------------------------------------------------- summary

def boot(xs, reps=2000, seed=0):
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(xs)
    ms = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1]


def gpu_energy_wh(csv_path, windows):
    """Integrate nvidia-smi power.draw samples (gpu.csv, ~5 s apart) over the arm's generation windows."""
    if not windows or not csv_path.exists():
        return None
    from datetime import datetime, timezone
    pts = []
    for line in open(csv_path):
        f = [x.strip() for x in line.split(",")]
        try:
            ts = datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").astimezone(timezone.utc).timestamp()
            pts.append((ts, float(f[3].split()[0])))
        except (ValueError, IndexError):
            continue
    pts.sort()
    j = 0.0
    for (t1, w1), (t2, w2) in zip(pts, pts[1:]):
        if t2 - t1 > 60:
            continue
        for a0, a1 in windows:
            lo, hi = max(t1, a0), min(t2, a1)
            if hi > lo:
                j += (w1 + w2) / 2 * (hi - lo)
    return round(j / 3600, 2) if j else None


def summarize(a):
    out = Path(a.out)
    arms = {}
    for f in sorted(out.glob("graded_*.jsonl")):
        arm = f.stem[len("graded_"):]
        arms[arm] = [json.loads(line) for line in open(f)]
    if not arms:
        sys.exit("nothing graded")
    order = sorted(arms, key=lambda x: (x != a.ref, x))
    names = [n for n in tasks.TASKS if any(r["task"] == n for rs in arms.values() for r in rs)]
    S = {}
    for arm in order:
        meta = json.loads((out / f"meta_{arm}.json").read_text()) if (out / f"meta_{arm}.json").exists() else {}
        s = {"meta": meta, "tasks": {}}
        for n in names:
            rs = [r for r in arms[arm] if r["task"] == n]
            if not rs:
                continue
            first = [r for r in rs if r["sample"] == 0]
            ok = [float(r["ok"]) for r in first]
            by_id = {}
            for r in rs:
                by_id.setdefault(r["id"], []).append(r["ok"])
            t = {"n": len(first), "acc": round(sum(ok) / len(ok), 4), "ci95": [round(x, 4) for x in boot(ok)],
                 "pass_at_k": round(sum(any(v) for v in by_id.values()) / len(by_id), 4),
                 "k": max(len(v) for v in by_id.values()),
                 "tokens_mean": round(sum(r["completion_tokens"] for r in rs) / len(rs), 1),
                 "tokens_total": sum(r["completion_tokens"] for r in rs),
                 "cap_hits": sum(r["finish"] == "length" for r in rs), "unparsed": sum(not r.get("parsed") for r in first),
                 "errors": sum(r["finish"] == "error" for r in rs)}
            if n == "ifeval":
                t["loose_acc"] = round(sum(r["loose_ok"] for r in first) / len(first), 4)
                t["inst_acc"] = round(sum(r["inst_ok"] for r in first) / max(1, sum(r["inst_n"] for r in first)), 4)
            if n == "zebra":
                t["cell_acc"] = round(sum(r["cell_acc"] for r in first) / len(first), 4)
            if n == "hotpot":
                t["f1"] = round(sum(r["f1"] for r in first) / len(first), 4)
            if n == "trivia":
                t["em"] = round(sum(r["em"] for r in first) / len(first), 4)
            s["tasks"][n] = t
        accs = [t["acc"] for t in s["tasks"].values()]
        s["macro_acc"] = round(sum(accs) / len(accs), 4)
        tok = sum(t["tokens_total"] for t in s["tasks"].values())
        s["tokens_total"] = tok
        s["gen_wall_s"] = meta.get("gen_wall_s")
        s["tok_per_s"] = round(tok / meta["gen_wall_s"], 1) if meta.get("gen_wall_s") else None
        s["gpu_wh"] = gpu_energy_wh(out / "gpu.csv", meta.get("windows"))
        s["acc_per_mtok"] = round(100 * s["macro_acc"] / max(1e-9, tok / 1e6), 1)
        s["acc_per_hour"] = round(100 * s["macro_acc"] / (meta["gen_wall_s"] / 3600), 1) if meta.get("gen_wall_s") else None
        s["acc_per_wh"] = round(100 * s["macro_acc"] / s["gpu_wh"], 2) if s["gpu_wh"] else None
        S[arm] = s
    # paired comparison with the reference arm, item by item (sample 0)
    if a.ref in arms:
        ref = {(r["task"], r["id"]): r["ok"] for r in arms[a.ref] if r["sample"] == 0}
        for arm in order[1:]:
            for n in names:
                d, b, c = [], 0, 0
                for r in arms[arm]:
                    k = (r["task"], r["id"])
                    if r["task"] == n and r["sample"] == 0 and k in ref:
                        d.append(float(r["ok"]) - float(ref[k]))
                        b += r["ok"] and not ref[k]
                        c += ref[k] and not r["ok"]
                if d and n in S[arm]["tasks"]:
                    S[arm]["tasks"][n]["delta_vs_ref"] = {"mean": round(sum(d) / len(d), 4),
                                                          "ci95": [round(x, 4) for x in boot(d)], "gained": b, "lost": c}
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    hdr = "| task | " + " | ".join(order) + " |"
    lines = [hdr, "|---|" + "---|" * len(order)]
    for n in names:
        cells = []
        for arm in order:
            t = S[arm]["tasks"].get(n)
            if not t:
                cells.append("not run")
                continue
            c = f"{100 * t['acc']:.1f} [{100 * t['ci95'][0]:.0f}–{100 * t['ci95'][1]:.0f}]"
            if "delta_vs_ref" in t:
                dv = t["delta_vs_ref"]
                c += f" Δ{100 * dv['mean']:+.1f} (+{dv['gained']}/−{dv['lost']})"
            if t["k"] > 1:
                c += f" pass@{t['k']} {100 * t['pass_at_k']:.0f}"
            cells.append(c)
        lines.append(f"| {n} (n={S[order[0]]['tasks'].get(n, {}).get('n', '?')}) | " + " | ".join(cells) + " |")
    lines.append("| macro average | " + " | ".join(f"{100 * S[x]['macro_acc']:.1f}" for x in order) + " |")
    if a.ref in arms:   # paired macro difference vs the reference, stratified bootstrap over items within tasks
        ref0 = {(r["task"], r["id"]): float(r["ok"]) for r in arms[a.ref] if r["sample"] == 0}
        cells = []
        for arm in order:
            if arm == a.ref:
                cells.append("reference")
                continue
            per = {}
            for r in arms[arm]:
                if r["sample"] == 0 and (r["task"], r["id"]) in ref0:
                    per.setdefault(r["task"], []).append(float(r["ok"]) - ref0[(r["task"], r["id"])])
            if not per:
                cells.append("-")
                continue
            rng = random.Random(0)
            pt = sum(sum(v) / len(v) for v in per.values()) / len(per)
            bs = sorted(sum(sum(v[rng.randrange(len(v))] for _ in v) / len(v) for v in per.values()) / len(per)
                        for _ in range(2000))
            S[arm]["macro_delta_vs_ref"] = {"mean": round(pt, 4), "ci95": [round(bs[50], 4), round(bs[1949], 4)]}
            cells.append(f"{100 * pt:+.1f} [{100 * bs[50]:+.1f}, {100 * bs[1949]:+.1f}]")
        lines.append(f"| macro Δ vs {a.ref} (paired, 95% CI) | " + " | ".join(cells) + " |")
    lines.append("| tokens generated | " + " | ".join(f"{S[x]['tokens_total']:,}" for x in order) + " |")
    lines.append("| generation time | " + " | ".join(f"{S[x]['gen_wall_s'] or 0:.0f} s" for x in order) + " |")
    lines.append("| aggregate tok/s | " + " | ".join(f"{S[x]['tok_per_s'] or 0}" for x in order) + " |")
    lines.append("| GPU energy (generation) | " + " | ".join(
        f"{S[x]['gpu_wh']} Wh" if S[x]['gpu_wh'] else "not logged" for x in order) + " |")
    lines.append("| macro acc per 1M tokens | " + " | ".join(f"{S[x]['acc_per_mtok']:.0f}" for x in order) + " |")
    lines.append("| macro acc per generation hour | " + " | ".join(f"{S[x]['acc_per_hour'] or 0:.0f}" for x in order) + " |")
    lines.append("| macro acc per GPU Wh | " + " | ".join(
        f"{S[x]['acc_per_wh']:.2f}" if S[x]['acc_per_wh'] else "n/a" for x in order) + " |")
    extra = []
    for arm in order:
        t = S[arm]["tasks"]
        bits = []
        if "ifeval" in t:
            bits.append(f"IFEval loose {100 * t['ifeval']['loose_acc']:.1f}, instruction-level {100 * t['ifeval']['inst_acc']:.1f}")
        if "zebra" in t:
            bits.append(f"Zebra cell accuracy {100 * t['zebra']['cell_acc']:.1f}")
        if "hotpot" in t:
            bits.append(f"HotpotQA F1 {100 * t['hotpot']['f1']:.1f}")
        caps = sum(v["cap_hits"] for v in t.values())
        unp = sum(v["unparsed"] for v in t.values())
        errs = sum(v["errors"] for v in t.values())
        bits.append(f"cap hits {caps}, unparsed {unp}, request errors {errs}")
        extra.append(f"- {arm}: " + "; ".join(bits))
    txt = "\n".join(lines) + "\n\n" + "\n".join(extra)
    tool_lines = []
    for arm in order:
        rs0 = [r for r in arms[arm] if r["sample"] == 0]
        if not any(r.get("tool_calls") or r.get("repairs") for r in rs0):
            continue
        tool_lines += [f"\n### Tool use, arm {arm} (separate from accuracy)\n",
                       "| task | items using the tool | tool calls | tool errors | still failing at the end | "
                       "code written but not run | repair rounds | visible test passed | acc with tool | acc without |",
                       "|---|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            rs = [r for r in rs0 if r["task"] == n]
            if not rs:
                continue
            used = [r for r in rs if r.get("tool_calls")]
            unused = [r for r in rs if not r.get("tool_calls")]
            vis = [r for r in rs if r.get("visible_pass") is not None]
            vis_txt = f"{sum(bool(r['visible_pass']) for r in vis)}/{len(vis)}" if vis else "-"

            def acc(xs):
                return f"{100 * sum(r['ok'] for r in xs) / len(xs):.0f}% (n={len(xs)})" if xs else "none"
            tool_lines.append(
                f"| {n} | {len(used)}/{len(rs)} | {sum(r.get('tool_calls', 0) for r in rs)} | "
                f"{sum(r.get('tool_errors', 0) for r in rs)} | {sum(bool(r.get('tool_error_unfixed')) for r in rs)} | "
                f"{sum(bool(r.get('code_not_run')) for r in rs)} | {sum(r.get('repairs', 0) for r in rs)} | "
                f"{vis_txt} | "
                f"{acc(used)} | {acc(unused)} |")
    txt += "\n" + "\n".join(tool_lines) if tool_lines else ""
    pol_lines = []
    for arm in order:
        rs0 = [r for r in arms[arm] if r["sample"] == 0 and r.get("policy_mode")]
        if not rs0:
            continue
        pol_lines += [f"\n### Selection, arm {arm} (pass@k is an upper bound, not a deployable score)\n",
                      "| task | mode | candidates per item | pass@k (any correct) | checker-selected accuracy | "
                      "verified share | none passed | end-to-end accuracy | budget stops |",
                      "|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            rs = [r for r in rs0 if r["task"] == n]
            if not rs:
                continue
            ver = [r for r in rs if r["verified"]]
            mode = rs[0]["policy_mode"]
            sel = (f"{100 * sum(r['ok'] for r in ver) / len(ver):.1f} (n={len(ver)})" if ver else
                   "none verified" if mode in ("sample_check", "until_pass") else "no checker")
            pol_lines.append(
                f"| {n} | {mode} | {sum(r['n_candidates'] for r in rs) / len(rs):.2f} | "
                f"{100 * sum(r['pass_any'] for r in rs) / len(rs):.1f} | {sel} | "
                f"{100 * len(ver) / len(rs):.0f}% | {sum(r['none_passed'] for r in rs)} | "
                f"{100 * sum(r['ok'] for r in rs) / len(rs):.1f} | {sum(r['budget_stop'] for r in rs)} |")
        reused = sum(r.get("reused_tokens", 0) for r in rs0)
        pol_lines.append(f"\nTokens reused from baseline arms with identical settings: {reused:,} "
                         f"(counted in this arm's token total).")
    txt += "\n" + "\n".join(pol_lines) if pol_lines else ""
    (out / "SUMMARY.md").write_text(
        "# Capability benchmark v1\n\nAccuracy % [95% bootstrap CI]; Δ = paired difference vs "
        f"{a.ref} on the same items (+gained/−lost items).\n\n" + txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--arm", required=True)
    r.add_argument("--items", required=True)
    r.add_argument("--tier", choices=("core", "full", "dev", "heldout"), default="core")
    r.add_argument("--tasks", default="", help="comma list (default: all)")
    r.add_argument("--private", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--np", type=int, default=8, help="requests in flight (= engine agents)")
    r.add_argument("--think", action="store_true", help="thinking on (max_tokens x --think-mult)")
    r.add_argument("--system", action="store_true", help="system arm: Python tool for every task, visible-test repair "
                   "loop for code (system.py); hidden tests still only grade")
    r.add_argument("--think-mult", type=float, default=4.0)
    r.add_argument("--samples", type=int, default=1, help="samples per item (pass@k); sample 0 is the scored one")
    r.add_argument("--policy", default="", help="frozen policy file (policy_v1.json): every question through the "
                   "Workbench path (k answers, independent checker, select or none passed)")
    r.add_argument("--wb", default="", help="Workbench journal folder for --policy (default: <private>/workbench)")
    r.add_argument("--item-timeout", type=int, default=3600, help="--policy: hard runtime budget per question (s)")
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--note", default="")
    r.add_argument("--per-task", type=int, default=0, help="only the first N items of each task (quick dev passes)")
    r.add_argument("--chunk", default="", help="i/n: only slice i of n (positions j % n == i in every task)")
    r.add_argument("--seed-from", default="", help="copy this arm's replies for the selected items first (then "
                   "--only-truncated continues the cut ones: arm B from arm A)")
    r.add_argument("--budget-mult", type=float, default=1.0, help="multiply every task's max_tokens")
    r.add_argument("--max-cap", type=int, default=0, help="upper limit on any max_tokens (keep under the agent context)")
    r.add_argument("--only-truncated", action="store_true",
                   help="rerun only items whose newest reply hit max_tokens (use with --budget-mult)")
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    s.add_argument("--ref", default="K0")
    g = sub.add_parser("grade")
    for p in (g,):
        p.add_argument("--arm", required=True)
        p.add_argument("--items", required=True)
        p.add_argument("--tier", choices=("core", "full", "dev", "heldout"), default="core")
        p.add_argument("--tasks", default="")
        p.add_argument("--private", required=True)
        p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "grade":
        names = a.tasks.split(",") if a.tasks else list(tasks.TASKS)
        grade(a, names, Path(a.private).expanduser() / f"gen_{a.arm}.jsonl", Path(a.out))
    else:
        summarize(a)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
