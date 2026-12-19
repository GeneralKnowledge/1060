"""One benchmark question through the Workbench: same prompt for every candidate, k independent answers, an
independent checker run by the runtime, then select-and-verify (or an honest "none passed").

This is the capability study's Track 1 finding (ZebraLogic dev: 52.5% first sample -> 92.5% with a clue checker over
8) as a reproducible Workbench path. Every question is one Workbench run, so it gets the journal's guarantees:
hash-chained events, hard token and runtime budgets (begin_attempt refuses once spent), crash recovery (a run left
open by a killed process is cancelled and redone; a finished run is reused, never regenerated), and 'verified' only
from the runtime's own sandboxed check with trusted-runner evidence (checks.py / journal.TRUSTED_RUNNERS).

  one question       -> wb.create_run(goal=<key>, acceptance = the checker as an objective 'command' check)
  k answers          -> one attempt; every candidate is a model_call (seed, temperature, tokens, finish) and a private
                        artifact cand/<i>.txt (the journal folder lives outside the repo)
  independent check  -> checks.run_objective_dir on a staged copy per candidate: the checker script runs in the
                        coding-agent bubblewrap sandbox (no network, no home); no sandbox = no pass
  select and verify  -> a candidate that passed (ties: majority answer, then lowest index); evaluation 'verified'.
                        None passed: the run fails with a capability boundary, and the record still carries a
                        fallback answer (majority) marked unverified, so end-to-end accuracy can be scored honestly.
  no checker         -> majority of k (k=1: the answer), level 'unverified', with the vote share as the uncertainty.

Modes (policy entry "mode"):
  single             one answer (k=1), no checker
  sample_check       k answers in parallel at the policy temperature, checker picks (ZebraLogic)
  until_pass         answers one at a time (first greedy, then sampled), stop at the first that passes the checker,
                     at most k (code: each answer is the repair loop's output; cost adapts to difficulty)
  majority           k answers, majority vote, no checker

Standard library only (the checker scripts must run on the sandbox's bare /usr/bin/python3).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import checks
from journal import actor, new_id

HERE = Path(__file__).resolve().parent
CAPABILITY = HERE.parent / "capability"
RUNTIME = actor("runtime", "question")
MODES = ("single", "sample_check", "until_pass", "majority")

# ---------------------------------------------------------------- checker scripts (run inside the sandbox)

ZEBRA_CHECK = r'''
import json, sys
sys.path.insert(0, ".")
import zebra_check
item = json.load(open("puzzle.json"))
text = open("candidate.txt").read()
pz = zebra_check.parse(item["puzzle"], item["header"])
grid = zebra_check.grid_from_text(text)
if not isinstance(grid, dict):
    print("SCORE 0/0 no grid"); sys.exit(1)
ok, tot, valid = zebra_check.check(pz, grid)
print(f"SCORE {ok}/{tot} valid={valid} unparsed={pz.unparsed}")
sys.exit(0 if valid and tot and ok == tot and pz.unparsed == 0 else 1)
'''

CODE_CHECK = r'''
import json, re, sys
item = json.load(open("item.json"))
text = open("candidate.txt").read()
blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
code = max(blocks, key=len) if blocks else text
src = "\n".join(item.get("test_imports") or []) + "\n" + code + "\n\n" + item["visible_test"] + "\nprint('VISIBLE_OK')\n"
ns = {"__name__": "__candidate__"}
try:
    exec(compile(src, "candidate", "exec"), ns)
except BaseException as e:
    print("SCORE 0/1", type(e).__name__, str(e)[:200]); sys.exit(1)
print("SCORE 1/1"); sys.exit(0)
'''


def zebra_files(item):
    """Checker inputs: the puzzle text and attribute names only (never the solution grid)."""
    return {"check.py": ZEBRA_CHECK, "zebra_check.py": (CAPABILITY / "zebra_check.py").read_text(),
            "puzzle.json": json.dumps({"puzzle": item["puzzle"], "header": item["solution"]["header"]})}


def code_files(item):
    """Checker inputs: the visible example test from the prompt only. Hidden EvalPlus tests never come here."""
    return {"check.py": CODE_CHECK, "item.json": json.dumps({"visible_test": item["test_list"][0],
                                                             "test_imports": item.get("test_imports") or []})}


CHECKERS = {"zebra": zebra_files, "code_visible": code_files}


def _score(detail):
    """'exit 0: SCORE 23/23 ...' -> 23/23 as a float (0 when absent)."""
    import re
    m = re.search(r"SCORE (\d+)/(\d+)", detail or "")
    return int(m.group(1)) / int(m.group(2)) if m and int(m.group(2)) else 0.0


def check_candidate(checker, item, text, timeout=60):
    """Run the checker on one candidate in a fresh staged folder. Returns the check record (with evidence)."""
    with tempfile.TemporaryDirectory() as d:
        for name, body in CHECKERS[checker](item).items():
            Path(d, name).write_text(body)
        Path(d, "candidate.txt").write_text(text)
        acc = {"checks": [{"kind": "command", "spec": "check.py"}]}
        rec = checks.run_objective_dir(d, acc, timeout)[0]
    rec["score"] = _score(rec["detail"])
    return rec


# ---------------------------------------------------------------- the question path

def _acceptance(entry):
    if entry.get("checker"):
        return {"criteria": f"the answer passes the independent {entry['checker']} checker",
                "checks": [{"kind": "command", "spec": "check.py"}], "level": "verified"}
    return {"criteria": "the answer is returned; no objective checker exists for this task (unverified)",
            "checks": [{"kind": "review", "spec": "majority vote over the candidates"}], "level": "unverified"}


def _find_run(wb, key):
    for r in wb.runs():
        if r["goal"] == key:
            yield r


def solve(wb, key, entry, item, gen, answer_key, budget_tokens, budget_s, timeout=60):
    """key: unique id of (pre-registration, arm, task, item). gen(i, seed, temperature) -> {text, finish,
    completion_tokens, prompt_tokens, ...}. answer_key(text) -> hashable or None (for majority).
    Returns the record: selected text + candidates + checker results + journal ids."""
    mode = entry["mode"]
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    # crash recovery: a finished run is the answer; an open one was interrupted, so it is cancelled and redone
    for r in _find_run(wb, key):
        if r["state"] in ("done", "failed") and r.get("result_artifact"):
            rec = json.loads(wb.read_artifact(r["run_id"], r["result_artifact"]))
            rec["resumed"] = True
            return rec
        if r["state"] not in ("done", "failed", "cancelled"):
            wb.finish_run(r["run_id"], "cancelled", "process restarted: redone in a new run", act=RUNTIME)
    k = int(entry.get("k", 1))
    temp = float(entry.get("temperature", 0.7))
    run, root = wb.create_run(key, acceptance=_acceptance(entry), act=RUNTIME,
                              limits={"max_tokens": budget_tokens, "max_task_tokens": budget_tokens,
                                      "max_runtime_s": budget_s, "max_attempts": 1, "max_tasks": 1})
    wb.start(run, root, act=RUNTIME)
    wb.begin_attempt(run, root, f"{mode} k={k} T={temp} checker={entry.get('checker')}", act=RUNTIME)
    cands, budget_stop = [], None

    def one(i):
        seed = 1 if i == 0 and mode == "until_pass" else 1000 * i + 1
        t = 0.0 if (k == 1 or (mode == "until_pass" and i == 0)) else temp
        g = gen(i, seed, t)
        g.update(index=i, seed=seed, temperature=t)
        return g

    def record(g):
        wb.record_model_call(run, root, new_id("req_q"), g.get("prompt_tokens", 0), g.get("completion_tokens", 0),
                             g.get("finish"), act=RUNTIME)
        g["artifact"] = wb.write_artifact(run, root, f"cand/{g['index']}.txt", g.get("text") or "", act=RUNTIME)
        if entry.get("checker"):
            g["check"] = check_candidate(entry["checker"], item, g.get("text") or "", timeout)
        cands.append(g)

    if mode == "until_pass":
        for i in range(k):
            b = wb.budget(run, root)
            if b["exhausted"] or b["seconds_left"] <= 0:
                budget_stop = b["exhausted"] or ["max_runtime_s"]
                break
            record(one(i))
            if cands[-1]["check"]["passed"]:
                break
    else:
        n = 1 if mode == "single" else k
        with ThreadPoolExecutor(n) as ex:
            gs = list(ex.map(one, range(n)))
        for g in gs:
            record(g)
        b = wb.budget(run, root)
        budget_stop = b["exhausted"] or None

    keys = [answer_key(c.get("text") or "") for c in cands]
    votes = Counter(x for x in keys if x is not None)
    top = votes.most_common(1)[0][0] if votes else None
    maj = next((i for i, x in enumerate(keys) if x == top), 0) if cands else None
    passed = [i for i, c in enumerate(cands) if c.get("check", {}).get("passed")]
    if entry.get("checker"):
        pick = next((i for i in passed if top is not None and keys[i] == top), passed[0]) if passed else maj
        verified = bool(passed)
    else:
        pick, verified = maj, False
    chosen = cands[pick] if pick is not None and cands else {"text": "", "finish": "none"}
    claim = "solved" if (verified or not entry.get("checker")) and cands else "unsolved"
    wb.finish_attempt(run, root, claim, f"{len(cands)} candidates, {len(passed)} passed the checker, picked "
                      f"{pick}", act=RUNTIME)
    if entry.get("checker"):
        if verified:   # the journal accepts 'verified' only with the sandbox runner's evidence for check.py
            wb.evaluate(run, root, True, "verified", [dict(cands[pick]["check"], name="check.py")], "runtime",
                        act=RUNTIME)
    else:
        share = votes.most_common(1)[0][1] / len(cands) if votes and cands else 0.0
        wb.evaluate(run, root, True, "unverified", [{"name": "majority vote", "kind": "review", "passed": True,
                                                      "detail": f"vote share {share:.2f} of {len(cands)}"}],
                    "runtime", act=RUNTIME)
    result = {
        "key": key, "run_id": run, "mode": mode, "k": k, "text": chosen.get("text") or "",
        "finish": chosen.get("finish"), "picked": pick, "verified": verified,
        "none_passed": bool(entry.get("checker")) and not verified,
        "budget_stop": budget_stop,
        "vote_share": round(votes[top] / len(cands), 3) if votes and cands else 0.0,
        "completion_tokens": sum(c.get("completion_tokens", 0) for c in cands),
        "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in cands),
        "candidates": [{kk: c.get(kk) for kk in ("index", "seed", "temperature", "finish", "completion_tokens",
                                                 "prompt_tokens", "tool_calls", "repairs", "reused_from", "text")}
                       | ({"check_passed": c["check"]["passed"], "check_score": c["check"]["score"],
                           "check_runner": c["check"]["evidence"].get("runner")} if "check" in c else {})
                       for c in cands],
    }
    body = json.dumps(result, ensure_ascii=False)
    art = "result.json"
    wb.write_artifact(run, root, art, body, kind="result", act=RUNTIME)
    if verified or not entry.get("checker"):
        wb.complete(run, root, f"picked candidate {pick}", act=RUNTIME)
        wb.finish_run(run, "done", f"picked {pick}", result_artifact=art, act=RUNTIME)
    else:
        wb.diagnose(run, root, "boundary", f"no candidate of {len(cands)} passed the checker"
                    + (f" (budget: {budget_stop})" if budget_stop else ""), boundary="capability", act=RUNTIME)
        wb.fail(run, root, "none passed", reason_kind="boundary", act=RUNTIME)
        wb.finish_run(run, "failed", "none passed", result_artifact=art, act=RUNTIME)
    result["result_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    return result
