#!/usr/bin/env python3
"""Track 1: generating a correct answer vs selecting it. For an arm run with --samples k (temperature > 0):

  oracle@k    some candidate is correct (pass@k): what perfect selection would reach
  first       candidate 0 alone (pass@1 at this temperature)
  majority@k  the most common final answer (code: the most common output on the VISIBLE example input)
  verifier@k  an independent check picks: ZebraLogic = most clues satisfied (zebra_check, no gold, no model);
              MBPP+ = passes the visible example test (heuristic: it cannot prove correctness); ties -> majority
  gap         oracle - selected: correct answers generated but not picked

  python selection.py --items DIR --private ~/capability-private/RUN --arm K0-s8 [--out runs/RUN]
The hidden graders only score the chosen candidate; they never take part in choosing.
"""
import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks  # noqa: E402
import zebra_check  # noqa: E402


def answer_key(name, it, text):
    """Normalised final answer for voting (None = no answer)."""
    if name == "gsm8k":
        v = tasks.numeric_answer(text)
        return None if v is None else round(v, 6)
    if name == "math500":
        b = tasks.last_boxed(text)
        return tasks.math_normalize(b) if b is not None else None
    if name.startswith("mmlupro"):
        m = tasks.MC_RE.findall(text)
        return m[-1] if m else None
    if name == "zebra":
        g = zebra_grid(text)
        if not isinstance(g, dict):
            return None
        return json.dumps({h: {k.lower(): str(v).lower() for k, v in (row or {}).items()} if isinstance(row, dict) else None
                           for h, row in sorted(g.items())}, sort_keys=True)
    if name == "hotpot":
        i = text.rfind("Answer:")
        return tasks._norm_ans(text[i + 7:].strip().splitlines()[0]) if i >= 0 and text[i + 7:].strip() else None
    if name == "trivia":
        return tasks._norm_ans(text.strip().splitlines()[0]) if text.strip() else None
    if name == "mbppplus":
        return visible_output(it, tasks.extract_code(text))
    return text.strip()


def zebra_grid(text):
    import re
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    for b in reversed(blocks or [text[text.find("{"):text.rfind("}") + 1]]):
        try:
            g = json.loads(b)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(g, dict) and isinstance(g.get("solution"), dict):
            g = g["solution"]
        return g
    return None


def visible_output(it, code):
    """repr of the visible example's left-hand side, e.g. similar_elements((3,4,5,6),(5,7,4,10)) -> its value."""
    try:
        t = ast.parse(it["test_list"][0]).body[0]
        expr = ast.unparse(t.test.left if isinstance(t.test, ast.Compare) else t.test)
    except Exception:  # noqa: BLE001
        return None
    imports = "\n".join(it.get("test_imports") or [])
    rc, out, _ = tasks.exec_python(f"{imports}\n{code}\n\nprint(repr({expr}))\n", timeout=20)
    return out.strip()[-500:] if rc == 0 and out.strip() else None


def verify(name, it, text, pz=None):
    """Independent score of one candidate (higher is better), or None when the task has no verifier."""
    if name == "zebra":
        g = zebra_grid(text)
        if not isinstance(g, dict):
            return 0.0
        ok, tot, valid = zebra_check.check(pz, g)
        return ok / max(1, tot) + (1.0 if valid and ok == tot else 0.0)
    if name == "mbppplus":
        code = tasks.extract_code(text)
        imports = "\n".join(it.get("test_imports") or [])
        ok, _ = tasks.run_python(imports + "\n" + code + "\n\n" + it["test_list"][0] + "\n", timeout=20)
        return 1.0 if ok else 0.0
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--private", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--tier", default="dev")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ok, why = tasks.sandbox_check()      # candidate code runs only inside a working bubblewrap sandbox
    if not ok:
        sys.exit(f"STOP: no working sandbox ({why})")
    priv = Path(a.private).expanduser()
    recs = defaultdict(dict)
    for line in open(priv / f"gen_{a.arm}.jsonl"):
        r = json.loads(line)
        recs[(r["task"], r["id"])][r["sample"]] = r      # newest record per sample wins
    pool = "dev" if a.tier == "dev" else "eval"
    items = {}
    for name in {t for t, _ in recs}:
        for line in open(Path(a.items) / f"{name}.{pool}.jsonl"):
            it = json.loads(line)
            items[(name, it["id"])] = it
    res = defaultdict(lambda: Counter())
    toks = Counter()
    for (name, iid), samples in sorted(recs.items()):
        it = items[(name, iid)]
        cands = [samples[s] for s in sorted(samples)]
        ok = [bool(tasks.TASKS[name][1](it, c["text"])["ok"]) for c in cands]
        keys = [answer_key(name, it, c["text"]) for c in cands]
        votes = Counter(k for k in keys if k is not None)
        maj = None
        if votes:
            top = votes.most_common(1)[0][0]
            maj = next(i for i, k in enumerate(keys) if k == top)
        pz = zebra_check.parse(it["puzzle"], it["solution"]["header"]) if name == "zebra" else None
        ver = [verify(name, it, c["text"], pz) for c in cands]
        vsel = None
        if ver[0] is not None:
            best = max(ver)
            tied = [i for i, v in enumerate(ver) if v == best]
            vsel = next((i for i in tied if maj is not None and keys[i] == keys[maj]), tied[0])
        c = res[name]
        c["n"] += 1
        c["k"] = max(c["k"], len(cands))
        c["oracle"] += any(ok)
        c["first"] += ok[0]
        c["majority"] += maj is not None and ok[maj]
        c["correct_candidates"] += sum(ok)
        if vsel is not None:
            c["verifier"] += ok[vsel]
            c["has_verifier"] = 1
        toks[name] += sum(x.get("completion_tokens", 0) for x in cands)
    lines = ["| task | n | k | first (pass@1) | majority@k | verifier@k | oracle (pass@k) | lost to selection | "
             "correct candidates | tokens per item |", "|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for name, c in res.items():
        n = c["n"]
        sel = c["verifier"] if c["has_verifier"] else c["majority"]
        summary[name] = {k: c[k] for k in c} | {"tokens": toks[name]}

        def p(x):
            return f"{100 * x / n:.1f}"
        lines.append(f"| {name} | {n} | {c['k']} | {p(c['first'])} | {p(c['majority'])} | "
                     f"{p(c['verifier']) if c['has_verifier'] else 'none'} | {p(c['oracle'])} | {p(c['oracle'] - sel)} | "
                     f"{100 * c['correct_candidates'] / (n * c['k']):.1f}% | {toks[name] // n} |")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        Path(a.out, f"selection_{a.arm}.json").write_text(json.dumps(summary, indent=1))
        Path(a.out, f"SELECTION_{a.arm}.md").write_text(f"# Selection, arm {a.arm}\n\n{txt}\n")


if __name__ == "__main__":
    main()
