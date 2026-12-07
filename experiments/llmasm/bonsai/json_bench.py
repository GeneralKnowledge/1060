#!/usr/bin/env python3
"""JSON-schema (constrained) decoding speed and identity: the same greedy requests with response_format
json_schema against one running server; writes one JSON line per request.

    python3 json_bench.py --url http://127.0.0.1:8099 --label ours-C --reps 2 --out runs.jsonl

The requests are coding-agent steps like experiments/agent (EDIT_SCHEMA): a task, the file read back with line
numbers, then "write the tests" / "make the first edit" (long JSON strings), plus two short schemas with number
enums. Prompts are 1K-6K tokens. Compare labels with --compare runs.jsonl: tok/s medians and identical texts.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

AGENT = Path(__file__).resolve().parents[2] / "agent"
sys.path.insert(0, str(AGENT))


def requests():
    from agent_bench import EDIT_SCHEMA, EDIT_SYSTEM
    from codebase_tasks import ARRAYS_SPEC, ENUMS_SPEC, SEED_TESTS, seed_module
    numbered = "\n".join(f"{i + 1:4d}  {ln}" for i, ln in enumerate(seed_module().splitlines()))
    rf = {"type": "json_schema", "json_schema": {"name": "action", "schema": EDIT_SCHEMA}}
    out = []
    for name, spec in (("arrays", ARRAYS_SPEC), ("enums", ENUMS_SPEC)):
        base = [{"role": "system", "content": EDIT_SYSTEM}, {"role": "user", "content": spec},
                {"role": "assistant", "content": json.dumps({"thought": "Read the code first.", "action": "read",
                                                             "path": "json_constraint.py", "old": "", "content": ""})},
                {"role": "user", "content": numbered}]
        out.append((f"{name}-first-step", base, rf, 1200))
        out.append((f"{name}-write-tests", base + [
            {"role": "assistant", "content": json.dumps({"thought": "Look at the existing tests.", "action": "read",
                                                         "path": "test_json_constraint.py", "old": "", "content": ""})},
            {"role": "user", "content": SEED_TESTS + "\nNow write test_new.py with unittest tests for the change (action write)."}],
            rf, 1500))
    nums = {"type": "object", "properties": {"severity": {"enum": [1, 2, 3, 5, 8]}, "ok": {"type": "boolean"},
                                             "reason": {"type": "string", "maxLength": 300}},
            "required": ["severity", "ok", "reason"]}
    out.append(("short-enum", [{"role": "user", "content": "Rate how risky it is to rewrite a JSON parser in assembly, "
                                                           "as JSON with severity, ok and a reason."}],
                {"type": "json_schema", "json_schema": {"name": "r", "schema": nums}}, 300))
    lst = {"type": "object", "properties": {"steps": {"type": "array", "items": {"type": "string", "maxLength": 120},
                                                      "minItems": 3, "maxItems": 8}}, "required": ["steps"]}
    out.append(("short-list", [{"role": "user", "content": "List the steps to profile a slow Python function, as JSON."}],
                {"type": "json_schema", "json_schema": {"name": "s", "schema": lst}}, 600))
    return out


def post(url, body, timeout=1200):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run(a):
    with open(a.out, "a") as fo:
        for rep in range(a.reps):
            for name, msgs, rf, mx in requests():
                body = {"messages": msgs, "temperature": 0, "seed": 1, "max_tokens": mx, "cache_prompt": True,
                        "chat_template_kwargs": {"enable_thinking": False}}
                if not a.no_schema:
                    body["response_format"] = rf
                t0 = time.time()
                r = post(a.url, body)
                wall = time.time() - t0
                tm = r.get("timings", {})
                txt = r["choices"][0]["message"].get("content") or ""
                pn, gn = tm.get("predicted_n") or 0, tm.get("predicted_ms") or 0
                rec = {"label": a.label, "rep": rep, "req": name, "text": txt, "n": pn,
                       "tok_s": round(pn / gn * 1e3, 2) if gn else None, "prompt_n": tm.get("prompt_n"),
                       "cache_n": tm.get("cache_n"), "draft_n": tm.get("draft_n"),
                       "draft_acc": tm.get("draft_n_accepted"), "wall_s": round(wall, 2),
                       "finish": r["choices"][0].get("finish_reason")}
                try:
                    json.loads(txt)
                    rec["valid_json"] = True
                except ValueError:
                    rec["valid_json"] = False
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
                print(f"{a.label} rep {rep} {name}: {pn} tok, {rec['tok_s']} tok/s, prompt {rec['prompt_n']} "
                      f"(cached {rec['cache_n']}), json {'ok' if rec['valid_json'] else 'BAD'}, {rec['finish']}", flush=True)


def compare(path, ref):
    rows = [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]
    labels = list(dict.fromkeys(r["label"] for r in rows))
    reqs = list(dict.fromkeys(r["req"] for r in rows))
    by = {}
    for r in rows:
        by.setdefault((r["label"], r["req"]), []).append(r)
    print("tok/s (median over reps) per request; total = all tokens / all decode time over the last rep")
    print(f"{'request':22s}" + "".join(f"{lb:>16s}" for lb in labels))
    for q in reqs:
        print(f"{q:22s}" + "".join(f"{statistics.median([x['tok_s'] or 0 for x in by.get((lb, q), [{'tok_s': 0}])]):16.1f}"
                                   for lb in labels))
    for lb in labels:
        last = [x for x in rows if x["label"] == lb and x["rep"] == max(y["rep"] for y in rows if y["label"] == lb)]
        n = sum(x["n"] for x in last)
        t = sum(x["n"] / x["tok_s"] for x in last if x["tok_s"])
        acc = sum(x["draft_acc"] or 0 for x in last) / max(sum(x["draft_n"] or 0 for x in last), 1)
        bad = sum(not x["valid_json"] for x in last)
        empty = sum(not x["text"].strip() for x in last)
        if empty:
            print(f"  FAIL {lb}: {empty} empty replies")
        print(f"  {lb}: {n} tokens, {n / t if t else 0:.1f} tok/s overall, draft accept {acc:.3f}, invalid JSON {bad}/{len(last)}")
    if ref:
        for lb in labels:
            if lb == ref or lb.endswith("noschema"):
                continue
            same = diff = 0
            for q in reqs:
                a, b = by.get((ref, q)), by.get((lb, q))
                if not a or not b:
                    continue
                if a[0]["text"] == b[0]["text"]:
                    same += 1
                else:
                    diff += 1
                    k = next((i for i, (x, y) in enumerate(zip(a[0]["text"], b[0]["text"])) if x != y),
                             min(len(a[0]["text"]), len(b[0]["text"])))
                    print(f"  {lb} vs {ref}: {q} differs at char {k}/{len(a[0]['text'])}: "
                          f"{a[0]['text'][max(k - 30, 0):k + 30]!r} vs {b[0]['text'][max(k - 30, 0):k + 30]!r}")
            print(f"  {lb} vs {ref}: {same} identical, {diff} different")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--label")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--no-schema", action="store_true", help="same requests without response_format (reference)")
    ap.add_argument("--compare", help="runs.jsonl to summarise")
    ap.add_argument("--ref", help="label whose texts the others must match")
    a = ap.parse_args()
    if a.compare:
        compare(a.compare, a.ref)
    else:
        run(a)
