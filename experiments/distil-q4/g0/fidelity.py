#!/usr/bin/env python3
"""G0 teacher fidelity: do Qwen4's 2-bit (IQ2_XXS) next-token distributions match its 4-bit (Q4_K_XL) ones?

The distillation plan stores the teacher's top-k log-probs.  If those come from the cheap 2-bit teacher, they must
be close to a better quant's.  Two steps against a running llama-server (stock llama.cpp /completion API):

  dump   (2-bit server)  for N dev prompts: chat-template + tokenize, greedy-generate G tokens with n_probs=K,
                         store prompt ids, generated ids and the top-K (id, logprob) at every position
  score  (4-bit server)  teacher-force the same sequences: at each position ask for one token with n_probs=K on the
                         exact prefix ids, store its top-K
  report                 top-1 agreement, 4-bit logprob of the 2-bit greedy token, and a KL estimate on the union
                         of both top-K sets (tokens missing from one side get that side's K-th logprob minus 1 nat,
                         then each side is renormalised over the union): KL(q4 || iq2), mean and p95 per position

Prompts: the capability benchmark's DEV items (never eval), mixed over tasks, thinking off.
python3 fidelity.py dump --url U --items DIR --out F.jsonl [--n 48 --gen 128 --k 20]
python3 fidelity.py score --url U --dump F.jsonl --out S.jsonl
python3 fidelity.py report --dump F.jsonl --score S.jsonl
"""
import argparse
import json
import math
import random
import time
import urllib.request
from pathlib import Path


def post(url, path, body, timeout=600):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception:  # noqa: BLE001
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def topk_of(entry):
    """One position of llama-server's completion_probabilities -> (chosen id, [(id, logprob)...])."""
    tops = entry.get("top_logprobs") or entry.get("top_probs") or []
    out = []
    for t in tops:
        lp = t.get("logprob")
        if lp is None and t.get("prob") is not None:
            lp = math.log(max(t["prob"], 1e-30))
        out.append((int(t["id"]), float(lp)))
    return int(entry.get("id", out[0][0] if out else -1)), out


def dev_prompts(items_dir, n, seed=0):
    rows = []
    for f in sorted(Path(items_dir).glob("*.dev.jsonl")):
        task = f.name.split(".")[0]
        with open(f) as fh:
            rows += [(task, json.loads(line)) for line in fh]
    random.Random(seed).shuffle(rows)
    # round-robin over tasks so every task is represented
    by = {}
    for t, it in rows:
        by.setdefault(t, []).append(it)
    out = []
    while len(out) < n and any(by.values()):
        for t in sorted(by):
            if by[t] and len(out) < n:
                out.append((t, by[t].pop()))
    return out


def cmd_dump(a):
    import tasks  # capability benchmark prompts (PYTHONPATH set by the caller)
    prompts = dev_prompts(a.items, a.n)
    with open(a.out, "w") as fo:
        for k, (task, it) in enumerate(prompts):
            msg = [{"role": "user", "content": tasks.TASKS[task][0](it)}]
            text = post(a.url, "/apply-template", {"messages": msg,
                                                   "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
            ids = post(a.url, "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
            r = post(a.url, "/completion", {"prompt": ids, "n_predict": a.gen, "n_probs": a.k, "temperature": 0,
                                            "top_k": 1, "cache_prompt": True, "return_tokens": True,
                                            "samplers": ["top_k"]})
            pos = [topk_of(e) for e in r.get("completion_probabilities", [])]
            gen = [p[0] for p in pos]
            fo.write(json.dumps({"task": task, "id": it["id"], "prompt_ids": ids, "gen": gen,
                                 "top": [p[1] for p in pos]}) + "\n")
            fo.flush()
            print(f"  dump {k + 1}/{len(prompts)} {task} {len(gen)} tokens", flush=True)


def cmd_score(a):
    rows = [json.loads(line) for line in open(a.dump)]
    done = set()
    if Path(a.out).exists():
        done = {(json.loads(line)["task"], json.loads(line)["id"]) for line in open(a.out)}
    with open(a.out, "a") as fo:
        for k, row in enumerate(rows):
            if (row["task"], row["id"]) in done:
                continue
            tops = []
            for p in range(len(row["gen"])):
                r = post(a.url, "/completion", {"prompt": row["prompt_ids"] + row["gen"][:p], "n_predict": 1,
                                                "n_probs": a.k, "temperature": 0, "top_k": 1, "cache_prompt": True,
                                                "samplers": ["top_k"]})
                cp = r.get("completion_probabilities", [])
                tops.append(topk_of(cp[0])[1] if cp else [])
            fo.write(json.dumps({"task": row["task"], "id": row["id"], "top": tops}) + "\n")
            fo.flush()
            print(f"  score {k + 1}/{len(rows)} {row['task']}", flush=True)


def kl_union(p_top, q_top):
    """KL(p || q) over the union of two top-K lists, with a floor for tokens one side did not list."""
    if not p_top or not q_top:
        return None
    pd, qd = dict(p_top), dict(q_top)
    pf, qf = min(pd.values()) - 1.0, min(qd.values()) - 1.0
    u = set(pd) | set(qd)
    pl = {t: pd.get(t, pf) for t in u}
    ql = {t: qd.get(t, qf) for t in u}
    zp = math.log(sum(math.exp(v) for v in pl.values()))
    zq = math.log(sum(math.exp(v) for v in ql.values()))
    return sum(math.exp(pl[t] - zp) * ((pl[t] - zp) - (ql[t] - zq)) for t in u)


def summarize(dump_rows, score_rows):
    sc = {(r["task"], r["id"]): r for r in score_rows}
    agree = n = 0
    kls, lp_gap = [], []
    per_task = {}
    for d in dump_rows:
        s = sc.get((d["task"], d["id"]))
        if not s:
            continue
        for p, (g, iq_top) in enumerate(zip(d["gen"], d["top"])):
            if p >= len(s["top"]) or not s["top"][p]:
                continue
            q4_top = s["top"][p]
            n += 1
            a1 = q4_top[0][0] == g
            agree += a1
            pt = per_task.setdefault(d["task"], [0, 0])
            pt[0] += a1
            pt[1] += 1
            kl = kl_union(q4_top, iq_top)
            if kl is not None:
                kls.append(kl)
            q4d = dict(q4_top)
            lp_gap.append(q4_top[0][1] - q4d.get(g, min(q4d.values()) - 1.0))
    kls.sort()
    return {"positions": n, "top1_agree": agree / n if n else None,
            "kl_mean": sum(kls) / len(kls) if kls else None,
            "kl_p95": kls[int(0.95 * (len(kls) - 1))] if kls else None,
            "q4_logprob_gap_mean": sum(lp_gap) / len(lp_gap) if lp_gap else None,
            "per_task_top1": {t: round(v[0] / v[1], 4) for t, v in sorted(per_task.items())}}


def cmd_report(a):
    d = [json.loads(line) for line in open(a.dump)]
    s = [json.loads(line) for line in open(a.score)]
    r = summarize(d, s)
    print(json.dumps(r, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--url", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--gen", type=int, default=128)
    p.add_argument("--k", type=int, default=20)
    p = sub.add_parser("score")
    p.add_argument("--url", required=True)
    p.add_argument("--dump", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=20)
    p = sub.add_parser("report")
    p.add_argument("--dump", required=True)
    p.add_argument("--score", required=True)
    p.add_argument("--json", default="")
    a = ap.parse_args()
    {"dump": cmd_dump, "score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
