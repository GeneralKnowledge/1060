#!/usr/bin/env python3
"""Asks a running llama-server the same greedy prompts and prints the answers' text, timing and the server's
speculative counters (/metrics), as JSON lines. Run once per server setting; compare.py reads the files.

    python3 mtp_check.py --url http://127.0.0.1:8188 --label mtp1 --out results.jsonl
"""
import argparse, json, time, urllib.request

PROMPTS = [
    ("short", "Why does the sky look blue during the day and red at sunset? Answer in three sentences."),
    ("list", "List five fruits, one per line, numbered 1 to 5, each in lower case with no other words."),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring."),
    ("story", "Write a short paragraph about a lighthouse keeper who finds a message in a bottle."),
]

def post(url, body):
    rq = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=1800) as r: return json.load(r)

def metrics(url):
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=30) as r: text = r.read().decode()
    except Exception: return {}
    out = {}
    for line in text.splitlines():
        if line.startswith("llamacpp:spec_decode") and " " in line:
            k, v = line.rsplit(" ", 1)
            try: out[k] = float(v)
            except ValueError: pass
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=160)
    a = ap.parse_args()
    with open(a.out, "a") as f:
        for name, prompt in PROMPTS:
            m0 = metrics(a.url); t0 = time.time()
            r = post(a.url + "/v1/chat/completions", {
                "messages": [{"role": "user", "content": prompt}], "max_tokens": a.n, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False})
            dt = time.time() - t0; m1 = metrics(a.url)
            tm = r.get("timings", {})
            rec = {"label": a.label, "prompt": name, "text": r["choices"][0]["message"]["content"], "seconds": round(dt, 2),
                   "predicted_n": tm.get("predicted_n"), "predicted_per_second": tm.get("predicted_per_second"),
                   "prompt_per_second": tm.get("prompt_per_second"),
                   "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
                   "metrics_delta": {k: m1[k] - m0.get(k, 0) for k in m1}}
            md = rec["metrics_delta"]   # this build's timings may not carry draft counts; /metrics does
            if rec["draft_n"] is None and "llamacpp:spec_decode_num_draft_tokens_total" in md:
                rec["draft_n"] = int(md["llamacpp:spec_decode_num_draft_tokens_total"])
                rec["draft_n_accepted"] = int(md.get("llamacpp:spec_decode_num_accepted_tokens_total", 0))
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"{a.label} {name}: {rec['predicted_n']} tokens, {rec['predicted_per_second']} tok/s, "
                  f"drafts {rec['draft_n']} accepted {rec['draft_n_accepted']}")

if __name__ == "__main__":
    main()
