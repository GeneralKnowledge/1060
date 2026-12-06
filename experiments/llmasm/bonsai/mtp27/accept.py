#!/usr/bin/env python3
"""Ask a running llama-server (PrismML fork, --spec-type draft-mtp) a few greedy questions and report the MTP
draft acceptance (timings.draft_n / draft_n_accepted) per prompt and in total. Writes JSONL to --out.

    python3 accept.py --port 8191 --label n2 --out runs.jsonl [--max-tokens 128]
"""
import argparse, json, time, urllib.request

PROMPTS = [
    ("gsm8k", "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market? Think step by step and end with 'Answer: <number>'."),
    ("gsm8k", "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take? Think step by step and end with 'Answer: <number>'."),
    ("chat", "Explain in a few short paragraphs why the sky is blue and why sunsets are red, for a curious twelve-year-old."),
    ("code", "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals given as a list of (start, end) tuples and returns them sorted. Include a short docstring and two doctest examples."),
]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8191); ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--max-tokens", type=int, default=128)
    a = ap.parse_args()
    tot_d = tot_a = 0; tot_n = 0; tot_t = 0.0
    with open(a.out, "a") as f:
        for cat, q in PROMPTS:
            body = {"messages": [{"role": "user", "content": q}], "max_tokens": a.max_tokens, "temperature": 0, "top_k": 1,
                    "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
            t0 = time.time()
            r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                          data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=1800))
            tm = r.get("timings", {}); dn, da = tm.get("draft_n"), tm.get("draft_n_accepted")
            text = r["choices"][0]["message"].get("content") or ""
            rec = {"label": a.label, "cat": cat, "wall_s": round(time.time() - t0, 2), "predicted_n": tm.get("predicted_n"),
                   "predicted_per_second": tm.get("predicted_per_second"), "draft_n": dn, "draft_n_accepted": da, "text": text}
            f.write(json.dumps(rec) + "\n")
            acc = f"{da}/{dn} = {100 * da / dn:.0f}%" if dn else "no drafts reported"
            print(f"  [{a.label}] {cat:6s} {tm.get('predicted_n')} tokens, {tm.get('predicted_per_second', 0):.2f} tok/s, accepted {acc}; text: {text[:70]!r}", flush=True)
            if dn: tot_d += dn; tot_a += da
            tot_n += tm.get("predicted_n") or 0; tot_t += (tm.get("predicted_ms") or 0) / 1000
    if tot_d:
        print(f"ACCEPTANCE [{a.label}]: {tot_a}/{tot_d} = {100 * tot_a / tot_d:.1f}% of drafted tokens; {tot_n} tokens at {tot_n / max(tot_t, 1e-9):.2f} tok/s overall")
    else:
        print(f"ACCEPTANCE [{a.label}]: no draft counts in the server timings ({tot_n} tokens at {tot_n / max(tot_t, 1e-9):.2f} tok/s)")

if __name__ == "__main__":
    main()
