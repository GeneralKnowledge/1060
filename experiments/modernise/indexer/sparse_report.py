#!/usr/bin/env python3
"""Answer agreement for the sparse-decode configs: dense answer vs each selector x budget, per prompt.
Usage: sparse_report.py MODEL DUMPDIR PROMPTS.json"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "llmasm", "bonsai"))
import serve  # noqa: E402

tok = serve.Tokenizer(serve.gguf_meta(sys.argv[1]))
P = json.load(open(sys.argv[3]))
rows = {}
for it in P["items"]:
    f = os.path.join(sys.argv[2], it["name"], "sparse.jsonl")
    if not os.path.exists(f):
        continue
    recs = [json.loads(l) for l in open(f)]
    dense = next(r for r in recs if r["cfg"] == "dense")["ids"]
    clean = lambda ids: tok.decode([i for i in ids if i < 248000]).strip()
    dtext = clean(dense)
    print(f"\n## {it['name']} ({it['tokens']} tokens); dense answer: {dtext[:160]!r}")
    for r in recs:
        t = clean(r["ids"])
        same = r["ids"] == dense
        k = next((i for i, (x, y) in enumerate(zip(r["ids"], dense)) if x != y), None)
        hits = [a for a in it["answers"] if a.lower() in t.lower()]
        rows.setdefault(it["name"], {})[r["cfg"]] = dict(identical=same, first_diff=k, answers=f"{len(hits)}/{len(it['answers'])}")
        print(f"  {r['cfg']:13s} {'IDENTICAL' if same else 'differs@' + str(k):12s} answers {len(hits)}/{len(it['answers'])}  {'' if same else repr(t[:120])}")
json.dump(rows, open(os.path.join(sys.argv[2], "sparse_summary.json"), "w"), indent=1)
