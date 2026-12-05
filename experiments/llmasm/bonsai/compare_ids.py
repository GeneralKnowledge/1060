#!/usr/bin/env python3
"""Compare our greedy ids with llama.cpp's (llama-server /completion JSON with n_probs >= 2).
Passes if the sequences are identical, or if they first differ at a near-tie: our token is
llama.cpp's runner-up there and its top-2 log-probability gap is below --tie (default 0.1 nats).
After a near-tie the continuations legitimately diverge, so later positions are not compared.
Usage: compare_ids.py OUR_IDS LLAMA_JSON [--tie 0.1]"""
import argparse, json, sys

ap = argparse.ArgumentParser()
ap.add_argument("ours"); ap.add_argument("llama_json"); ap.add_argument("--tie", type=float, default=0.1)
a = ap.parse_args()
ours = [int(x) for x in a.ours.split(",") if x.strip()]
probs = json.load(open(a.llama_json)).get("completion_probabilities", [])
ref = [p["id"] for p in probs]
if not ours or len(ours) != len(ref):
    print(f"INCOMPLETE: ours {len(ours)} tokens, llama.cpp {len(ref)}"); sys.exit(1)
i = next((k for k, (x, y) in enumerate(zip(ours, ref)) if x != y), None)
if i is None:
    print(f"greedy tokens identical: {len(ours)}/{len(ref)}"); sys.exit(0)
tops = probs[i].get("top_logprobs") or []
gap = tops[0]["logprob"] - tops[1]["logprob"] if len(tops) >= 2 else float("inf")
second = tops[1]["id"] if len(tops) >= 2 else None
if ours[i] == second and gap < a.tie:
    print(f"greedy tokens identical for {i}/{len(ref)}, then a near-tie at position {i}: ours {ours[i]} = llama.cpp's "
          f"runner-up, top-2 gap {gap:.4f} nats (< {a.tie}); later tokens diverge as expected")
    sys.exit(0)
print(f"MISMATCH at position {i}: ours {ours[i]}, llama.cpp {ref[i]} (runner-up {second}, gap {gap:.4f} nats)")
sys.exit(1)
