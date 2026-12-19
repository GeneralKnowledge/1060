"""Compact view of a model transcript (RW_TRANSCRIPT jsonl): per call the conversation, the newest message and the reply.
Usage: python3 show_transcript.py <transcript.jsonl> [--chars 500]"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--chars", type=int, default=500)
a = ap.parse_args()
n = a.chars
for i, line in enumerate(open(a.path)):
    r = json.loads(line)
    last = r["messages"][-1]
    body = last.get("content") or json.dumps(last.get("tool_calls"))
    u = r.get("usage") or {}
    print(f"--- #{i} {r.get('conversation')} schema={r['schema']} tools={len(r['tools'])} finish={r['finish']} "
          f"prompt={u.get('prompt_tokens')} out={u.get('completion_tokens')} {r['ms']} ms")
    print(f"  LAST {last['role']}: {body[-n:]!r}")
    print(f"  REPLY: {(r['reply'] or '')[:n]!r}")
    if r.get("tool_calls"):
        print(f"  CALLS: {json.dumps(r['tool_calls'], ensure_ascii=False)[:n]}")
