#!/usr/bin/env python3
"""Score a scripted run (assistant.py script output, one JSON line per turn) and print a summary.

    python3 check_run.py turns.jsonl memory.json
Checks are lenient keyword checks (a small model's wording varies); they say whether the plumbing carried the
information through (picture -> answer, speech -> answer, history, long-term memory), not answer quality.
"""
import json
import sys


def main():
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip().startswith("{")]
    mem = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else []
    mem_text = " ".join(f["text"] for f in mem).lower()
    ok_all = True
    for r in rows:
        e, reply = r.get("expect") or {}, (r["reply"] or "").lower()
        checks = []
        if "any" in e:
            checks.append(("reply mentions one of " + "/".join(e["any"]), any(w in reply for w in e["any"])))
        if "memory_any" in e:
            checks.append(("memory holds one of " + "/".join(e["memory_any"]), any(w in mem_text for w in e["memory_any"])))
        ok = all(c[1] for c in checks)
        ok_all &= ok
        tm = r["timings"]
        print(f"turn {r['turn']}: {'PASS' if ok else 'FAIL'}")
        if r.get("heard"):
            print(f"  heard:    {r['heard']}")
        if r.get("observation"):
            print(f"  saw:      {r['observation'][:300]}")
        print(f"  reply:    {r['reply'][:400]}")
        if r.get("recalled"):
            print(f"  recalled: {r['recalled']}")
        if r.get("remembered"):
            print(f"  new facts: {r['remembered']}")
        for name, good in checks:
            print(f"  [{'ok' if good else 'MISS'}] {name}")
        keys = ("asr_s", "vision_s", "vision_device", "llm_ttft_s", "llm_total_s", "first_audio_s", "tts_s",
                "reply_audio_s", "turn_s", "memory_s")
        print("  timings: " + ", ".join(f"{k}={tm[k]}" for k in keys if k in tm))
    print(f"memory: {len(mem)} facts")
    for f in mem:
        print("  -", f["text"])
    print("RESULT", "PASS" if ok_all and rows else "FAIL", f"({sum(1 for _ in rows)} turns)")
    return 0 if ok_all and rows else 1


if __name__ == "__main__":
    sys.exit(main())
