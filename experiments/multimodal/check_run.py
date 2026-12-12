#!/usr/bin/env python3
"""Score a scripted run (assistant.py script output, one JSON line per turn) and print a summary.

    python3 check_run.py turns.jsonl memory.json

Two kinds of checks, reported separately so a weak model is not mistaken for broken plumbing:
  plumbing  did the information get where it has to go: speech recognised (word overlap with what was said),
            the picture described, an explicit "remember that" saved, the right fact recalled into the prompt
            of the new conversation. These decide the exit status.
  model     what the language model made of it: the reply mentions the expected thing, and the facts the model
            extracted itself (not the verbatim explicit copy) hold the expected words. Keyword checks, lenient.
"""
import json
import re
import sys


def wset(t):
    return set(re.findall(r"[a-z0-9]+", (t or "").lower()))


def main():
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip().startswith("{")]
    mem = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else []
    extracted = " ".join(f["text"] for f in mem if f.get("source") != "explicit").lower()
    explicit = " ".join(f["text"] for f in mem if f.get("source") == "explicit").lower()
    plumb_ok, model_n, model_ok = True, 0, 0
    for r in rows:
        e, reply = r.get("expect") or {}, (r["reply"] or "").lower()
        plumb, model = [], []
        if r.get("said"):
            a, b = wset(r["said"]), wset(r.get("heard"))
            ov = len(a & b) / max(1, len(a))
            plumb.append((f"speech recognised ({ov:.0%} of words)", ov >= 0.8))
        if r.get("had_image"):
            plumb.append(("picture described", bool(r.get("observation"))))
        if "any" in e:
            model.append(("reply mentions one of " + "/".join(e["any"]), any(w in reply for w in e["any"])))
        if "memory_any" in e:
            if re.search(r"remember (this|that)|please remember", r.get("heard") or "", re.I):
                plumb.append(("explicit request saved verbatim", any(w in explicit for w in e["memory_any"])))
            model.append(("9B-extracted facts hold one of " + "/".join(e["memory_any"]),
                          any(w in extracted for w in e["memory_any"])))
        if e.get("recall_any"):
            rec = " ".join(r.get("recalled") or []).lower()
            plumb.append(("memory recalled into the prompt: " + "/".join(e["recall_any"]),
                          any(w in rec for w in e["recall_any"])))
        p_ok = all(c[1] for c in plumb)
        plumb_ok &= p_ok
        model_n += len(model)
        model_ok += sum(1 for c in model if c[1])
        tm = r["timings"]
        print(f"turn {r['turn']}: plumbing {'PASS' if p_ok else 'FAIL'}, model {sum(c[1] for c in model)}/{len(model)}")
        if r.get("heard"):
            print(f"  heard:    {r['heard']}")
        if r.get("observation"):
            print(f"  saw:      {r['observation'][:300]}")
        print(f"  reply:    {r['reply'][:400]}")
        if r.get("recalled"):
            print(f"  recalled: {r['recalled']}")
        if r.get("remembered"):
            print(f"  new facts: {r['remembered']}")
        for name, good in plumb:
            print(f"  [{'ok' if good else 'MISS'}] plumbing: {name}")
        for name, good in model:
            print(f"  [{'ok' if good else 'MISS'}] model: {name}")
        keys = ("asr_s", "asr_cold", "vision_s", "vision_device", "llm_ttft_s", "llm_total_s", "first_audio_s",
                "tts_s", "reply_audio_s", "turn_s", "memory_s")
        print("  timings: " + ", ".join(f"{k}={tm[k]}" for k in keys if k in tm))
        print("  (first_audio_s = first sentence synthesised, from the start of the turn; this script does not play audio)")
    print(f"memory: {len(mem)} facts")
    for f in mem:
        print(f"  - [{f.get('source', '?')}] {f['text']}")
    ok = plumb_ok and bool(rows)
    print(f"RESULT plumbing {'PASS' if ok else 'FAIL'}; model checks {model_ok}/{model_n} ({len(rows)} turns)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
