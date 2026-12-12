#!/usr/bin/env python3
"""Host-RAM state tier probe (ASPILL): time to park an idle agent's recurrent state + K/V of n positions in pinned host
memory and bring it back, vs rebuilding it by prefill. 9B, 2 agents x 8K, contiguous K/V; ~1 min.
    python3 spill_probe.py --model 9B.gguf [--engine CMD]"""
import argparse, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agent_scheduler_bench as B   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--engine", default="")
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--out", default="/tmp")
a = ap.parse_args()
E = B.Engine(types.SimpleNamespace(engine=a.engine, model=a.model, ctx=a.ctx, out=a.out), 2, {"BONSAI_AGENT_CKPT": "0"})
rows = []
for nt in (0, 1024, 4096, a.ctx):
    r = E.ask(f"ASPILL 0 {nt}", "OK spill")
    print(r, flush=True)
    rows.append(r)
E.close()
bad = [r for r in rows if not r.startswith("OK spill") or "roundtrip ok" not in r]
print(f"RESULT: {'FAIL' if bad else 'DONE'} (spill probe)")
