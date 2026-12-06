#!/usr/bin/env python3
"""Isolate the two first-run failures. Uses serve_check's engine driver. Steps (same prompt as run_serve.sh):
 1 G 24 cold; 2 S 24 cold with a pass trace (BONSAI_SV_DEBUG); 3 checkpoint reuse after G only vs cold;
 4 does an S run change a later G run from the checkpoint (KV corruption)?"""
import os, sys
from serve_check import Eng, same
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--mtp", default=""); ap.add_argument("--nd", type=int, default=2)
ap.add_argument("--ctx", type=int, default=4096); ap.add_argument("--toks"); a = ap.parse_args()
os.environ.setdefault("BONSAI_SV_DEBUG", "5")
P = [int(x) for x in a.toks.split(",")]; Q = [13048, 3405, 30, 198]
e = Eng(a)
def reset(): e.tx("RESET"); e.rd()
print("== 1 greedy G, cold", flush=True)
e.seq(P); g, _ = e.gen("G", 24); print("G ids", g, flush=True)
print("== 2 host-picked greedy S, cold", flush=True)
reset(); e.seq(P); s, _ = e.gen("S", 24); print("S ids", s, flush=True)
print("RESULT S vs G identical for", same(g, s)[0], "of", len(g), flush=True)
os.environ["BONSAI_SV_DEBUG"] = "0"
print("== 3 checkpoint reuse after G only", flush=True)
reset(); e.seq(P); g2, _ = e.gen("G", 48)
C = P + g2[:20] + Q
r, how = e.seq(C); gc, _ = e.gen("G", 16)
reset(); e.seq(C); gd, _ = e.gen("G", 16)
print(f"RESULT checkpoint reuse ({r} {how}) vs cold identical for {same(gc, gd)[0]} of {len(gd)}", flush=True)
print("== 4 S run, then G from the checkpoint vs cold G", flush=True)
reset(); e.seq(P); e.gen("S", 24)
r, how = e.seq(P); g4, _ = e.gen("G", 24)
print(f"RESULT G after S via checkpoint ({r} {how}) vs cold G identical for {same(g, g4)[0]} of {len(g)}", flush=True)
reset(); e.seq(P); e.gen("G", 24)
r, how = e.seq(P); g5, _ = e.gen("G", 24)
print(f"RESULT G after G via checkpoint ({r} {how}) vs cold G identical for {same(g, g5)[0]} of {len(g)}", flush=True)
e.tx("QUIT")
