#!/usr/bin/env python3
"""Where long-prompt time goes (30K TTFT: ours 148.5 s vs the fork with flash attention 131.6 s, 2026-12-07).

    python3 prefill_profile.py --model 9B-Q2_0.gguf [--mtp 9B-PQ2_0-MTP.gguf] [--lens 2048,8000,16000,30000]

For each prompt length (tune_check.notes_prompt, server defaults, ctx 32768, MTP ND 1 = the table's ours-nd1):
1. TTFT: RESET, SEQ, GEN G 1, wall time
2. PROF at that depth (BONSAI_SV_PROFILE=1): per-kernel GPU time of one full prefill pass (16 tokens) at position N
   (3 runs, medians), split into attention (q/k rope + tiled attention + combine), DeltaNet/conv, GEMMs and preps
Then a fit of TTFT(N) = a N + c N^2 and, from the profiles, how much of a 30K prompt is attention, i.e. the most a
better long-prompt attention could save. Prints PROFILE SUMMARY lines.
"""
import argparse
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve_check as sc                       # noqa: E402
from tune_check import notes_prompt            # noqa: E402

GROUPS = [("attention", re.compile(r"^k_(attn|qk_rope)")), ("deltanet+conv", re.compile(r"^k_(delta|conv|gnorm)")),
          ("gemm", re.compile(r"^k_(q2g|q2c|ptq1g|q4c|q8c)")), ("prep", re.compile(r"^k_prep")), ("other", re.compile(r"."))]


class ProfEng(sc.Eng):
    """keeps the engine's [prof] lines instead of only printing them"""
    def rd(self):
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise SystemExit(f"FAIL engine exited (code {self.p.poll()})")
            ln = ln.decode().rstrip("\n")
            if ln.startswith("["):
                if ln.startswith("[prof]"):
                    self.prof.append(ln)
                elif "FAIL" in ln:
                    print("  engine:", ln, flush=True)
                    raise SystemExit("FAIL engine error")
                continue
            return ln


def parse_prefill(lines):
    """[prof] lines -> (pass us, {kernel: us}) of the 'prefill pass' section"""
    tot, ker, on = None, {}, False
    for ln in lines:
        m = re.match(r"\[prof\] (.+?): (\d+) launches, (\d+) us", ln)
        if m:
            on = m.group(1) == "prefill pass"
            if on:
                tot = float(m.group(3))
            continue
        m = re.match(r"\[prof\]\s+(\S+)\s+x\s*(\d+)\s+(\d+) us", ln)
        if on and m:
            ker[m.group(1)] = float(m.group(3))
    return tot, ker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--nd", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--lens", default="2048,8000,16000,30000")
    a = ap.parse_args()
    lens = [int(x) for x in a.lens.split(",")]
    os.environ["BONSAI_SV_PROFILE"] = "1"
    e = ProfEng(argparse.Namespace(model=a.model, mtp=a.mtp, nd=a.nd, ctx=a.ctx))
    e.prof = []
    rows = []
    for n in lens:
        toks = notes_prompt(a.model, n)
        e.tx("RESET"); e.rd()
        t0 = time.time(); e.seq(toks); _, info = e.gen("G", 1); ttft = time.time() - t0
        e.prof = []
        e.tx("PROF"); r = e.rd()
        if not r.startswith("OK"):
            print("WARN prof:", r, flush=True)
        tot, ker = parse_prefill(e.prof)
        g = {k: 0.0 for k, _ in GROUPS}
        for k, us in ker.items():
            g[next(name for name, rx in GROUPS if rx.match(k))] += us
        rows.append((len(toks), ttft, info.get("prompt_ms", 0) / 1e3, tot, g))
        print(f"INFO {len(toks)} tokens: TTFT {ttft:.2f} s (engine prompt {info.get('prompt_ms', 0) / 1e3:.2f} s); prefill pass at this depth "
              f"{(tot or 0) / 1e3:.2f} ms = " + ", ".join(f"{k} {v / 1e3:.2f}" for k, v in g.items()), flush=True)
        for k, us in sorted(ker.items(), key=lambda kv: -kv[1])[:8]:
            print(f"INFO   {k:22s} {us / 1e3:7.2f} ms", flush=True)
    e.tx("QUIT"); e.p.wait(timeout=60)

    # TTFT(N) = a N + c N^2 by least squares; attention share of the whole prompt from the per-pass profiles:
    # a pass at depth p costs base + s p (attention grows with p), so the prompt's attention ~ sum over passes
    import statistics  # noqa: F401
    xs = [(r[0], r[1]) for r in rows]
    s11 = sum(n * n for n, _ in xs); s12 = sum(n ** 3 for n, _ in xs); s22 = sum(n ** 4 for n, _ in xs)
    b1 = sum(n * t for n, t in xs); b2 = sum(n * n * t for n, t in xs)
    det = s11 * s22 - s12 * s12
    if len(xs) < 2 or not det:   # one length (run_ppcompare.sh): no fit, TTFT only
        for n, t, _, tot, g in rows:
            print(f"PROFILE SUMMARY {n} tokens: TTFT {t:.1f} s ({n / t:.0f} tok/s); pass at depth {(tot or 0) / 1e3:.1f} ms", flush=True)
        print("RESULT: DONE")
        return
    lin = (b1 * s22 - b2 * s12) / det; quad = (s11 * b2 - s12 * b1) / det
    print(f"PROFILE SUMMARY fit: TTFT(N) = {lin * 1e3:.3f} ms * N + {quad * 1e9:.2f} ns * N^2", flush=True)
    for n, t, _, tot, g in rows:
        print(f"PROFILE SUMMARY {n} tokens: TTFT {t:.1f} s = linear {lin * n:.1f} s + growing {quad * n * n:.1f} s; "
              f"pass at depth: attention {g['attention'] / max(tot or 1, 1) * 100:.0f}% of {(tot or 0) / 1e3:.1f} ms", flush=True)
    if len(rows) >= 2:
        (n0, _, _, _, g0), (n1, _, _, _, g1) = rows[0], rows[-1]
        slope = (g1["attention"] - g0["attention"]) / (n1 - n0)            # us of attention per pass per position of depth
        base = g0["attention"] - slope * n0
        T = 16
        for n, t, *_ in rows:
            att = (base * n / T + slope * n * n / (2 * T)) / 1e6
            print(f"PROFILE SUMMARY {n} tokens: attention ~{att:.1f} s of {t:.1f} s ({att / t * 100:.0f}%)", flush=True)
    print("RESULT: DONE")


if __name__ == "__main__":
    sys.exit(main())
