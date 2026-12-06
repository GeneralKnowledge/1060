#!/usr/bin/env python3
"""Like-for-like CPU benchmark: llm.asm (asm-llm) vs llama.cpp (llama-bench).

Both engines read the same Q8_0 weights (gguf2asmbin.py copies the GGUF's
Q8_0 blocks bit-exactly), run on the CPU only, and are measured separately
for prompt processing (pp, N random-ish tokens) and generation (tg, M tokens
from a short prompt). Runs are interleaved A/B per repeat so background load
and clock changes hit both engines equally.

Usage:
  bench.py --asm BIN --asmbin MODEL.asmbin --llama-bench BIN --gguf MODEL.gguf \
           [--threads 1,6,12] [--pp 512] [--tg 128] [--reps 3] --out results.json

llama-bench is run with CUDA hidden (CUDA_VISIBLE_DEVICES="") and -ngl 0 so a
CUDA build stays on the CPU; the script checks its JSON reports no GPU layers.
"""
import argparse, json, os, re, statistics, subprocess, sys, time

RE_PF = re.compile(r"prefill:\s*(\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s")
RE_DC = re.compile(r"decode\s*:\s*(\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s")

# token ids for the pp prompt: a fixed pseudo-random sequence of ordinary
# vocabulary ids (no specials), like llama-bench's random prompt
def pp_tokens(n, seed=1234):
    x, out = seed, []
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        out.append(1000 + x % 140000)
    return out

TG_PROMPT = "1, 2, 3, 4, 5, 6, 7, 8,"   # greedy continues it without hitting EOS


def run(cmd, env=None):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-2000:] + p.stderr[-2000:])
        raise SystemExit(f"failed ({p.returncode}): {' '.join(cmd[:6])} ...")
    return p.stdout + p.stderr, time.time() - t


def asm_pp(a, t):
    toks = ",".join(map(str, pp_tokens(a.pp)))
    out, _ = run([a.asm, "-m", a.asmbin, "--tokens", toks, "-n", "1", "-t", str(t), "-c", str(a.pp + 64)])
    m = RE_PF.search(out)
    if not m:
        raise SystemExit("no prefill line in asm-llm output:\n" + out[-1500:])
    return float(m.group(3)), int(m.group(1))


def asm_tg(a, t):
    out, _ = run([a.asm, "-m", a.asmbin, "--raw", "-p", TG_PROMPT, "-n", str(a.tg), "-t", str(t)])
    m = RE_DC.search(out)
    if not m:
        raise SystemExit("no decode line in asm-llm output:\n" + out[-1500:])
    return float(m.group(3)), int(m.group(1))


def llama(a, t, kind):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    args = [a.llama_bench, "-m", a.gguf, "-t", str(t), "-r", "1", "-ngl", "0", "-o", "json"]
    args += ["-p", str(a.pp), "-n", "0"] if kind == "pp" else ["-p", "0", "-n", str(a.tg)]
    out, _ = run(args, env=env)
    js = json.loads(out[out.index("["): out.rindex("]") + 1])
    r = js[0]
    if r.get("n_gpu_layers") or "CUDA" in str(r.get("backends", "")) and "CPU" not in str(r.get("backends", "")):
        raise SystemExit("llama-bench did not stay on the CPU: " + json.dumps(r)[:400])
    return float(r["avg_ts"]), r.get("backends", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asm", required=True)
    ap.add_argument("--asmbin", required=True)
    ap.add_argument("--llama-bench", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--threads", default="1,6,12")
    ap.add_argument("--pp", type=int, default=512)
    ap.add_argument("--tg", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"pp": a.pp, "tg": a.tg, "reps": a.reps, "rows": []}
    for t in [int(x) for x in a.threads.split(",")]:
        for kind in ("pp", "tg"):
            asm_v, lla_v, note = [], [], {}
            for _ in range(a.reps):
                v, n = (asm_pp if kind == "pp" else asm_tg)(a, t)
                asm_v.append(v); note["asm_tokens"] = n
                v, be = llama(a, t, kind)
                lla_v.append(v); note["llama_backends"] = be
            row = dict(kind=kind, threads=t,
                       asm=statistics.median(asm_v), llama=statistics.median(lla_v),
                       asm_all=asm_v, llama_all=lla_v, **note)
            row["ratio"] = row["asm"] / row["llama"]
            res["rows"].append(row)
            print(f"{kind}{a.pp if kind == 'pp' else a.tg} t={t:2d}: asm {row['asm']:8.2f}  llama {row['llama']:8.2f}  "
                  f"x{row['ratio']:.2f}  (asm tokens {note['asm_tokens']}, {note['llama_backends']})", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
