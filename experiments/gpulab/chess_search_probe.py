"""Real-search positions and the end-to-end bound for GPU evaluation inside Stockfish search.

Runs the probe-patched Stockfish 18 (setup_sf.sh) on its bench positions, single thread:
  1. timing: TSC cycles spent in network evaluation (incl. lazy accumulator updates) vs the
     whole search, for the default engine (small+big nets) and small-net-only;
  2. dump: every n-th small-net evaluation of a real search, with the engine's own outputs
     (input for run_bench.py --search-dump; the GPU result must match these bit for bit).

The projection in project_search() is a bound, not a measured search: it assumes the search
could hand evaluations to the GPU in batches of b with no loss of pruning, which alpha-beta
cannot do. It answers "could GPU evaluation speed up this search even in the best case".

python3 chess_search_probe.py --sf SF --out results/search_probe.json --dump results/search_evals.tsv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time


def tsc_hz() -> float:
    """TSC frequency from the kernel log of the boot, else /proc/cpuinfo's nominal clock."""
    src = "/tmp/gpulab_tsc.c"
    with open(src, "w") as fh:
        fh.write('#include <x86intrin.h>\n#include <stdio.h>\n#include <time.h>\nint main(){struct timespec a,b;'
                 'clock_gettime(CLOCK_MONOTONIC,&a);unsigned long long t=__rdtsc();struct timespec s={0,400000000};'
                 'nanosleep(&s,0);unsigned long long t2=__rdtsc();clock_gettime(CLOCK_MONOTONIC,&b);'
                 'printf("%f\\n",(t2-t)/((b.tv_sec-a.tv_sec)+(b.tv_nsec-a.tv_nsec)*1e-9));}\n')
    subprocess.run(["gcc", "-O2", "-o", "/tmp/gpulab_tsc", src], check=True)
    return float(subprocess.run(["/tmp/gpulab_tsc"], capture_output=True, text=True).stdout)


def bench(sf: str, env: dict, depth: int = 13) -> dict:
    e = dict(os.environ, **env)
    t0 = time.perf_counter()
    r = subprocess.run([sf, "bench", "16", "1", str(depth), "default", "depth"], capture_output=True, text=True,
                       env=e, timeout=1800)
    wall = time.perf_counter() - t0
    txt = r.stdout + r.stderr
    g = lambda pat: int(re.search(pat, txt).group(1))
    out = {"nodes": g(r"Nodes searched\s*:\s*(\d+)"), "nps": g(r"Nodes/second\s*:\s*(\d+)"),
           "search_ms": g(r"Total time \(ms\)\s*:\s*(\d+)"), "wall_s": round(wall, 2)}
    m = re.search(r"gpulab_eval calls (\d+) eval_cycles (\d+)", txt)
    if m:
        out["eval_calls"], out["eval_cycles"] = int(m.group(1)), int(m.group(2))
    return out


def project_search(probe: dict, gpu_us_per_position: dict) -> dict:
    """Best-case nodes/s if every evaluation went to the GPU at the given per-position cost."""
    t_node = probe["search_ms"] / 1e3 / probe["nodes"]
    t_eval = probe["eval_s"] / probe["eval_calls"]
    evals_per_node = probe["eval_calls"] / probe["nodes"]
    rest = t_node - evals_per_node * t_eval
    out = {"cpu_nps": round(1 / t_node), "eval_free_nps_bound": round(1 / rest)}
    for k, us in gpu_us_per_position.items():
        out[f"nps_gpu_{k}"] = round(1 / (rest + evals_per_node * us * 1e-6))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump")
    ap.add_argument("--every", type=int, default=37)
    ap.add_argument("--depth", type=int, default=13)
    a = ap.parse_args()
    hz = tsc_hz()
    res = {"tsc_hz": round(hz), "depth": a.depth, "threads": 1}
    for name, env in (("default_nets", {}), ("small_net_only", {"GPULAB_FORCE_SMALL": "1"})):
        plain = bench(a.sf, env, a.depth)
        timed = bench(a.sf, dict(env, GPULAB_EVAL_TIMING="1"), a.depth)
        timed["eval_s"] = timed["eval_cycles"] / hz
        timed["eval_ns_per_call"] = round(timed["eval_s"] / timed["eval_calls"] * 1e9, 1)
        timed["eval_share_of_search"] = round(timed["eval_s"] / (timed["search_ms"] / 1e3), 3)
        timed["timing_overhead"] = round(plain["nps"] / timed["nps"] - 1, 3)
        res[name] = {"plain": plain, "timed": timed}
        print(name, json.dumps(res[name]), flush=True)
    if a.dump:
        bench(a.sf, {"GPULAB_FORCE_SMALL": "1", "GPULAB_EVAL_DUMP": a.dump, "GPULAB_EVAL_EVERY": str(a.every)},
              a.depth)
        res["dump"] = {"path": os.path.basename(a.dump), "every": a.every,
                       "positions": sum(1 for _ in open(a.dump))}
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
