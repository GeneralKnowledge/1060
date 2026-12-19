"""Concurrency benchmark: how many workers of each kind are actually useful on this machine.

A workload is a command that does a fixed amount of work and prints, as its last line,
JSON {"units": <work done>, "sec": <its own wall time>}. The benchmark starts N copies at
once for N = 1, 2, 4, 8, ... and records aggregate throughput (units / makespan), each
worker's own rate, CPU busy %, peak memory, temperatures and GPU use. It escalates until
aggregate throughput stops improving, memory or temperature would be unsafe, or a worker
fails. --mix runs two workloads together to measure how much they slow each other down.

Nothing here knows about chess. Workloads come from a registry module (e.g.
e1/pcl_work.py) exposing WORKLOADS = {name: {"cmd": [...], "unit": "games", ...}}; "{seed}"
and "{worker}" in the command are filled in per worker.

python3 -m pcl.bench --registry e1.pcl_work --workloads search evals --levels 1 2 4 8 16 --out DIR
python3 -m pcl.bench --registry e1.pcl_work --mix games=2 train=2 --out DIR
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import resource
import statistics
import subprocess
import sys
import threading
import time

from pcl import sysmon


def _limit(mem_mb):
    def f():
        if mem_mb:
            b = mem_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (b, b))
    return f


def run_batch(jobs, mem_cap_mb=0, timeout=3600):
    """jobs: list of (workload_name, spec, worker_index, seed). Runs them all at once."""
    procs = []
    t0 = time.time()
    for name, spec, w, seed in jobs:
        cmd = [c.format(seed=seed, worker=w) for c in spec["cmd"]]
        env = dict(os.environ, OMP_NUM_THREADS=str(spec.get("threads", 1)),
                   MKL_NUM_THREADS=str(spec.get("threads", 1)), **spec.get("env", {}))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                             cwd=spec.get("cwd"), preexec_fn=_limit(spec.get("mem_cap_mb", mem_cap_mb)))
        procs.append((name, w, p, time.time()))
    live = lambda: [p.pid for _, _, p, _ in procs if p.poll() is None]
    res = [None] * len(procs)

    def wait(i, name, w, p, ts):
        # one waiter per process, so each wall time is its own exit time (not when we got round to it)
        try:
            out, err = p.communicate(timeout=max(1, timeout - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = p.communicate()
        r = {"workload": name, "worker": w, "rc": p.returncode, "wall": round(time.time() - ts, 3)}
        try:
            r.update(json.loads(out.strip().splitlines()[-1]))
        except (IndexError, ValueError):
            r["error"] = (err or out)[-400:]
        res[i] = r

    with sysmon.Sampler(live) as s:
        ws = [threading.Thread(target=wait, args=(i, *x)) for i, x in enumerate(procs)]
        for t in ws:
            t.start()
        for t in ws:
            t.join()
    makespan = time.time() - t0
    return res, round(makespan, 3), s.summary


def summarise(res, makespan, names):
    out = {}
    for n in names:
        rs = [r for r in res if r["workload"] == n]
        ok = [r for r in rs if r["rc"] == 0 and "units" in r]
        units = sum(r["units"] for r in ok)
        rates = [r["units"] / r["sec"] for r in ok if r.get("sec")]
        mk = max((r["wall"] for r in rs), default=makespan)
        out[n] = {"workers": len(rs), "failed": len(rs) - len(ok), "units": units,
                  "aggregate": round(units / mk, 4) if mk else None,
                  "worker_rate_median": round(statistics.median(rates), 4) if rates else None,
                  "worker_rate_min": round(min(rates), 4) if rates else None,
                  # how long the batch waited on its slowest worker beyond the typical one
                  "straggle_sec": round(mk - statistics.median([r["wall"] for r in rs]), 2) if rs else None}
    return out


def escalate(name, spec, levels, repeats, out, safety, log):
    rows, best, worse = [], 0.0, 0
    single = None
    run_batch([(name, spec, 0, 999)], safety["mem_cap_mb"])  # warm-up: page cache, JIT, first-touch
    for n in levels:
        if rows:
            # predictive memory guard: don't launch a level whose projected memory would not fit
            per_worker = rows[-1]["peak_rss_mb"] / rows[-1]["level"]
            need = per_worker * n
            avail = sysmon.mem_available_mb()
            if need > avail - safety["reserve_mb"]:
                rows[-1]["stopped"] = (f"{n} workers would need ~{need:.0f} MB, "
                                       f"{avail} MB available minus {safety['reserve_mb']} MB reserve")
                print(f"{name}: not launching {n} workers: {rows[-1]['stopped']}", flush=True)
                break
        reps = []
        for r in range(repeats):
            jobs = [(name, spec, w, 1000 * r + w) for w in range(n)]
            res, mk, mon = run_batch(jobs, safety["mem_cap_mb"])
            s = summarise(res, mk, [name])[name]
            reps.append({**s, **mon, "makespan": mk})
            log.write(json.dumps({"workload": name, "level": n, "rep": r, "summary": s, "monitor": mon,
                                  "workers": res}) + "\n")
            log.flush()
            if s["failed"]:
                break
        agg = statistics.median(x["aggregate"] or 0 for x in reps)
        single = single or (agg if n == 1 else None)
        row = {"workload": name, "unit": spec.get("unit", "units"), "level": n, "aggregate": round(agg, 4),
               "speedup": round(agg / single, 2) if single else None,
               "efficiency": round(agg / (single * n), 2) if single else None,
               "worker_rate_median": statistics.median(x["worker_rate_median"] or 0 for x in reps),
               "spread": round((max(x["aggregate"] or 0 for x in reps) - min(x["aggregate"] or 0 for x in reps)) / agg, 3) if agg else None,
               **{k: max((x.get(k) or 0) for x in reps) for k in ("cpu_busy_pct", "peak_rss_mb", "peak_cpu_c",
                                                                   "peak_gpu_util", "peak_gpu_vram_mb", "peak_gpu_temp_c")},
               "min_avail_mb": min(x.get("min_avail_mb", 1 << 30) for x in reps),
               "failed": sum(x["failed"] for x in reps)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        stop = None
        if row["failed"]:
            stop = "a worker failed"
        elif row["min_avail_mb"] < safety["reserve_mb"]:
            stop = f"free memory fell below {safety['reserve_mb']} MB"
        elif row["peak_cpu_c"] and row["peak_cpu_c"] > safety["cpu_c"]:
            stop = f"CPU reached {row['peak_cpu_c']} C"
        elif row["peak_gpu_temp_c"] and row["peak_gpu_temp_c"] > safety["gpu_c"]:
            stop = f"GPU reached {row['peak_gpu_temp_c']} C"
        if agg > best * 1.03:
            best, worse = agg, 0
        else:
            worse += 1
            if worse >= safety["patience"]:
                stop = stop or f"aggregate stopped improving ({worse} level(s) without +3%)"
        if stop:
            row["stopped"] = stop
            print(f"{name}: stop at {n} workers: {stop}", flush=True)
            break
    good = [r for r in rows if not r["failed"]]
    top = max(good, key=lambda r: r["aggregate"]) if good else None
    # the useful level: smallest one within 5% of the best aggregate
    useful = min((r for r in good if r["aggregate"] >= 0.95 * top["aggregate"]), key=lambda r: r["level"]) if top else None
    return {"workload": name, "rows": rows, "best_level": top and top["level"],
            "useful_level": useful and useful["level"]}


def mix(registry, pairs, repeats, safety, log):
    """Run two or more workloads together; compare each with its own solo run at the same count."""
    W = registry.WORKLOADS
    names = [p.split("=")[0] for p in pairs]
    counts = {p.split("=")[0]: int(p.split("=")[1]) for p in pairs}
    solo, together = {}, []
    for n in names:
        rs = []
        for r in range(repeats):
            res, mk, mon = run_batch([(n, W[n], w, 1000 * r + w) for w in range(counts[n])], safety["mem_cap_mb"])
            rs.append(summarise(res, mk, [n])[n]["aggregate"] or 0)
        solo[n] = statistics.median(rs)
    for r in range(repeats):
        jobs = [(n, W[n], w, 1000 * r + w) for n in names for w in range(counts[n])]
        res, mk, mon = run_batch(jobs, safety["mem_cap_mb"])
        s = summarise(res, mk, names)
        together.append(s)
        log.write(json.dumps({"mix": counts, "rep": r, "summary": s, "monitor": mon}) + "\n")
    out = {"mix": counts, "per_workload": {}}
    for n in names:
        t = statistics.median(x[n]["aggregate"] or 0 for x in together)
        out["per_workload"][n] = {"solo": round(solo[n], 4), "together": round(t, 4),
                                  "slowdown_pct": round(100 * (1 - t / solo[n]), 1) if solo[n] else None}
    print(json.dumps(out), flush=True)
    return out


def table(results):
    lines = ["| Workload | Workers | Aggregate | Speed-up | Efficiency | Per worker | CPU busy | Peak RSS MB | Note |",
             "|---|---|---|---|---|---|---|---|---|"]
    for res in results:
        for r in res["rows"]:
            note = r.get("stopped", "")
            if r["level"] == res["useful_level"]:
                note = ("useful limit; " + note).strip("; ")
            lines.append(f"| {r['workload']} | {r['level']} | {r['aggregate']:.3g} {r['unit']}/s | {r['speedup']} | "
                         f"{r['efficiency']} | {r['worker_rate_median']:.3g} | {r['cpu_busy_pct']}% | {r['peak_rss_mb']} | {note} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", required=True, help="module with WORKLOADS")
    ap.add_argument("--workloads", nargs="*", default=[])
    ap.add_argument("--levels", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--mix", nargs="*", default=[], help="name=count ... run together")
    ap.add_argument("--reserve-mb", type=int, default=1024, help="stop if free memory falls below this")
    ap.add_argument("--cpu-c", type=float, default=90, help="stop if CPU temperature exceeds this")
    ap.add_argument("--gpu-c", type=float, default=85)
    ap.add_argument("--patience", type=int, default=2, help="levels without +3%% before stopping")
    ap.add_argument("--mem-cap-mb", type=int, default=0, help="address-space cap per worker (0 = none)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    registry = importlib.import_module(a.registry)
    os.makedirs(a.out, exist_ok=True)
    safety = {"reserve_mb": a.reserve_mb, "cpu_c": a.cpu_c, "gpu_c": a.gpu_c, "patience": a.patience,
              "mem_cap_mb": a.mem_cap_mb}
    info = {"machine": sysmon.machine(), "args": vars(a)}
    results, mixes = [], []
    with open(os.path.join(a.out, "runs.jsonl"), "a") as log:
        for n in a.workloads:
            results.append(escalate(n, registry.WORKLOADS[n], a.levels, a.repeats, a.out, safety, log))
        if a.mix:
            mixes.append(mix(registry, a.mix, a.repeats, safety, log))
    path = os.path.join(a.out, "summary.json")
    old = json.load(open(path)) if os.path.exists(path) else {"runs": []}
    old["runs"].append({**info, "results": results, "mixes": mixes})
    json.dump(old, open(path, "w"), indent=1)
    if results:
        md = table(results)
        open(os.path.join(a.out, "table.md"), "a").write(f"\n{info['machine']}\n\n{md}\n")
        print(md)


if __name__ == "__main__":
    main()
