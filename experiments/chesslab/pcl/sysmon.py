"""Machine sampling for the Parallel Compression Lab, from /proc, /sys and nvidia-smi only.

Nothing here knows about chess; the benchmark and the scheduler both use it.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import threading
import time


def cpu_times():
    with open("/proc/stat") as f:
        p = [int(x) for x in f.readline().split()[1:]]
    idle = p[3] + p[4]
    return sum(p), idle


def mem_available_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return -1


def mem_total_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) // 1024
    return -1


def _children():
    kids = {}
    for d in glob.glob("/proc/[0-9]*/stat"):
        try:
            s = open(d).read()
            r = s.rsplit(")", 1)[1].split()
            kids.setdefault(int(r[1]), []).append(int(s.split()[0]))
        except (OSError, IndexError, ValueError):
            pass
    return kids


def tree_rss_mb(pids):
    """Resident memory of the given processes and all their descendants."""
    kids = _children()
    seen, todo, total = set(), list(pids), 0
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        todo += kids.get(p, [])
        try:
            for line in open(f"/proc/{p}/status"):
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1])
        except OSError:
            pass
    return total // 1024


def cpu_temp_c():
    best = None
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            kind = open(z + "/type").read().strip()
            t = int(open(z + "/temp").read()) / 1000
        except (OSError, ValueError):
            continue
        if kind.startswith(("x86_pkg", "coretemp", "cpu", "acpitz")) or best is None:
            best = max(best or 0, t)
    return best


def gpu():
    """Utilisation %, VRAM used MiB, temperature C and power W of GPU 0, or None."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u, m, t, w = [x.strip() for x in out.splitlines()[0].split(",")]
        f = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None
        return {"util": f(u), "vram_mb": f(m), "temp_c": f(t), "power_w": f(w)}
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


class Sampler:
    """Background sampler: CPU busy %, peak tree RSS, min MemAvailable, peak temps."""

    def __init__(self, pids_fn, every=0.5):
        self.pids_fn, self.every = pids_fn, every
        self.stop_ev = threading.Event()
        self.samples = []

    def __enter__(self):
        self.t0 = cpu_times()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def _run(self):
        while not self.stop_ev.wait(self.every):
            g = gpu()
            self.samples.append({"rss_mb": tree_rss_mb(self.pids_fn()), "avail_mb": mem_available_mb(),
                                 "cpu_c": cpu_temp_c(), **({f"gpu_{k}": v for k, v in g.items()} if g else {})})

    def __exit__(self, *exc):
        self.stop_ev.set()
        self.th.join()
        t1 = cpu_times()
        tot, idle = t1[0] - self.t0[0], t1[1] - self.t0[1]
        self.summary = {"cpu_busy_pct": round(100 * (1 - idle / tot), 1) if tot else None}
        for k in ("rss_mb", "cpu_c", "gpu_util", "gpu_vram_mb", "gpu_temp_c", "gpu_power_w"):
            v = [s[k] for s in self.samples if s.get(k) is not None]
            if v:
                self.summary[f"peak_{k}"] = max(v)
        v = [s["avail_mb"] for s in self.samples]
        if v:
            self.summary["min_avail_mb"] = min(v)
        return False


def machine():
    return {"cpus": os.cpu_count(), "mem_mb": mem_total_mb(), "gpu": gpu() is not None,
            "cpu_model": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"),
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
