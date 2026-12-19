"""System telemetry: GPU (nvidia-smi), CPU package temperature and load, read every few seconds.

Shown as small gauges, never as activity (a hot idle GPU does not put the studio on air). A reading that can't be
taken is simply absent; nothing is filled in.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess

import events as E
from sources import Source

GPU_Q = "temperature.gpu,utilization.gpu,power.draw,memory.used,memory.total,name"


def gpu():
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(["nvidia-smi", f"--query-gpu={GPU_Q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=5)
    if out.returncode or not out.stdout.strip():
        return None
    t, u, p, mu, mt, name = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",", 5)]

    def num(x):
        try:
            return float(x)
        except ValueError:
            return None
    return {"temp": num(t), "util": num(u), "power": num(p), "mem_used": num(mu), "mem_total": num(mt), "name": name}


def cpu_temp():
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            if open(f"{z}/type").read().strip() in ("x86_pkg_temp", "coretemp", "k10temp", "cpu-thermal"):
                return int(open(f"{z}/temp").read()) / 1000
        except OSError:
            continue
    return None


class SystemSource(Source):
    name = "system"
    interval = 5.0

    def poll(self):
        m, ref = {}, []
        g = gpu()
        if g:
            ref.append("nvidia-smi")
            if g["temp"] is not None:
                m["gpu_temp"] = {"label": "GPU", "value": round(g["temp"]), "unit": "°C", "max_age": 20}
            if g["util"] is not None:
                m["gpu_util"] = {"label": "GPU LOAD", "value": round(g["util"]), "unit": "%", "max_age": 20}
            if g["power"] is not None:
                m["gpu_power"] = {"label": "GPU POWER", "value": round(g["power"]), "unit": "W", "max_age": 20}
            if g["mem_used"] is not None and g["mem_total"]:
                m["vram"] = {"label": "VRAM", "value": round(g["mem_used"] / 1024, 1), "unit": f"/ {g['mem_total'] / 1024:.0f} GB",
                             "max_age": 20}
        c = cpu_temp()
        if c is not None:
            ref.append("thermal_zone")
            m["cpu_temp"] = {"label": "CPU", "value": round(c), "unit": "°C", "max_age": 20}
        load = os.getloadavg()[0]
        m["load"] = {"label": "CPU LOAD", "value": round(load, 1), "unit": f"/ {os.cpu_count()}", "max_age": 20}
        ref.append("loadavg")
        self.hub.try_publish(E.make("system", "telemetry", "telemetry", "system:" + "+".join(ref), "info",
                                    {"metrics": m}))
