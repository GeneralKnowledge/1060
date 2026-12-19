"""Experiment budgets and the CPU temperature guard.

Every run has limits (generations, emulator frames, wall-clock minutes, and
optionally "stop when the best fitness hasn't improved for N generations").
Before every genome (not only between generations: on the laptop one
generation is long enough to go from 85 to 96 °C) the guard reads the CPU
temperature; above
``pause_c`` it waits (workers idle) until the CPU is back under
``resume_c``, and above ``stop_c``, or after ``max_pause_minutes`` of
waiting, it stops the run cleanly with a checkpoint. On machines without a
readable sensor (the cloud) the guard does nothing and says so in the
metrics (cpu_temp_c = null).
"""

from __future__ import annotations

import glob
import time
from pathlib import Path


class StopTraining(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def read_cpu_temp() -> float | None:
    """Hottest CPU package/core temperature in °C, or None."""
    temps = []
    for hw in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            name = Path(hw, "name").read_text().strip()
        except OSError:
            continue
        if name not in ("coretemp", "k10temp", "zenpower"):
            continue
        for f in glob.glob(f"{hw}/temp*_input"):
            try:
                temps.append(int(Path(f).read_text()) / 1000.0)
            except (OSError, ValueError):
                pass
    if not temps:
        for zone in glob.glob("/sys/class/thermal/thermal_zone*"):
            try:
                if Path(zone, "type").read_text().strip() == "x86_pkg_temp":
                    temps.append(int(Path(zone, "temp").read_text()) / 1000.0)
            except (OSError, ValueError):
                pass
    return max(temps) if temps else None


class Budget:
    def __init__(self, budget: dict, thermal: dict, read_temp=None, sleep=time.sleep):
        self.max_frames = budget.get("max_frames")
        self.max_minutes = budget.get("max_minutes")
        self.stall_generations = budget.get("stall_generations")
        self.pause_c = thermal.get("pause_c")
        self.resume_c = thermal.get("resume_c", (self.pause_c or 0) - 15)
        self.stop_c = thermal.get("stop_c")
        self.max_pause_s = 60 * float(thermal.get("max_pause_minutes", 30))
        self._read_temp = read_temp  # None = the real sensor (looked up at call time)
        self.sleep = sleep
        self.started = time.time()
        self.frames = 0
        self.best = float("-inf")
        self.best_generation = 0
        self.paused_s = 0.0
        self.max_temp = None

    def temperature(self) -> float | None:
        t = self._read_temp() if self._read_temp is not None else read_cpu_temp()
        if t is not None:
            self.max_temp = t if self.max_temp is None else max(self.max_temp, t)
        return t

    def before_generation(self) -> None:
        """Wait while the CPU is too hot; stop if it stays hot or overheats."""
        if self.pause_c is None:
            return
        t = self.temperature()
        if t is None:
            return
        if self.stop_c is not None and t >= self.stop_c:
            raise StopTraining(f"cpu_temp {t:.0f}C >= stop {self.stop_c}C")
        waited = 0.0
        if t < self.pause_c:
            return
        while t is not None and t > self.resume_c:
            if waited >= self.max_pause_s:
                raise StopTraining(f"cpu stayed above {self.resume_c}C for {waited / 60:.0f} min")
            self.sleep(10)
            waited += 10
            t = self.temperature()
            if self.stop_c is not None and t is not None and t >= self.stop_c:
                raise StopTraining(f"cpu_temp {t:.0f}C >= stop {self.stop_c}C")
        self.paused_s += waited

    def after_generation(self, generation: int, frames: int, best_fitness: float) -> None:
        self.frames += frames
        if best_fitness > self.best:
            self.best, self.best_generation = best_fitness, generation
        if self.max_frames is not None and self.frames >= self.max_frames:
            raise StopTraining(f"frame budget {self.max_frames} used")
        if self.max_minutes is not None and (time.time() - self.started) / 60 >= self.max_minutes:
            raise StopTraining(f"time budget {self.max_minutes} min used")
        if self.stall_generations is not None and generation - self.best_generation >= self.stall_generations:
            raise StopTraining(f"no improvement for {self.stall_generations} generations")

    def usage(self) -> dict:
        return {"frames": self.frames, "minutes": round((time.time() - self.started) / 60, 2),
                "thermal_pause_minutes": round(self.paused_s / 60, 2), "max_cpu_temp_c": self.max_temp,
                "best_generation": self.best_generation}


class ThermalLog:
    """Background thread that appends {time, elapsed_s, cpu_c} to a JSONL file
    every ``interval`` seconds for the whole run (also while paused), so the
    temperature between generation records is visible afterwards."""

    def __init__(self, path, interval: float = 5.0, read_temp=None):
        import threading

        self.path = Path(path)
        self.interval = float(interval)
        self._read_temp = read_temp
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="thermal-log", daemon=True)
        self.samples = 0
        self.max_c = None

    def _sample(self, t0):
        import json

        t = self._read_temp() if self._read_temp is not None else read_cpu_temp()
        if t is not None:
            self.max_c = t if self.max_c is None else max(self.max_c, t)
        with self.path.open("a") as fh:
            fh.write(json.dumps({"time": round(time.time(), 1), "elapsed_s": round(time.time() - t0, 1),
                                 "cpu_c": t}) + "\n")
        self.samples += 1

    def _loop(self):
        t0 = time.time()
        while True:
            self._sample(t0)
            if self._stop.wait(self.interval):
                break

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=self.interval + 5)
        return {"samples": self.samples, "max_c": self.max_c}
