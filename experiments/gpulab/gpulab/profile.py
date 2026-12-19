"""Timing that is honest on a GPU: synchronise before reading the clock, warm up, repeat,
and report medians with spread rather than a single best run."""
from __future__ import annotations

import statistics
import time
from typing import Callable

import torch


def sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def time_fn(fn: Callable[[], object], dev: torch.device, warmup: int = 3, repeats: int = 7,
            min_seconds: float = 0.05) -> dict:
    """Median seconds per call. Each repeat loops fn until min_seconds pass, so tiny
    calls are not dominated by clock resolution."""
    for _ in range(warmup):
        fn()
    sync(dev)
    # calibrate inner loop count
    t0 = time.perf_counter(); fn(); sync(dev); one = max(time.perf_counter() - t0, 1e-7)
    inner = max(1, int(min_seconds / one))
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        sync(dev)
        samples.append((time.perf_counter() - t0) / inner)
    samples.sort()
    q = lambda p: samples[min(len(samples) - 1, int(p * (len(samples) - 1) + 0.5))]
    return {"median_s": statistics.median(samples), "p10_s": q(0.1), "p90_s": q(0.9),
            "repeats": repeats, "inner": inner}


def interleaved(arms: dict[str, Callable[[], object]], dev: torch.device, rounds: int = 5,
                min_seconds: float = 0.05) -> dict[str, dict]:
    """A/B/... timing in interleaved rounds so drift (thermals, clocks, neighbours) hits
    every arm equally. Returns the per-arm median over rounds."""
    per = {k: [] for k in arms}
    for k, fn in arms.items():  # warm all arms first
        for _ in range(2):
            fn()
    sync(dev)
    for _ in range(rounds):
        for k, fn in arms.items():
            per[k].append(time_fn(fn, dev, warmup=0, repeats=1, min_seconds=min_seconds)["median_s"])
    return {k: {"median_s": statistics.median(v), "min_s": min(v), "max_s": max(v), "rounds": rounds}
            for k, v in per.items()}
