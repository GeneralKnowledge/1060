"""Multi-objective evolutionary search (model-independent).

Minimises a vector of objectives (e.g. [size_bytes, error]) over genomes. Genomes are
plain dicts; the caller supplies `random_genome(rng)`, `mutate(genome, rng)`,
`crossover(a, b, rng)` and `evaluate(genome) -> dict` (which must contain the
objective keys). Selection is NSGA-II style: non-dominated sorting, then crowding
distance. Every evaluation is appended to a JSONL log so a run can be inspected or
resumed, and identical genomes are never evaluated twice.
"""

from __future__ import annotations

import json
import random
from typing import Callable


def dominates(a, b) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def fronts(points: list[list[float]]) -> list[list[int]]:
    n = len(points)
    dom_by = [0] * n
    dominated: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and dominates(points[i], points[j]):
                dominated[i].append(j)
            elif i != j and dominates(points[j], points[i]):
                dom_by[i] += 1
    out, cur = [], [i for i in range(n) if dom_by[i] == 0]
    while cur:
        out.append(cur)
        nxt = []
        for i in cur:
            for j in dominated[i]:
                dom_by[j] -= 1
                if dom_by[j] == 0:
                    nxt.append(j)
        cur = nxt
    return out


def crowding(points: list[list[float]], idx: list[int]) -> dict[int, float]:
    d = {i: 0.0 for i in idx}
    for k in range(len(points[idx[0]])):
        s = sorted(idx, key=lambda i: points[i][k])
        lo, hi = points[s[0]][k], points[s[-1]][k]
        d[s[0]] = d[s[-1]] = float("inf")
        if hi == lo:
            continue
        for a, b, c in zip(s, s[1:], s[2:]):
            d[b] += (points[c][k] - points[a][k]) / (hi - lo)
    return d


def pareto(records: list[dict], keys: list[str]) -> list[dict]:
    pts = [[r[k] for k in keys] for r in records]
    return [records[i] for i in fronts(pts)[0]] if records else []


def run(random_genome: Callable, mutate: Callable, crossover: Callable, evaluate: Callable,
        keys: list[str], pop: int = 24, generations: int = 15, seed: int = 0,
        log_path: str | None = None, seeds: list[dict] | None = None, on_generation=None):
    rng = random.Random(seed)
    cache: dict[str, dict] = {}

    def ev(g):
        k = json.dumps(g, sort_keys=True)
        if k not in cache:
            r = evaluate(g)
            r = {**r, "genome": g}
            cache[k] = r
            if log_path:
                with open(log_path, "a") as f:
                    f.write(json.dumps(r) + "\n")
        return cache[k]

    population = [ev(g) for g in (seeds or [])]
    while len(population) < pop:
        population.append(ev(random_genome(rng)))
    for gen in range(generations):
        children = []
        while len(children) < pop:
            a, b = rng.sample(population, 2)
            child = crossover(a["genome"], b["genome"], rng) if rng.random() < 0.5 else dict(a["genome"])
            children.append(ev(mutate(child, rng)))
        merged = population + children
        uniq = {json.dumps(r["genome"], sort_keys=True): r for r in merged}
        merged = list(uniq.values())
        pts = [[r[k] for k in keys] for r in merged]
        nxt: list[dict] = []
        for fr in fronts(pts):
            if len(nxt) + len(fr) <= pop:
                nxt += [merged[i] for i in fr]
            else:
                cd = crowding(pts, fr)
                fr = sorted(fr, key=lambda i: -cd[i])
                nxt += [merged[i] for i in fr[: pop - len(nxt)]]
                break
        population = nxt
        if on_generation:
            on_generation(gen, population, list(cache.values()))
    return population, list(cache.values())
