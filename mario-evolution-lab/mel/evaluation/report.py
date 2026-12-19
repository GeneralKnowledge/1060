"""Turn a run directory into a short report: what happened and why.

Reads manifest.json, metrics.jsonl, summary.json and episodes/*.jsonl.gz and
writes REPORT.md. The "why" comes from where episodes ended: if most agents
die or stall at the same place, that place is the obstacle the population
has not solved yet, which is more informative than a fitness number.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path


def load_episodes(run: Path):
    for f in sorted((run / "episodes").glob("gen-*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                yield json.loads(line)


def _bins(xs, width=128):
    c = Counter((x // width) * width for x in xs)
    return c.most_common()


def build_report(run_dir) -> str:
    run = Path(run_dir)
    manifest = json.loads((run / "manifest.json").read_text())
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    cfg = manifest["config"]
    genomes = list(load_episodes(run))
    episodes = [e for g in genomes for e in g["episodes"]]
    ok = [e for e in episodes if not e.get("error")]
    L = []
    L.append(f"# Run report: {run.name}\n")
    L.append(f"* Config **{cfg['name']}**: observation `{cfg['env']['observation']}`, decoder "
             f"`{cfg['env']['action_decoder']}`, fitness `{cfg['fitness']['name']}`, states {cfg['training']['states']}")
    L.append(f"* Code {manifest['code']['commit']}{' (dirty)' if manifest['code']['dirty'] else ''}, "
             f"neat-python {manifest['versions'].get('neat-python')}, stable-retro {manifest['versions'].get('stable-retro')}")
    if summary:
        L.append(f"* Ended: **{summary.get('status')}** after {summary.get('generations_run')} generations, "
                 f"{summary.get('seconds')} s; budget {summary.get('budget')}")
    if not metrics:
        return "\n".join(L + ["\nNo generations were evaluated."])
    first, last = metrics[0], metrics[-1]
    best = max(metrics, key=lambda m: m["best_fitness"])
    L.append("\n## Progress over the run\n")
    L.append("| gen | best | mean | max progress | completion | species | diversity | fps | cpu °C |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    step = max(1, len(metrics) // 12)
    for m in metrics[::step] + ([last] if (len(metrics) - 1) % step else []):
        div = m.get("behaviour_diversity")
        L.append(f"| {m['generation']} | {m['best_fitness']:.1f} | {m['mean_fitness']:.1f} | {m['max_progress']} | "
                 f"{m['completion_rate']:.2f} | {m['species']} | {'-' if div is None else f'{div:.2f}'} | "
                 f"{m.get('frames_per_second')} | {m.get('cpu_temp_c') or '-'} |")
    L.append("\n## What this run showed\n")
    findings = []
    findings.append(f"Best fitness went from {first['best_fitness']:.1f} (generation {first['generation']}) to "
                    f"{best['best_fitness']:.1f} (generation {best['generation']}).")
    if best["generation"] < last["generation"] - 5:
        findings.append(f"No improvement in the last {last['generation'] - best['generation']} generations: the population is stuck.")
    completed = [e for e in ok if e["components"].get("completed")]
    findings.append(f"{len(completed)} of {len(ok)} episodes completed the level"
                    + (f" (first in generation {min(g['generation'] for g in genomes if any(x.get('components', {}).get('completed') for x in g['episodes']))})." if completed else "."))
    reasons = Counter(e.get("stop_reason") for e in ok)
    findings.append("Episodes ended by: " + ", ".join(f"{k} {v}" for k, v in reasons.most_common()) + ".")
    deaths = [e["components"]["max_x"] for e in ok if e["components"].get("died")]
    stalls = [e["components"]["max_x"] for e in ok if e.get("stop_reason") == "stall"]
    if deaths:
        (x, n), *_ = _bins(deaths)
        findings.append(f"Deaths cluster at x {x}-{x + 127} ({n} of {len(deaths)} deaths): the obstacle there kills most agents.")
    if stalls:
        (x, n), *_ = _bins(stalls)
        findings.append(f"Stalls cluster at x {x}-{x + 127} ({n} of {len(stalls)} stalls): agents reach it and stop making progress (a wall, pipe or gap they don't attempt).")
    frontier = sorted({m["max_progress"] for m in metrics})
    if len(frontier) > 1:
        findings.append(f"The furthest point reached moved through {frontier[:8]}{'...' if len(frontier) > 8 else ''}.")
    errors = [e for e in episodes if e.get("error")]
    if errors:
        findings.append(f"{len(errors)} episodes failed with errors (see failures.jsonl); they got the failure fitness and did not stop the run.")
    divs = [m["behaviour_diversity"] for m in metrics if m.get("behaviour_diversity") is not None]
    if len(divs) >= 2:
        trend = "rose" if divs[-1] > divs[0] * 1.1 else ("fell" if divs[-1] < divs[0] * 0.9 else "stayed flat")
        findings.append(f"Behavioural diversity {trend} ({divs[0]:.2f} -> {divs[-1]:.2f}).")
    L += [f"* {f}" for f in findings]
    champ = max(genomes, key=lambda g: g["fitness"] if g["fitness"] is not None else float("-inf"))
    if champ["episodes"] and champ["episodes"][0].get("behaviour"):
        b = champ["episodes"][0]["behaviour"]
        L.append(f"\nBest genome {champ['key']} (generation {champ['generation']}, parents {champ['parents']}): "
                 + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in b.items()))
    return "\n".join(L) + "\n"


def write_report(run_dir) -> Path:
    path = Path(run_dir) / "REPORT.md"
    path.write_text(build_report(run_dir))
    return path
