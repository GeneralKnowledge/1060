"""Deterministic evaluation suite for any agent.

An agent is evaluated with its *own* input/output contract (the encoder and
action decoder it was trained with: a legacy champion needs legacy pixels and
the truncating decoder), but always *scored* by the same fitness rule and
the same states and seeds. That is what makes legacy and modern agents
comparable.

Seeds matter only through ``noop_max``: Super Mario World under the emulator
is deterministic, so variation comes from waiting a seeded 0..noop_max
frames before the agent takes control (enemies and timers are then at
different phases). Seed list and noop_max are part of the suite and stored
with every result.
"""

from __future__ import annotations

import statistics
from dataclasses import replace

from ..environments.mario import EnvConfig, make_env
from .episode import run_episode


def evaluate_agent(agent, io_env: EnvConfig, states: list[str], seeds: list[int], noop_max: int,
                   fitness: str = "progress_v1", fitness_params: dict | None = None,
                   max_frames: int | None = None, heldout_states: list[str] | None = None,
                   sticky_prob: float = 0.0) -> dict:
    """Seen states and held-out (never trained on) states are run the same
    way and summarised separately."""
    heldout_states = [s for s in (heldout_states or []) if s not in states]
    episodes = []
    for state in list(states) + heldout_states:
        cfg = replace(io_env, state=state, noop_max=noop_max, episode_end="life", sticky_prob=sticky_prob,
                      max_frames=max_frames or io_env.max_frames)
        env = make_env(cfg)
        for seed in seeds:
            ep = run_episode(agent, env, fitness, fitness_params, seed=seed).to_dict()
            ep["split"] = "unseen" if state in heldout_states else "seen"
            episodes.append(ep)
        env.close()
    seen = [e for e in episodes if e["split"] == "seen"]
    unseen = [e for e in episodes if e["split"] == "unseen"]
    return {"agent": agent.describe(), "suite": {"states": states, "heldout_states": heldout_states, "seeds": seeds,
            "noop_max": noop_max, "sticky_prob": sticky_prob, "fitness": fitness, "fitness_params": fitness_params or {}},
            "episodes": episodes, "summary": summarise(seen),
            "summary_unseen": summarise(unseen) if unseen else None}


def summarise(episodes: list[dict]) -> dict:
    ok = [e for e in episodes if not e.get("error")]
    out = {"episodes": len(episodes), "errors": len(episodes) - len(ok)}
    if not ok:
        return out
    prog = [e["components"]["progress"] for e in ok]
    fit = [e["fitness"] for e in ok]
    out.update({
        "completion_rate": sum(e["components"]["completed"] for e in ok) / len(ok),
        "death_rate": sum(e["components"]["died"] for e in ok) / len(ok),
        "progress_mean": statistics.fmean(prog),
        "progress_std": statistics.pstdev(prog),
        "progress_min": min(prog),
        "progress_max": max(prog),
        "fitness_mean": statistics.fmean(fit),
        "fitness_std": statistics.pstdev(fit),
        "distinct_action_traces": len({e["action_hash"] for e in ok}),
    })
    per_state = {}
    for e in ok:
        per_state.setdefault(e["state"], []).append(e)
    out["per_state"] = {
        s: {"completion_rate": sum(x["components"]["completed"] for x in es) / len(es),
            "progress_mean": statistics.fmean(x["components"]["progress"] for x in es)}
        for s, es in per_state.items()
    }
    return out


def check_determinism(agent, io_env: EnvConfig, state: str, seed: int, repeats: int = 2,
                      fitness: str = "progress_v1") -> dict:
    """Play the same episode ``repeats`` times; identical button traces and
    fitness mean the emulator, agent and seeding are deterministic."""
    env = make_env(replace(io_env, state=state))
    runs = [run_episode(agent, env, fitness, seed=seed) for _ in range(repeats)]
    env.close()
    hashes = {r.action_hash for r in runs}
    fits = {r.fitness for r in runs}
    return {"state": state, "seed": seed, "repeats": repeats, "deterministic": len(hashes) == 1 and len(fits) == 1,
            "action_hashes": sorted(hashes), "fitness": sorted(fits), "frames": [r.frames for r in runs],
            "errors": [r.error for r in runs if r.error]}
