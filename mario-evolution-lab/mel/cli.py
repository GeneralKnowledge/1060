"""`mel` command line: train, evaluate, replay, doctor, inspect-state."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import LAB_ROOT, load_config


def _print(data, as_json: bool):
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=True, default=str))
    else:
        for k, v in data.items():
            print(f"{k}: {v if not isinstance(v, (dict, list)) else json.dumps(v, default=str)}")


def cmd_train(a):
    from .evolution.neat_runner import train

    import contextlib

    cfg = load_config(a.config)
    # Progress lines (ours and neat-python's) go to stderr so --json stays clean.
    with contextlib.redirect_stdout(sys.stderr):
        summary = train(cfg, a.runs_dir, generations=a.generations, resume=a.resume, workers=a.workers, quiet=a.quiet)
    _print(summary, a.json)


def _agents(a, cfg):
    from .agents.neat_agent import NeatAgent, genomes_from_checkpoint

    if a.agent:
        return [NeatAgent.load(a.agent)]
    gen, config, genomes = genomes_from_checkpoint(a.checkpoint)
    if not a.all:
        evaluated = [g for g in genomes if g.fitness is not None]
        genomes = [max(evaluated, key=lambda g: g.fitness)] if evaluated else genomes[:1]
    return [NeatAgent(g, config, cfg["network"]) for g in genomes]


def cmd_evaluate(a):
    from .environments.mario import EnvConfig
    from .evaluation.harness import evaluate_agent

    cfg = load_config(a.config)
    ev = cfg["evaluation"]
    states = a.states.split(",") if a.states else ev["states"]
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else ev["seeds"]
    noop = a.noop_max if a.noop_max is not None else ev["noop_max"]
    fit = a.fitness or ev["fitness"]["name"]
    params = {} if a.fitness else ev["fitness"].get("params", {})
    io_env = EnvConfig.from_dict(cfg["env"])
    results = []
    for agent in _agents(a, cfg):
        r = evaluate_agent(agent, io_env, states, seeds, noop, fit, params, max_frames=a.max_frames)
        results.append(r)
        s = r["summary"]
        print(f"{json.dumps(r['agent'])}: completion {s.get('completion_rate')}, progress "
              f"{s.get('progress_mean')} ± {s.get('progress_std')}, errors {s['errors']}", file=sys.stderr)
    out = {"config": cfg["name"], "source": a.agent or a.checkpoint, "results": results}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2, default=str))
    if a.json:
        print(json.dumps(out, indent=2, default=str))


def cmd_replay(a):
    """Headless replay: writes the button trace and, optionally, an MP4."""
    import cv2
    import numpy as np

    from .environments.mario import EnvConfig, make_env
    from .evaluation.episode import run_episode

    cfg = load_config(a.config)
    agents = _agents(a, cfg)
    agent = agents[0]
    env_cfg = replace(EnvConfig.from_dict(cfg["env"]), state=a.state or cfg["env"]["state"],
                      noop_max=a.noop_max if a.noop_max is not None else cfg["env"]["noop_max"])
    env = make_env(env_cfg)
    writer = None
    if a.video:
        writer = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 60, (256 * a.scale, 224 * a.scale))

    def on_frame(frame, _info):
        if writer is not None:
            big = np.repeat(np.repeat(frame, a.scale, axis=0), a.scale, axis=1)
            writer.write(cv2.cvtColor(big, cv2.COLOR_RGB2BGR))

    r = run_episode(agent, env, a.fitness or cfg["fitness"]["name"], None if a.fitness else cfg["fitness"].get("params"),
                    seed=a.seed, keep_actions=True, frame_callback=on_frame)
    if writer is not None:
        writer.release()
    out = r.to_dict(with_actions=True)
    out["agent"] = agent.describe()
    out["env"] = env_cfg.to_dict()
    if a.out:
        Path(a.out).write_text(json.dumps(out, default=str))
    out.pop("actions")
    _print(out, a.json)


def cmd_doctor(a):
    """Check everything a real run needs, without training."""
    import numpy as np

    from .environments.mario import LEGACY_STATES, EnvConfig, emulator_version, make_env
    from .storage.experiments import file_sha256, package_versions, rom_check

    report = {"versions": package_versions(), "emulator": emulator_version(), "rom": rom_check()}
    report["legacy_states"] = sorted(p.name for p in LEGACY_STATES.glob("*.state")) if LEGACY_STATES.exists() else []
    ck = LAB_ROOT / "legacy" / "original_neat" / "checkpoints"
    report["legacy_checkpoints"] = {p.name: file_sha256(p)[:16] for p in sorted(ck.glob("neat-checkpoint-*"))} if ck.exists() else {}
    if report["rom"].get("found"):
        probes = {}
        for state in a.states.split(","):
            try:
                env = make_env(EnvConfig(state=state, max_frames=600))
                obs, info = env.reset(seed=0)
                rng = np.random.default_rng(0)
                trace = []
                for _ in range(a.frames):
                    m = (rng.random(12) < 0.3).astype(np.uint8)
                    m[7] = 1  # hold RIGHT so x should increase
                    _, _, term, trunc, step = env.step_mask(m)
                    trace.append(step["x"])
                    if term or trunc:
                        break
                probes[state] = {"reset_info": info["raw"], "obs_shape": list(obs.shape),
                                 "x_after": trace[-1] if trace else None, "frames": len(trace)}
            except Exception as exc:  # noqa: BLE001
                probes[state] = {"error": repr(exc)}
        report["probes"] = probes
    _print(report, a.json)


def cmd_inspect_state(a):
    """Read RAM fields straight out of snes9x save states (no ROM needed)."""
    out = {}
    for path in a.files:
        b = gzip.open(path).read()
        i = b.find(b"RAM:")
        if i < 0:
            out[path] = {"error": "no RAM block"}
            continue
        start = b.index(b":", i + 4) + 1
        ram = b[start : start + 0x20000]
        w = lambda addr: ram[addr] | (ram[addr + 1] << 8)  # noqa: E731
        out[Path(path).name] = {
            "format": b[:13].decode(errors="replace"), "lives": ram[0xDBE], "coins": ram[0xDBF],
            "x": w(0x94), "y": w(0x96), "player_animation": ram[0x71], "end_level_timer": ram[0x1493],
            "game_mode": ram[0x100], "powerup": ram[0x19], "translevel": ram[0x13BF],
            "timer": int("".join(str(d) for d in ram[0xF31:0xF34])),
        }
    _print(out, a.json)


def main(argv=None):
    p = argparse.ArgumentParser(prog="mel", description="Mario Evolution Lab")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="evolve a NEAT population")
    t.add_argument("--config", required=True)
    t.add_argument("--generations", type=int)
    t.add_argument("--workers", type=int)
    t.add_argument("--resume", help="neat-python checkpoint to continue from")
    t.add_argument("--runs-dir", default=str(LAB_ROOT / "runs"))
    t.add_argument("--quiet", action="store_true")
    t.set_defaults(func=cmd_train)

    for name, fn, help_ in (("evaluate", cmd_evaluate, "run the evaluation suite"),
                            ("replay", cmd_replay, "replay one episode headlessly")):
        e = sub.add_parser(name, help=help_)
        e.add_argument("--config", required=True, help="gives the agent's I/O contract and the suite")
        src = e.add_mutually_exclusive_group(required=True)
        src.add_argument("--agent", help="saved agent (.pkl.gz)")
        src.add_argument("--checkpoint", help="neat-python checkpoint (best evaluated genome)")
        e.add_argument("--all", action="store_true", help="every genome in the checkpoint")
        e.add_argument("--fitness", help="override the scoring rule (e.g. legacy)")
        e.add_argument("--noop-max", type=int)
        e.add_argument("--out")
        if name == "evaluate":
            e.add_argument("--states")
            e.add_argument("--seeds")
            e.add_argument("--max-frames", type=int)
        else:
            e.add_argument("--state")
            e.add_argument("--seed", type=int, default=0)
            e.add_argument("--video", help="write an MP4 here")
            e.add_argument("--scale", type=int, default=2)
        e.set_defaults(func=fn)

    d = sub.add_parser("doctor", help="check emulator, ROM, legacy files and a short probe")
    d.add_argument("--states", default="YoshiIsland2Yellow")
    d.add_argument("--frames", type=int, default=300)
    d.set_defaults(func=cmd_doctor)

    s = sub.add_parser("inspect-state", help="read RAM fields from save states")
    s.add_argument("files", nargs="+")
    s.set_defaults(func=cmd_inspect_state)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
