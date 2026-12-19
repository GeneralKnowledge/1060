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
    t = cfg["training"]
    if a.pause_c is not None:
        t["thermal"]["pause_c"] = a.pause_c
    if a.resume_c is not None:
        t["thermal"]["resume_c"] = a.resume_c
    if a.max_minutes is not None:
        t["budget"]["max_minutes"] = a.max_minutes
    # Progress lines (ours and neat-python's) go to stderr so --json stays clean.
    with contextlib.redirect_stdout(sys.stderr):
        summary = train(cfg, a.runs_dir, generations=a.generations, resume=a.resume, workers=a.workers, quiet=a.quiet)
    _print(summary, a.json)


def _agents(a, cfg):
    from .agents.neat_agent import NeatAgent, genomes_from_checkpoint

    if getattr(a, "scripted", None):
        from .agents.scripted import ScriptedAgent

        return [ScriptedAgent(name) for name in a.scripted.split(",")]
    if a.agent:
        return [NeatAgent.load(a.agent)]
    gen, config, genomes = genomes_from_checkpoint(a.checkpoint)
    if getattr(a, "genome_key", None) is not None:
        genomes = [g for g in genomes if g.key == a.genome_key]
        if not genomes:
            raise SystemExit(f"genome {a.genome_key} not in {a.checkpoint}")
    elif not a.all:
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
    sticky = a.sticky if a.sticky is not None else ev.get("sticky_prob", 0.0)
    fit = a.fitness or ev["fitness"]["name"]
    params = {} if a.fitness else ev["fitness"].get("params", {})
    heldout = [] if a.states else ev.get("heldout_states", [])
    if a.heldout is not None:
        heldout = [x for x in a.heldout.split(",") if x]
    io_env = EnvConfig.from_dict(cfg["env"])
    results = []
    for agent in _agents(a, cfg):
        r = evaluate_agent(agent, io_env, states, seeds, noop, fit, params, max_frames=a.max_frames,
                           heldout_states=heldout, sticky_prob=sticky)
        results.append(r)
        for label, s in (("seen", r["summary"]), ("unseen", r.get("summary_unseen"))):
            if s:
                print(f"{json.dumps(r['agent'])} [{label}]: completion {s.get('completion_rate')}, progress "
                      f"{s.get('progress_mean')} ± {s.get('progress_std')}, errors {s['errors']}", file=sys.stderr)
    out = {"config": cfg["name"], "source": a.agent or a.checkpoint or f"scripted:{a.scripted}", "results": results}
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


def cmd_compare(a):
    from .evaluation.compare import compare

    A = json.loads(Path(a.a).read_text())["results"][0]
    B = json.loads(Path(a.b).read_text())["results"][0]
    out = compare(A, B)
    if a.json:
        print(json.dumps(out, indent=2))
        return
    print(f"A = {a.a}\nB = {a.b}")
    for split, r in out.items():
        print(f"[{split}] {r['pairs']} paired episodes: progress A {r['progress_a']:.1f} vs B {r['progress_b']:.1f} "
              f"(diff {r['progress_diff_mean']:+.1f}), completion A {r['completion_a']:.2f} vs B {r['completion_b']:.2f}; "
              f"B wins {r['wins_b']}, loses {r['losses_b']}, ties {r['ties']}, sign test p = {r['sign_test_p']:.3g}")


def cmd_report(a):
    from .evaluation.report import write_report

    path = write_report(a.run)
    print(path.read_text())


def cmd_replay_trace(a):
    """Replay a recorded training episode from its button trace and check it
    reproduces the recorded fitness exactly."""
    import gzip

    import cv2
    import numpy as np

    from .environments.mario import EnvConfig, make_env
    from .evaluation.traces import replay_trace

    run = Path(a.run)
    manifest = json.loads((run / "manifest.json").read_text())
    cfg = manifest["config"]
    record = None
    with gzip.open(run / "episodes" / f"gen-{a.generation:05d}.jsonl.gz", "rt") as fh:
        for line in fh:
            g = json.loads(line)
            if g["key"] == a.key:
                record = g["episodes"][a.episode]
                break
    if record is None:
        raise SystemExit(f"genome {a.key} not in generation {a.generation}")
    env = make_env(EnvConfig.from_dict(dict(cfg["env"], state=record["state"])))
    writer = None
    if a.video:
        writer = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 60, (512, 448))

    def on_frame(frame, _info):
        if writer is not None:
            big = np.repeat(np.repeat(frame, 2, axis=0), 2, axis=1)
            writer.write(cv2.cvtColor(big, cv2.COLOR_RGB2BGR))

    r = replay_trace(env, record, cfg["fitness"]["name"], cfg["fitness"].get("params"), frame_callback=on_frame)
    if writer is not None:
        writer.release()
    _print(r, a.json)
    if not r["identical"]:
        raise SystemExit(1)


def cmd_deaths(a):
    """Obstacle study: replay the episodes that died (or stalled) in an x
    range, with frames, grid, buttons and jump timing vs those that crossed."""
    from .environments.mario import EnvConfig, make_env
    from .environments.structured import StructuredEncoder
    from .evaluation.obstacles import study

    run = Path(a.run)
    cfg = json.loads((run / "manifest.json").read_text())["config"]
    envs = {}

    def env_for(state):
        if state not in envs:
            envs[state] = make_env(EnvConfig.from_dict(dict(cfg["env"], state=state)))
        return envs[state]

    out = a.out or str(run / f"obstacle-{a.x_min}-{a.x_max}")
    s = study(env_for, run, out, a.x_min, a.x_max, cfg["fitness"]["name"], cfg["fitness"].get("params"),
              states=a.states.split(",") if a.states else None, limit=a.limit, crossers_limit=a.crossers,
              approach=a.approach, kind=a.kind, save_states=not a.no_states, grid=StructuredEncoder(6))
    s["out"] = out
    _print(s, a.json)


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
                from .environments.structured import StructuredEncoder

                view = env.view()
                probes[state] = {"reset_info": info["raw"], "obs_shape": list(obs.shape),
                                 "x_after": trace[-1] if trace else None, "frames": len(trace),
                                 "speed_after": [view.x_speed, view.y_speed], "airborne_after": view.airborne,
                                 "sprites_after": view.sprites(),
                                 "grid_after": StructuredEncoder().ascii(view).splitlines()}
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
        if a.grid:
            from .environments.structured import RamView, StructuredEncoder

            print(f"{Path(path).name} (M = Mario, # = solid, e = enemy):")
            print(StructuredEncoder(a.radius).ascii(RamView(ram)))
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
    t.add_argument("--pause-c", type=float, help="CPU °C at which to pause between generations")
    t.add_argument("--resume-c", type=float, help="CPU °C to cool down to before resuming")
    t.add_argument("--max-minutes", type=float, help="wall-clock budget for this run")
    t.set_defaults(func=cmd_train)

    for name, fn, help_ in (("evaluate", cmd_evaluate, "run the evaluation suite"),
                            ("replay", cmd_replay, "replay one episode headlessly")):
        e = sub.add_parser(name, help=help_)
        e.add_argument("--config", required=True, help="gives the agent's I/O contract and the suite")
        src = e.add_mutually_exclusive_group(required=True)
        src.add_argument("--agent", help="saved agent (.pkl.gz)")
        src.add_argument("--checkpoint", help="neat-python checkpoint (best evaluated genome)")
        src.add_argument("--scripted", help="fixed baselines, comma list: right,right_run,right_run_jump,right_run_spin,random")
        e.add_argument("--all", action="store_true", help="every genome in the checkpoint")
        e.add_argument("--genome-key", type=int, help="one genome of the checkpoint")
        e.add_argument("--fitness", help="override the scoring rule (e.g. legacy)")
        e.add_argument("--noop-max", type=int)
        e.add_argument("--sticky", type=float, help="sticky-action probability (evaluate; default evaluation.sticky_prob)")
        e.add_argument("--out")
        if name == "evaluate":
            e.add_argument("--states")
            e.add_argument("--heldout", help="comma list of unseen states ('' for none)")
            e.add_argument("--seeds")
            e.add_argument("--max-frames", type=int)
        else:
            e.add_argument("--state")
            e.add_argument("--seed", type=int, default=0)
            e.add_argument("--video", help="write an MP4 here")
            e.add_argument("--scale", type=int, default=2)
        e.set_defaults(func=fn)

    c = sub.add_parser("compare", help="paired comparison of two `evaluate --out` files (B vs A)")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(func=cmd_compare)

    r = sub.add_parser("report", help="write REPORT.md for a training run")
    r.add_argument("run")
    r.set_defaults(func=cmd_report)

    rt = sub.add_parser("replay-trace", help="replay a recorded episode from its button trace and verify it")
    rt.add_argument("--run", required=True)
    rt.add_argument("--generation", type=int, required=True)
    rt.add_argument("--key", type=int, required=True)
    rt.add_argument("--episode", type=int, default=0)
    rt.add_argument("--video")
    rt.set_defaults(func=cmd_replay_trace)

    dz = sub.add_parser("deaths", help="obstacle study: why episodes die (or stall) in an x range")
    dz.add_argument("run")
    dz.add_argument("--x-min", type=int, required=True)
    dz.add_argument("--x-max", type=int, required=True)
    dz.add_argument("--kind", choices=["death", "stall"], default="death")
    dz.add_argument("--states", help="comma-separated levels (default: all in the run)")
    dz.add_argument("--limit", type=int, default=24, help="episodes in the range to replay")
    dz.add_argument("--crossers", type=int, default=24, help="episodes that got past, for comparison")
    dz.add_argument("--approach", type=int, default=200, help="px before x-min where take-offs and save states count")
    dz.add_argument("--no-states", action="store_true", help="don't save approach save states")
    dz.add_argument("--out")
    dz.set_defaults(func=cmd_deaths)

    d = sub.add_parser("doctor", help="check emulator, ROM, legacy files and a short probe")
    d.add_argument("--states", default="YoshiIsland2Yellow")
    d.add_argument("--frames", type=int, default=300)
    d.set_defaults(func=cmd_doctor)

    s = sub.add_parser("inspect-state", help="read RAM fields from save states")
    s.add_argument("files", nargs="+")
    s.add_argument("--grid", action="store_true", help="also print the structured tile/sprite grid")
    s.add_argument("--radius", type=int, default=6)
    s.set_defaults(func=cmd_inspect_state)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
