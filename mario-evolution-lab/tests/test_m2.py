"""M2: multi-level training, paired starts, generalist champion, safety limits."""

import gzip
import json

import pytest

from mel.config import LAB_ROOT, load_config
from mel.evolution.budget import ThermalLog
from mel.evolution.neat_runner import episode_seed, generation_states, train
from mel.storage.experiments import RunDir

LEVELS = ["level-0", "level-1", "level-2", "level-3"]


def _episodes(run, gen):
    with gzip.open(RunDir(run).path / "episodes" / f"gen-{gen:05d}.jsonl.gz", "rt") as fh:
        return [json.loads(line) for line in fh]


def test_starts_are_paired_within_a_generation_and_vary_across():
    a = episode_seed(1, 0, "YoshiIsland1", 0)
    assert a == episode_seed(1, 0, "YoshiIsland1", 0)
    assert a != episode_seed(1, 1, "YoshiIsland1", 0) and a != episode_seed(1, 0, "YoshiIsland2Yellow", 0)


def test_level_rotation_is_seeded_and_covers_every_level():
    t = {"states": LEVELS, "states_per_generation": 2, "seed": 1}
    picks = [generation_states(t, g) for g in range(20)]
    assert all(len(p) == 2 for p in picks)
    assert picks == [generation_states(t, g) for g in range(20)]
    assert set().union(*map(set, picks)) == set(LEVELS)
    assert generation_states({"states": LEVELS, "seed": 1}, 3) == LEVELS


def test_every_genome_faces_the_same_levels_and_starts(tmp_path, smoke_cfg):
    cfg = smoke_cfg(env={"noop_max": 20}, training={"states": LEVELS, "states_per_generation": 2, "generations": 2},
                    evaluation={"states": LEVELS})
    s = train(cfg, tmp_path, quiet=True)
    for gen in range(2):
        rows = _episodes(s["run_dir"], gen)
        starts = {tuple((e["state"], e["seed"]) for e in r["episodes"]) for r in rows}
        assert len(starts) == 1 and len(next(iter(starts))) == 2
    metrics = RunDir(s["run_dir"]).read_jsonl("metrics.jsonl")
    assert all(len(m["levels"]) == 2 for m in metrics)


def test_generalist_champion_uses_validation_levels_only(tmp_path, smoke_cfg):
    cfg = smoke_cfg(training={"states": ["level-0"], "generations": 4, "validate_every": 2, "validate_top": 2},
                    evaluation={"states": ["level-0"], "validation_states": ["level-5", "level-6"],
                                "validation_seeds": [0, 1], "heldout_states": ["level-1"]})
    s = train(cfg, tmp_path, quiet=True)
    run = RunDir(s["run_dir"])
    val = run.read_jsonl("validation.jsonl")
    assert {v["generation"] for v in val} == {1, 3} and all(len(v["episodes"]) == 4 for v in val)
    assert {e["state"] for v in val for e in v["episodes"]} == {"level-5", "level-6"}
    assert (run.path / "champions" / "generalist.pkl.gz").is_file()
    assert s["generalist"]["key"] in {v["key"] for v in val}
    # Validation never reaches the training records or fitness.
    for gen in range(4):
        assert all(e["state"] == "level-0" for r in _episodes(s["run_dir"], gen) for e in r["episodes"])


def test_config_rejects_validation_overlap():
    with pytest.raises(ValueError, match="validation"):
        load_config({"env": {"backend": "synthetic", "state": "level-0"},
                     "training": {"states": ["level-0"]},
                     "evaluation": {"validation_states": ["level-0"]}})


def test_episode_wall_clock_cap_aborts_and_is_recorded(tmp_path, smoke_cfg):
    s = train(smoke_cfg(training={"generations": 1, "budget": {"max_episode_seconds": 0}}), tmp_path, quiet=True)
    run = RunDir(s["run_dir"])
    m = run.read_jsonl("metrics.jsonl")[0]
    assert m["aborted"] == m["population"] and s["aborted_genomes"] == m["population"]
    assert all("aborted" in str(f["errors"]) for f in run.read_jsonl("failures.jsonl"))


def test_hard_thermal_limit_aborts_inside_an_episode(tmp_path, smoke_cfg, monkeypatch):
    import mel.evolution.neat_runner as nr

    monkeypatch.setattr(nr, "read_cpu_temp", lambda: 99.0)
    s = train(smoke_cfg(training={"generations": 1, "thermal": {"pause_c": None, "stop_c": 95}}), tmp_path, quiet=True)
    fails = RunDir(s["run_dir"]).read_jsonl("failures.jsonl")
    assert fails and all("hard limit" in str(f["errors"]) for f in fails)


def test_generation_time_cap_skips_the_rest(tmp_path, smoke_cfg):
    s = train(smoke_cfg(training={"generations": 1, "budget": {"max_generation_minutes": 0}}), tmp_path, quiet=True)
    fails = RunDir(s["run_dir"]).read_jsonl("failures.jsonl")
    assert fails and all("generation time cap" in str(f["errors"]) for f in fails)


def test_temperature_is_logged_throughout(tmp_path):
    temps = iter([60.0, 70.0, 80.0] + [75.0] * 100)
    log = ThermalLog(tmp_path / "thermal.jsonl", interval=0.01, read_temp=lambda: next(temps)).start()
    import time

    time.sleep(0.1)
    out = log.stop()
    rows = [json.loads(line) for line in (tmp_path / "thermal.jsonl").read_text().splitlines()]
    assert out["samples"] == len(rows) >= 3 and out["max_c"] == 80.0


def test_train_writes_a_thermal_log(tmp_path, smoke_cfg):
    s = train(smoke_cfg(training={"generations": 1}), tmp_path, quiet=True)
    assert (RunDir(s["run_dir"]).path / "thermal.jsonl").is_file() and s["thermal_log"]["samples"] >= 1


@pytest.mark.parametrize("track", ["legacy", "modern", "structured"])
def test_m2_configs_load_with_separate_splits(track):
    cfg = load_config(LAB_ROOT / "configs" / f"m2_{track}.yaml")
    t, e = cfg["training"], cfg["evaluation"]
    assert len(t["states"]) == 4 and e["validation_states"] and e["heldout_states"]
    assert cfg["env"]["noop_max"] > 0
    assert cfg["fitness"]["name"] == ("legacy" if track == "legacy" else "progress_v2")


def test_obstacle_study_replays_deaths_and_compares_with_crossers(tmp_path, smoke_cfg):
    from collections import Counter

    from mel.environments.mario import EnvConfig, make_env
    from mel.environments.structured import StructuredEncoder
    from mel.environments.synthetic import SyntheticGame
    from mel.evaluation.obstacles import collect, study

    def gap_first(s):
        g = SyntheticGame(s)
        return g.gaps and (not g.walls or g.gaps[0][0] < g.walls[0][0])

    level = f"level-{next(s for s in range(100) if gap_first(s))}"
    cfg = smoke_cfg(env={"noop_max": 10, "state": level}, training={"generations": 4, "states": [level]})
    s = train(cfg, tmp_path / "runs", quiet=True)
    deaths = [e["components"]["max_x"] for g in range(4) for r in _episodes(s["run_dir"], g)
              for e in r["episodes"] if e["components"].get("died")]
    assert deaths, "the smoke run should contain deaths"
    x = Counter(d // 64 * 64 for d in deaths).most_common(1)[0][0]
    hits, _ = collect(s["run_dir"], x, x + 63)
    assert hits
    out = study(lambda st: make_env(EnvConfig.from_dict(dict(cfg["env"], state=st))), s["run_dir"],
                tmp_path / "study", x, x + 63, cfg["fitness"]["name"], cfg["fitness"]["params"],
                limit=4, crossers_limit=4, grid=StructuredEncoder(6))
    data = json.loads((tmp_path / "study" / "deaths.json").read_text())
    assert out["studied"] == len(data["episodes"]) == min(4, len(hits))
    for row in data["episodes"]:
        assert row["jump"] and row["cause"] and row["last_90_frames"]
        assert row["death_frame"] is not None  # the replay reproduced the death
        assert row["sheet"] and (tmp_path / "study" / "sheets").joinpath(row["sheet"].split("/")[-1]).is_file()
    assert (tmp_path / "study" / "OBSTACLE.md").read_text().startswith("# Obstacle study")


def test_sticky_actions_repeat_buttons_reproducibly_and_replay_exactly():
    import numpy as np

    from mel.environments.mario import EnvConfig, make_env
    from mel.evaluation.episode import run_episode
    from mel.evaluation.traces import encode_trace, replay_trace

    class Flip:  # alternates RIGHT and RIGHT+B every step
        t = 0

        def reset(self):
            self.t = 0

        def act(self, obs):
            self.t += 1
            out = np.zeros(12)
            out[7] = 1.0
            out[0] = float(self.t % 2)
            return out

        def describe(self):
            return {"kind": "flip"}

    def play(p, seed):
        env = make_env(EnvConfig(backend="synthetic", state="level-0", max_frames=400, sticky_prob=p))
        r = run_episode(Flip(), env, "progress_v1", {"stall_frames": 400, "max_frames": 400}, seed=seed,
                        keep_actions=True)
        return env, r

    _, off = play(0.0, 1)
    assert off.error is None and off.frames > 50
    acts = np.array(off.actions)
    assert (acts[1:, 0] != acts[:-1, 0]).all()  # no stickiness: B toggles every step
    env, on = play(0.25, 1)
    a = np.array(on.actions)
    repeats = (a[1:, 0] == a[:-1, 0]).mean()
    # each stick repeats twice for an alternating agent (its next choice equals
    # the stuck buttons), so ~2p(1-p) + p^2 of steps repeat
    assert 0.3 < repeats < 0.6
    assert play(0.25, 1)[1].action_hash == on.action_hash  # same seed, same sticks
    assert play(0.25, 2)[1].action_hash != on.action_hash
    rec = on.to_dict(with_trace=True)
    assert rec["trace"] == encode_trace(a)
    env_replay = make_env(EnvConfig(backend="synthetic", state="level-0", max_frames=400, sticky_prob=0.25))
    assert replay_trace(env_replay, rec, "progress_v1", {"stall_frames": 400, "max_frames": 400})["identical"]


@pytest.mark.parametrize("arm", ["sticky", "varied", "both"])
def test_sticky_varied_arms_differ_from_reference_only_where_intended(arm):
    ref = load_config(LAB_ROOT / "configs" / "m2_structured_p100.yaml")
    cfg = load_config(LAB_ROOT / "configs" / f"m2s_{arm}.yaml")
    assert cfg["env"]["sticky_prob"] == (0.0 if arm == "varied" else 0.25)
    assert (len(cfg["training"]["states"]) > 4) == (arm != "sticky")
    assert set(ref["training"]["states"]) <= set(cfg["training"]["states"])
    for k in ("evaluation", "neat_config", "fitness"):
        assert cfg[k] == ref[k]
    assert {**cfg["training"], "states": None} == {**ref["training"], "states": None}
    assert {**cfg["env"], "sticky_prob": 0.0} == ref["env"]


def test_scripted_baselines_are_deterministic_and_reported(tmp_path):
    from mel.agents.scripted import ScriptedAgent
    from mel.environments.mario import EnvConfig
    from mel.evaluation.harness import evaluate_agent

    env = EnvConfig(backend="synthetic", state="level-0", max_frames=1500)
    runs = [evaluate_agent(ScriptedAgent(p), env, ["level-0"], [0, 1], 10, "progress_v1",
                           {"stall_frames": 100, "max_frames": 1500}, heldout_states=["level-1"])
            for p in ScriptedAgent.POLICIES for _ in range(2)]
    for a, b in zip(runs[::2], runs[1::2]):
        assert [e["action_hash"] for e in a["episodes"]] == [e["action_hash"] for e in b["episodes"]]
        assert a["summary_unseen"] is not None and a["agent"]["kind"] == "scripted"
    with pytest.raises(ValueError):
        ScriptedAgent("teleport")
