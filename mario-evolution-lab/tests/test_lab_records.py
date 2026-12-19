import gzip
import json

import numpy as np
import pytest

from mel.agents.neat_agent import NeatAgent
from mel.environments.mario import EnvConfig, make_env
from mel.environments.structured import RamView, StructuredEncoder
from mel.environments.synthetic import SyntheticGame, SyntheticView
from mel.evaluation.compare import compare
from mel.evaluation.harness import evaluate_agent
from mel.evaluation.report import build_report
from mel.evaluation.traces import decode_trace, encode_trace, replay_trace
from mel.evolution.budget import Budget, StopTraining
from mel.evolution.neat_runner import train
from mel.storage.experiments import RunDir
from mel.config import LAB_ROOT, load_config


def test_trace_roundtrip():
    rng = np.random.default_rng(0)
    masks = (rng.random((500, 12)) < 0.2).astype(np.uint8)
    masks[100:300] = masks[100]  # long run
    t = encode_trace(masks)
    assert len(t) < 500 and np.array_equal(decode_trace(t), masks)


def test_every_episode_is_recorded_and_replays_exactly(tmp_path, smoke_cfg):
    s = train(smoke_cfg(env={"noop_max": 15}), tmp_path, quiet=True)
    run = RunDir(s["run_dir"])
    with gzip.open(run.path / "episodes" / "gen-00001.jsonl.gz", "rt") as fh:
        genomes = [json.loads(line) for line in fh]
    pop = run.read_jsonl("metrics.jsonl")[1]["population"]
    assert len(genomes) == pop  # all of them, not just the best
    assert all("trace" in g["episodes"][0] and "parents" in g for g in genomes)
    assert any(g["parents"] for g in genomes)  # generation 1 has parents
    lineage = run.read_jsonl("lineage.jsonl")
    assert len(lineage) == sum(m["population"] for m in run.read_jsonl("metrics.jsonl"))
    cfg = json.loads((run.path / "manifest.json").read_text())["config"]
    env = make_env(EnvConfig.from_dict(cfg["env"]))
    for g in genomes[:5]:
        r = replay_trace(env, g["episodes"][0], cfg["fitness"]["name"], cfg["fitness"]["params"])
        assert r["identical"], r


def test_report_explains_the_run(tmp_path, smoke_cfg):
    s = train(smoke_cfg(), tmp_path, quiet=True)
    text = build_report(s["run_dir"])
    assert "What this run showed" in text and "Episodes ended by" in text
    assert "cluster at x" in text


def test_structured_grid_on_synthetic_and_real_ram():
    g = SyntheticGame(0)
    enc = StructuredEncoder(6)
    v = enc.encode(SyntheticView(g))
    assert v.shape == (173,)
    grid = v[:169].reshape(13, 13)
    # columns 0-4 are left of the level start (a wall); from Mario's column on:
    assert grid[8, 6:].sum() == 7 and grid[:7, 6:].sum() == 0  # ground two cells below, sky above
    state = LAB_ROOT / "legacy/original_neat/states/YoshiIsland2Yellow.state"
    if state.exists():
        raw = gzip.open(state).read()
        i = raw.find(b"RAM:")
        ram = raw[raw.index(b":", i + 4) + 1:][:0x20000]
        view = RamView(ram)
        assert (view.mario_x, view.mario_y) == (16, 352)
        assert "#" in enc.ascii(view).splitlines()[8]


def test_structured_and_hybrid_env_sizes():
    for mode, size in (("structured", 173), ("hybrid", 224 + 173)):
        env = make_env(EnvConfig(backend="synthetic", state="level-0", observation=mode, downscale=16))
        obs, _ = env.reset()
        assert obs.shape == (size,) == (env.observation_size,)


def test_input_mismatch_is_caught(tmp_path, smoke_cfg):
    with pytest.raises(ValueError, match="inputs"):
        train(smoke_cfg(env={"observation": "structured"}), tmp_path, quiet=True)


def test_heldout_states_are_reported_separately_and_compared(tmp_path, smoke_cfg):
    s = train(smoke_cfg(), tmp_path, quiet=True)
    agent = NeatAgent.load(RunDir(s["run_dir"]).path / "champions" / "best.pkl.gz")
    io = EnvConfig(backend="synthetic", state="level-0", downscale=16, max_frames=1500)
    r = evaluate_agent(agent, io, ["level-0"], [0, 1], 10, heldout_states=["level-3", "level-4"])
    assert r["summary"]["episodes"] == 2 and r["summary_unseen"]["episodes"] == 4
    c = compare(r, r)
    assert c["seen"]["progress_diff_mean"] == 0 and c["unseen"]["ties"] == 4


def test_config_rejects_heldout_overlap():
    with pytest.raises(ValueError, match="held-out"):
        load_config({"env": {"backend": "synthetic", "state": "level-0"},
                     "evaluation": {"heldout_states": ["level-0"]}})


def test_budget_stops_and_thermal_guard_pauses():
    b = Budget({"max_frames": 100}, {"pause_c": None})
    b.after_generation(0, 60, 1.0)
    with pytest.raises(StopTraining, match="frame budget"):
        b.after_generation(1, 60, 2.0)
    b = Budget({"stall_generations": 2}, {"pause_c": None})
    b.after_generation(0, 1, 5.0)
    b.after_generation(1, 1, 5.0)
    with pytest.raises(StopTraining, match="no improvement"):
        b.after_generation(2, 1, 4.0)
    temps = iter([92, 88, 80, 74])
    slept = []
    b = Budget({}, {"pause_c": 90, "resume_c": 75, "stop_c": 97}, read_temp=lambda: next(temps), sleep=slept.append)
    b.before_generation()
    assert len(slept) == 3 and b.usage()["max_cpu_temp_c"] == 92
    b = Budget({}, {"pause_c": 90, "stop_c": 97}, read_temp=lambda: 98, sleep=lambda s: None)
    with pytest.raises(StopTraining, match="stop"):
        b.before_generation()


def test_budget_stop_leaves_a_clean_run(tmp_path, smoke_cfg):
    s = train(smoke_cfg(training={"generations": 5, "budget": {"stall_generations": 1}}), tmp_path, quiet=True)
    assert s["status"].startswith("stopped") and s["budget"]["frames"] > 0
    assert (RunDir(s["run_dir"]).path / "champions" / "best.pkl.gz").is_file()


@pytest.mark.parametrize("workers", [1, 2])
def test_thermal_guard_runs_before_every_genome(tmp_path, smoke_cfg, monkeypatch, workers):
    import mel.evolution.budget as budget_mod

    calls = []

    def fake_temp():
        calls.append(1)
        return 50.0

    monkeypatch.setattr(budget_mod, "read_cpu_temp", fake_temp)
    s = train(smoke_cfg(training={"generations": 1, "thermal": {"pause_c": 85}}), tmp_path, workers=workers, quiet=True)
    pop = RunDir(s["run_dir"]).read_jsonl("metrics.jsonl")[0]["population"]
    assert len(calls) >= pop  # at least one reading per genome
