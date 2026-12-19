from mel.agents.neat_agent import NeatAgent
from mel.environments.mario import EnvConfig
from mel.evaluation.harness import check_determinism, evaluate_agent
from mel.evolution.neat_runner import train
from mel.storage.experiments import RunDir

VOLATILE = {"eval_seconds", "frames_per_second"}


def _metrics(s):
    return [{k: v for k, v in m.items() if k not in VOLATILE} for m in RunDir(s["run_dir"]).read_jsonl("metrics.jsonl")]


def test_same_seed_same_evolution(tmp_path, smoke_cfg):
    a = train(smoke_cfg(), tmp_path, quiet=True)
    b = train(smoke_cfg(), tmp_path, quiet=True)
    assert _metrics(a) == _metrics(b)


def test_different_seed_different_evolution(tmp_path, smoke_cfg):
    a = train(smoke_cfg(), tmp_path, quiet=True)
    b = train(smoke_cfg(training={"seed": 99}), tmp_path, quiet=True)
    assert _metrics(a) != _metrics(b)


def test_worker_count_does_not_change_results(tmp_path, smoke_cfg):
    cfg = smoke_cfg(env={"noop_max": 20})
    a = train(cfg, tmp_path, workers=1, quiet=True)
    b = train(cfg, tmp_path, workers=2, quiet=True)
    assert _metrics(a) == _metrics(b)


def test_champion_replays_identically_and_evaluates(tmp_path, smoke_cfg):
    s = train(smoke_cfg(), tmp_path, quiet=True)
    agent = NeatAgent.load(RunDir(s["run_dir"]).path / "champions" / "best.pkl.gz")
    io = EnvConfig(backend="synthetic", state="level-0", downscale=16, max_frames=1500)
    d = check_determinism(agent, io, "level-0", seed=4, repeats=3)
    assert d["deterministic"] and not d["errors"]
    r = evaluate_agent(agent, io, ["level-0", "level-1"], [0, 1, 2], noop_max=10)
    assert r["summary"]["episodes"] == 6 and r["summary"]["errors"] == 0
    assert set(r["summary"]["per_state"]) == {"level-0", "level-1"}
