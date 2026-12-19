import json

import mel.evolution.neat_runner as runner
from mel.evolution.neat_runner import train
from mel.storage.experiments import RunDir


def test_training_writes_manifest_metrics_checkpoints_and_champion(tmp_path, smoke_cfg):
    s = train(smoke_cfg(), tmp_path, quiet=True)
    run = RunDir(s["run_dir"])
    manifest = json.loads((run.path / "manifest.json").read_text())
    for key in ("config", "code", "versions", "hardware", "neat_config_sha256"):
        assert key in manifest
    metrics = run.read_jsonl("metrics.jsonl")
    assert [m["generation"] for m in metrics] == [0, 1]
    assert all(m["failures"] == 0 and m["frames"] > 0 for m in metrics)
    assert (run.path / "champions" / "best.pkl.gz").is_file()
    assert any(p.name.startswith("neat-checkpoint-") for p in (run.path / "checkpoints").iterdir())


def test_resume_continues_from_checkpoint(tmp_path, smoke_cfg):
    s = train(smoke_cfg(), tmp_path, quiet=True)
    ck = sorted((RunDir(s["run_dir"]).path / "checkpoints").iterdir(), key=lambda p: int(p.name.rsplit("-", 1)[1]))[-1]
    s2 = train(smoke_cfg(), tmp_path, generations=1, resume=str(ck), quiet=True)
    metrics = RunDir(s2["run_dir"]).read_jsonl("metrics.jsonl")
    assert metrics[0]["generation"] == 2


def test_failing_agents_do_not_break_the_population(tmp_path, smoke_cfg, monkeypatch):
    class Flaky(runner.NeatAgent):
        def act(self, observation):
            if self.genome.key % 3 == 0:
                raise RuntimeError("boom")
            return super().act(observation)

    monkeypatch.setattr(runner, "NeatAgent", Flaky)
    s = train(smoke_cfg(), tmp_path, quiet=True)
    run = RunDir(s["run_dir"])
    metrics = run.read_jsonl("metrics.jsonl")
    assert metrics[0]["failures"] > 0
    failures = run.read_jsonl("failures.jsonl")
    assert failures and "boom" in failures[0]["errors"][0]
    assert s["status"] == "completed"


def test_bad_environment_is_isolated(tmp_path, smoke_cfg):
    cfg = smoke_cfg(training={"states": ["level-0", "level-oops"], "generations": 1})
    s = train(cfg, tmp_path, quiet=True)
    m = RunDir(s["run_dir"]).read_jsonl("metrics.jsonl")[0]
    assert m["failures"] == m["population"]  # every genome hit the broken state...
    assert s["status"] == "completed"  # ...and the run still finished
