import numpy as np
import pytest

from poker.agents.neural import NeuralAgent, feature_samples, load
from tournaments.opponents import make


def test_legacy_checkpoint_needs_explicit_samples():
    w = load("training/checkpoints/bc.npz")
    with pytest.raises(ValueError):
        NeuralAgent(0, w)
    assert NeuralAgent(0, w, equity_samples=48).fb.samples == 48
    assert make("neural:training/checkpoints/bc.npz,samples=100", 0).fb.samples == 100


def test_checkpoint_value_is_used_and_mismatch_refused():
    w = dict(load("training/checkpoints/bc.npz"), feature_samples=np.int64(64))
    assert NeuralAgent(0, w).fb.samples == 64
    assert feature_samples(w, 64) == 64
    with pytest.raises(ValueError):
        NeuralAgent(0, w, equity_samples=48)


def test_policy_export_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    from training.policy import PolicyNet
    net = PolicyNet()
    net.load_legacy(torch.load("training/checkpoints/bc.pt"))
    assert "feature_samples" not in net.export()
    net.feature_samples.fill_(48)
    p = str(tmp_path / "n.npz")
    net.save_npz(p)
    assert NeuralAgent(0, load(p)).fb.samples == 48


def test_recorder_reuses_neural_features(monkeypatch):
    from poker.agents import neural
    from poker.representation import features
    from sim.play import Job, run

    seen, calls = [], {"tap": 0}
    real = features.FeatureBuilder.compute

    def spy(self, obs):
        x = real(self, obs)
        if self.samples == 48:  # the agent's builder
            seen.append(x.copy())
        else:
            calls["tap"] += 1
        return x

    monkeypatch.setattr(features.FeatureBuilder, "compute", spy)
    lineup = ["neural:training/checkpoints/bc.npz,samples=48", "random", "station", "tight", "aggressive", "balanced"]
    out = run(Job(lineup, 10007, 0, 2, record=[0]))
    X = out["decisions"][0]["X"]
    assert calls["tap"] == 0
    assert len(X) == len(seen) and np.array_equal(np.asarray(X), np.stack(seen))
