"""Torch policy/value network matching poker/agents/neural.py (numpy forward at play time)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from poker.agents.neural import ACTIONS
from poker.representation.features import NAMES


class PolicyNet(nn.Module):
    def __init__(self, hidden: int = 128, d_in: int = len(NAMES), n_act: int = len(ACTIONS)):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))
        self.register_buffer("feature_samples", torch.tensor(0, dtype=torch.int64))  # 0 = unknown
        self.l1 = nn.Linear(d_in, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.pi = nn.Linear(hidden, n_act)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x, mask):
        z = (x - self.mu) / self.sd
        h = torch.relu(self.l2(torch.relu(self.l1(z))))
        logits = self.pi(h).masked_fill(~mask, -1e9)
        return logits, self.v(h).squeeze(-1)

    def export(self) -> dict:
        """Weights in the layout NeuralAgent expects (numpy, float32)."""
        g = lambda t: t.detach().float().cpu().numpy()
        return {"mu": g(self.mu), "sd": g(self.sd), "W1": g(self.l1.weight).T.copy(), "b1": g(self.l1.bias),
                "W2": g(self.l2.weight).T.copy(), "b2": g(self.l2.bias), "Wp": g(self.pi.weight).T.copy(),
                "bp": g(self.pi.bias), "Wv": g(self.v.weight).T.copy(), "bv": g(self.v.bias),
                **({"feature_samples": np.int64(self.feature_samples)} if int(self.feature_samples) else {})}

    def load_legacy(self, state: dict) -> None:
        """Load a state dict saved before feature_samples existed (it stays 0 = unknown)."""
        state = dict(state)
        state.setdefault("feature_samples", torch.tensor(0, dtype=torch.int64))
        self.load_state_dict(state)

    def save_npz(self, path: str) -> None:
        np.savez(path, **self.export())
