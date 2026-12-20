"""What a workload provides to the shared layer.

A workload is independent of every other workload; it may import its own lab's code
(chess or poker) but the shared layer never does.
"""
from __future__ import annotations

from typing import Callable, Protocol, Sequence

import numpy as np
import torch


class Workload(Protocol):
    name: str
    variants: Sequence[str]          # e.g. ("exact",) or ("fp32", "fp16")

    def host_inputs(self) -> list[np.ndarray]:
        """The full evaluation set; first dimension = items."""

    def build(self, dev: torch.device, variant: str) -> Callable[..., object]:
        """A callable taking device tensors (one per input) and returning tensor(s)."""

    def reference(self, inputs: list[np.ndarray]) -> list[np.ndarray]:
        """CPU reference outputs (preferably the lab's own code) for the given inputs."""

    def compare(self, variant: str, out: list[np.ndarray], ref: list[np.ndarray]) -> dict:
        """Correctness record; must contain 'pass': bool."""

    def describe(self) -> dict:
        """Model size, provenance hashes, notes."""
