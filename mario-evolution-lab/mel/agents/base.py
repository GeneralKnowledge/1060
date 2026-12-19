"""The agent contract every controller implements."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Agent(ABC):
    """Maps an observation vector to 12 button outputs (see actions.py)."""

    #: Short name of the agent family, recorded in results ("neat", "ppo", ...).
    kind: str = "agent"

    @abstractmethod
    def act(self, observation) -> list[float]:
        """Return 12 raw outputs; the environment's decoder turns them into buttons."""

    @abstractmethod
    def reset(self) -> None:
        """Clear recurrent state before a new episode."""

    @abstractmethod
    def save(self, path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path) -> "Agent": ...

    def describe(self) -> dict:
        return {"kind": self.kind}
