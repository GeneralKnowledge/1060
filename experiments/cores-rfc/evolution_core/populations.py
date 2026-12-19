"""Population contracts (filled in Stage 3; sources listed in README.md).

Optional: a lab whose own library already owns the population does not
use this module at all.
"""

from __future__ import annotations

from typing import Callable, Protocol, Sequence


class CandidateStore(Protocol):
    """Genomes are JSON dicts, deduplicated by canonical hash; lineage and events kept."""

    def add(self, population: str, genome: dict, parents: Sequence[int] = (), note: str = "") -> int: ...
    def get(self, cid: int) -> dict: ...
    def lineage(self, cid: int) -> dict: ...


class Funnel(Protocol):
    """Successive elimination. `cohort_key(candidate) -> hashable` replaces pcl's byte
    budgets, so a cohort can be a size budget, a population, a style or nothing."""

    def promote(self, store: CandidateStore, cohort_key: Callable[[dict], object]) -> int: ...


def nsga2_run(random_genome: Callable, mutate: Callable, crossover: Callable, evaluate: Callable,
              objectives: Sequence[str], generations: int, size: int, seed: int, log_path: str):
    """NSGA-II as in nnuec/evolve.py (Stage 3)."""
    raise NotImplementedError("Stage 3: copied from nnuec/evolve.py with golden tests")
