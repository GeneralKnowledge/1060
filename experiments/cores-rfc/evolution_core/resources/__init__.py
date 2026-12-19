"""Optional machine-safety parts (Stage 3; sources listed in README.md).
Not imported by `evolution_core`; a lab opts in explicitly. Accelerator
support is a further option inside it, never required.
"""

from __future__ import annotations

from typing import Protocol


class ThermalGuard(Protocol):
    pause_c: float
    abort_c: float

    def check(self) -> str:
        """'ok' | 'pause' | 'abort'. A reading that is unavailable returns 'ok' and is logged."""
        ...


class Slots(Protocol):
    """Resource slots by name (cpu, ram_mb and, only if the lab declares it, gpu)."""

    def claim(self, need: dict) -> bool: ...
    def release(self, need: dict) -> None: ...
