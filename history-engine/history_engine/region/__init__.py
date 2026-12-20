"""Regional Society Test (R1): many settlements, one shared world state.

Spec: https://claude.ai/artifact/6pQFAJ2LkxUMPb5yufN2c1. Stage R1 builds the
regional settlement network: a generic loader that picks settlements from data
(`load.py`), one shared `settlements.Economy` with full and sampled households
and logged promotion (`state.py`), and the six-phase weekly loop with a
region-wide invariant audit (`run.py`). Nothing here names a place, a person or
a period: those come from a region config in `data/`.

The village (`people/`) is not wired in yet: putting its people into every
settlement is stage R3, after Living World Integration 1 has passed.
"""

from .load import load_config, load_region
from .run import Run, run_region
from .state import Region

__all__ = ["Region", "Run", "load_config", "load_region", "run_region"]
