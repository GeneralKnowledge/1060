"""evolution-core contract prototype (Stage 2 of the core extraction RFC).

A library of parts that a lab calls; it never owns a training loop. Nothing here may
name a game, an engine or a hardware device. `resources` is optional and is not
imported by this package.
"""

from . import evaluation, experiments, hall_of_fame, heldout, populations, promotion  # noqa: F401

__all__ = ["evaluation", "experiments", "hall_of_fame", "heldout", "populations", "promotion"]
