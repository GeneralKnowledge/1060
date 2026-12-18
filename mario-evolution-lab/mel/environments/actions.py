"""Controller action contract.

Every agent outputs 12 numbers, one per SNES button, in the emulator's own
button order (stable-retro's snes9x core). A decoder turns them into a 0/1
button mask. Two decoders exist and are recorded in each run's manifest:

``legacy_truncate``
    What the original marioworld.py effectively did. It passed the raw network
    outputs to ``env.step``; retro converts each one with ``int(value)``, so a
    sigmoid output only presses a button when it saturates to exactly 1.0. The
    original champions evolved under this rule (their outputs are 1.0 or ~0).

``threshold``
    A button is pressed when its output is >= 0.5. This is the modern rule.

``mask_start_select`` removes START and SELECT. The original ran retro's
default FILTERED action mode, which already drops them (they are in no valid
combo), so legacy runs keep the same effect by masking them here too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SNES_BUTTONS = ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
NUM_BUTTONS = len(SNES_BUTTONS)
BUTTON_INDEX = {name: i for i, name in enumerate(SNES_BUTTONS)}

DECODERS = ("legacy_truncate", "threshold")


class ActionContractError(ValueError):
    """Raised when an agent's output does not satisfy the action contract."""


@dataclass(frozen=True)
class ActionDecoder:
    mode: str = "threshold"
    threshold: float = 0.5
    mask_start_select: bool = True

    def __post_init__(self) -> None:
        if self.mode not in DECODERS:
            raise ValueError(f"unknown action decoder {self.mode!r}; expected one of {DECODERS}")

    def decode(self, outputs) -> np.ndarray:
        values = list(outputs)
        if len(values) != NUM_BUTTONS:
            raise ActionContractError(f"agent produced {len(values)} outputs, expected {NUM_BUTTONS}")
        mask = np.zeros(NUM_BUTTONS, dtype=np.uint8)
        for i, v in enumerate(values):
            v = float(v)
            if math.isnan(v):
                raise ActionContractError(f"output {i} ({SNES_BUTTONS[i]}) is NaN")
            if self.mode == "legacy_truncate":
                # retro does `int(value) << i`, which truncates toward zero.
                # The legacy activations (sigmoid, gauss) stay in [0, 1], where
                # that means "pressed only at exactly 1.0". Outside [0, 1] the
                # bits would leak into other buttons, so reject it instead.
                if not (0.0 <= v <= 1.0):
                    raise ActionContractError(
                        f"legacy decoder expects outputs in [0, 1], got {v} for {SNES_BUTTONS[i]}"
                    )
                mask[i] = 1 if int(v) == 1 else 0
            else:
                mask[i] = 1 if v >= self.threshold else 0
        if self.mask_start_select:
            mask[BUTTON_INDEX["START"]] = 0
            mask[BUTTON_INDEX["SELECT"]] = 0
        return mask


def describe(mask) -> str:
    """Readable form of a button mask, e.g. 'B+RIGHT'."""
    pressed = [SNES_BUTTONS[i] for i, v in enumerate(mask) if v]
    return "+".join(pressed) if pressed else "-"
