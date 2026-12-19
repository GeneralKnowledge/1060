"""The quantised-tensor contract (Stage 4 copies the quantisers from nnuec/quant.py)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QTensor:
    codes: np.ndarray        # integer codes, same shape as the weight
    scales: np.ndarray       # one per group
    bits: float              # storage bits per code (1.6 for 5-trits-per-byte ternary)
    levels: int              # distinct code values allowed
    axis: int
    group: int
    zero: float = 0.0
    scale_bits: int = 16
    midrise: bool = False


SCHEMES = ("int8", "int6", "int4", "int3", "int2", "midrise4", "midrise2", "ternary", "binary", "keep", "zero")
