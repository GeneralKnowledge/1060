"""Quantisation-aware training helpers (PyTorch, model-independent).

Fake quantisers with a straight-through estimator: the forward pass sees the
quantised weight, the backward pass treats quantisation as identity. Groups run
along axis 0 of a 2-D weight (rows = inputs), `group` rows per scale per column,
matching nnuec.quant's axis=0 grouping, so `to_qtensor` exports exactly what was
trained.
"""

from __future__ import annotations

import numpy as np
import torch

from .quant import QTensor


def _grouped(w: torch.Tensor, group: int) -> torch.Tensor:
    n, m = w.shape
    return w.reshape(n // group, group, m)          # (groups, group, cols)


def ternary_q(w: torch.Tensor, group: int, t: float = 0.7):
    """Codes in {-1,0,1} and per-(group, column) scales; TWN threshold t*mean|w|."""
    g = _grouped(w, group)
    a = g.abs()
    delta = t * a.mean(1, keepdim=True)
    mask = (a > delta).to(w.dtype)
    s = (a * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
    codes = torch.sign(g) * mask
    return codes, s


def intk_q(w: torch.Tensor, group: int, bits: int):
    qmax = 2 ** (bits - 1) - 1
    g = _grouped(w, group)
    s = g.abs().amax(1, keepdim=True).clamp(min=1e-8) / qmax
    codes = torch.clamp(torch.round(g / s), -qmax, qmax)
    return codes, s


def fake_quant(w: torch.Tensor, scheme: str, group: int) -> torch.Tensor:
    if scheme == "ternary":
        codes, s = ternary_q(w, group)
    elif scheme.startswith("int"):
        codes, s = intk_q(w, group, int(scheme[3:]))
    else:
        raise ValueError(scheme)
    q = (codes * s).reshape(w.shape)
    return w + (q - w).detach()                      # straight-through


@torch.no_grad()
def to_qtensor(w: torch.Tensor, scheme: str, group: int) -> QTensor:
    if scheme == "ternary":
        codes, s = ternary_q(w, group)
        bits, levels = 8 / 5, 3
    else:
        b = int(scheme[3:])
        codes, s = intk_q(w, group, b)
        bits, levels = b, 2 ** b - 1
    codes = codes.reshape(w.shape).to(torch.int8).numpy()
    # nnuec.quant stores scales as (cols, groups)
    scales = s[:, 0, :].T.contiguous().numpy().astype(np.float32).ravel()
    return QTensor(codes, scales, bits=bits, levels=levels, axis=0, group=group)
