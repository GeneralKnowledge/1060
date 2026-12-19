"""Generic weight quantisers (no Stockfish knowledge).

Every quantiser takes a 2-D weight matrix and returns a `QTensor`: integer codes,
per-group float scales and the information needed to count real storage bits.
`dequant()` gives back float weights; an adapter rounds them onto whatever integer
grid its runtime uses.

Grouping: a matrix is split along `axis` into groups of `group` consecutive
elements (group=0 means the whole axis is one group, i.e. one scale per row/column).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class QTensor:
    codes: np.ndarray        # int8 codes, same shape as the weight
    scales: np.ndarray       # float32, one per group
    bits: float              # storage bits per code (1.6 for 5-trits-per-byte ternary)
    levels: int              # number of distinct code values allowed
    axis: int
    group: int
    zero: float = 0.0        # optional offset (unused for symmetric schemes)
    scale_bits: int = 16     # bits per stored scale (fp16)
    midrise: bool = False    # codes are odd integers (-(L-1)..L-1 step 2), no zero level

    def __post_init__(self):
        # Scales are stored as fp16, so every consumer (dequant, packed file, runtime)
        # sees exactly the stored value: round them once, here.
        if self.scale_bits == 16:
            self.scales = np.asarray(self.scales, np.float32).astype(np.float16).astype(np.float32)

    def dequant(self) -> np.ndarray:
        g = _expand(self.scales, self.codes.shape, self.axis, self.group)
        return self.codes.astype(np.float32) * g

    def storage_bits(self) -> int:
        return int(math.ceil(self.codes.size * self.bits)) + self.scales.size * self.scale_bits


def _groups(w: np.ndarray, axis: int, group: int) -> np.ndarray:
    """View w as (..., n_groups, group) with groups running along `axis`.

    If the axis length is not a multiple of `group`, the last group is zero-padded
    (zeros never change a group's max and are dropped again by _ungroup)."""
    a = np.moveaxis(w, axis, -1)
    n = a.shape[-1]
    g = n if group in (0, None) else group
    pad = (-n) % g
    if pad:
        a = np.concatenate([a, np.zeros(a.shape[:-1] + (pad,), a.dtype)], axis=-1)
    return a.reshape(a.shape[:-1] + ((n + pad) // g, g))


def _expand(scales: np.ndarray, shape, axis: int, group: int) -> np.ndarray:
    moved = list(shape)
    n = moved.pop(axis)
    g = n if group in (0, None) else group
    ng = -(-n // g)
    s = np.repeat(scales.reshape(tuple(moved) + (ng,)), g, axis=-1)[..., :n]
    return np.moveaxis(s, -1, axis)


def _ungroup(x: np.ndarray, shape, axis: int) -> np.ndarray:
    moved = list(shape)
    n = moved.pop(axis)
    flat = x.reshape(tuple(moved) + (-1,))[..., :n]
    return np.moveaxis(flat, -1, axis)


def uniform(w: np.ndarray, bits: int, axis: int = 0, group: int = 0,
            clip_search: bool = True) -> QTensor:
    """Symmetric uniform quantisation to `bits` bits (levels -(2^(b-1)-1)..2^(b-1)-1).

    With clip_search the clipping range per group is chosen from a small grid to
    minimise squared error (helps a lot below 4 bits).
    """
    qmax = 2 ** (bits - 1) - 1
    if qmax < 1:
        raise ValueError("use ternary()/binary() below 2 bits")
    x = _groups(w.astype(np.float32), axis, group)
    amax = np.abs(x).max(axis=-1, keepdims=True)
    amax[amax == 0] = 1.0
    best_s, best_err = None, None
    ratios = (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5) if clip_search else (1.0,)
    for r in ratios:
        s = amax * r / qmax
        q = np.clip(np.round(x / s), -qmax, qmax)
        err = ((q * s - x) ** 2).sum(axis=-1, keepdims=True)
        if best_err is None:
            best_s, best_err = s, err
        else:
            better = err < best_err
            best_s = np.where(better, s, best_s)
            best_err = np.where(better, err, best_err)
    q = np.clip(np.round(x / best_s), -qmax, qmax).astype(np.int8)
    return QTensor(_ungroup(q, w.shape, axis), best_s[..., 0].astype(np.float32).ravel(),
                   bits=bits, levels=2 * qmax + 1, axis=axis, group=group)


def ternary(w: np.ndarray, axis: int = 0, group: int = 0,
            thresholds=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)) -> QTensor:
    """Ternary {-s, 0, +s} per group.

    For each group several thresholds delta are tried (t * mean|w| for t in
    `thresholds`, TWN uses 0.7, and fractions of max|w|); the scale is the
    least-squares optimum mean(|w| > delta), and the lowest squared error wins. Stored at 1.6 bits/weight (5 trits per byte).
    """
    x = _groups(w.astype(np.float32), axis, group)
    a = np.abs(x)
    m = a.mean(axis=-1, keepdims=True)
    amax = a.max(axis=-1, keepdims=True)
    # candidate thresholds: TWN-style multiples of mean|w|, plus half of a clipped
    # max (what symmetric 2-bit rounding would use)
    deltas = [t * m for t in thresholds] + [amax * r / 2 for r in
                                            (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1)]
    best = None
    for delta in deltas:
        mask = a > delta
        cnt = np.maximum(mask.sum(axis=-1, keepdims=True), 1)
        s = (a * mask).sum(axis=-1, keepdims=True) / cnt
        err = ((np.sign(x) * mask * s - x) ** 2).sum(axis=-1, keepdims=True)
        if best is None:
            best = [s, mask, err]
        else:
            better = err < best[2]
            best = [np.where(better, s, best[0]), np.where(better, mask, best[1]),
                    np.where(better, err, best[2])]
    s, mask, _ = best
    s[s == 0] = 1.0
    q = (np.sign(x) * mask).astype(np.int8)
    return QTensor(_ungroup(q, w.shape, axis), s[..., 0].astype(np.float32).ravel(),
                   bits=8 / 5, levels=3, axis=axis, group=group)


def midrise(w: np.ndarray, bits: int, axis: int = 0, group: int = 0) -> QTensor:
    """Mid-rise uniform grid with 2^bits levels and no zero: (+-1, +-3, ...) * s/2.

    Uses every code at 2 bits (4 levels), unlike symmetric int2 which is ternary.
    The step is chosen per group from a clip grid to minimise squared error.
    """
    L = 2 ** bits
    top = L - 1                                       # largest odd code
    x = _groups(w.astype(np.float32), axis, group)
    amax = np.abs(x).max(axis=-1, keepdims=True)
    amax[amax == 0] = 1.0
    best_s, best_err = None, None
    for r in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        s = amax * r / top                            # value of code 1
        q = np.clip(2 * np.floor(x / (2 * s)) + 1, -top, top)
        err = ((q * s - x) ** 2).sum(axis=-1, keepdims=True)
        if best_err is None:
            best_s, best_err = s, err
        else:
            better = err < best_err
            best_s = np.where(better, s, best_s)
            best_err = np.where(better, err, best_err)
    q = np.clip(2 * np.floor(x / (2 * best_s)) + 1, -top, top).astype(np.int8)
    return QTensor(_ungroup(q, w.shape, axis), best_s[..., 0].astype(np.float32).ravel(),
                   bits=bits, levels=L, axis=axis, group=group, midrise=True)


def binary(w: np.ndarray, axis: int = 0, group: int = 0) -> QTensor:
    """Binary {-s, +s} per group, s = mean|w| (XNOR-net rule)."""
    x = _groups(w.astype(np.float32), axis, group)
    s = np.abs(x).mean(axis=-1, keepdims=True)
    s[s == 0] = 1.0
    q = np.where(x >= 0, 1, -1).astype(np.int8)
    return QTensor(_ungroup(q, w.shape, axis), s[..., 0].astype(np.float32).ravel(),
                   bits=1, levels=2, axis=axis, group=group)


def quantize(w: np.ndarray, scheme: str, axis: int = 0, group: int = 0) -> QTensor:
    """scheme: 'int8'...'int2' (symmetric, int2 = 3 levels), 'mr2'/'mr3' (mid-rise),
    'ternary', 'binary'."""
    if scheme.startswith("mr"):
        return midrise(w, int(scheme[2:]), axis, group)
    if scheme.startswith("int"):
        return uniform(w, int(scheme[3:]), axis, group)
    if scheme == "ternary":
        return ternary(w, axis, group)
    if scheme == "binary":
        return binary(w, axis, group)
    raise ValueError(scheme)


def entropy_bits(codes: np.ndarray) -> float:
    """Empirical zero-order entropy of the codes, in bits per code."""
    _, counts = np.unique(codes, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())
