"""Vectorised signed LEB128 (the encoding Stockfish uses for its big NNUE arrays).

Pure numpy, no Stockfish code. Decoding 20M+ values takes about a second.
"""

from __future__ import annotations

import numpy as np


def decode(buf: bytes | np.ndarray) -> np.ndarray:
    """Decode a run of signed LEB128 values into an int64 array."""
    b = np.frombuffer(buf, dtype=np.uint8) if not isinstance(buf, np.ndarray) else buf
    if b.size == 0:
        return np.zeros(0, dtype=np.int64)
    last = (b & 0x80) == 0
    ends = np.flatnonzero(last)
    if ends.size == 0 or ends[-1] != b.size - 1:
        raise ValueError("truncated LEB128 stream")
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1] + 1
    lengths = ends - starts + 1
    if lengths.max() > 5:
        raise ValueError("LEB128 value longer than 5 bytes")
    # position of each byte inside its value
    group = np.repeat(np.arange(ends.size), lengths)
    pos = np.arange(b.size) - starts[group]
    contrib = (b.astype(np.int64) & 0x7F) << (7 * pos)
    vals = np.add.reduceat(contrib, starts)
    shift = 7 * lengths
    neg = ((b[ends] & 0x40) != 0) & (shift < 32)
    vals[neg] -= np.int64(1) << shift[neg]
    # 5-byte values: wrap to int32 like the C++ reader
    vals = ((vals + (1 << 31)) % (1 << 32)) - (1 << 31)
    return vals


def encode(values: np.ndarray) -> bytes:
    """Encode integers as signed LEB128 (byte-identical to Stockfish's writer)."""
    v = np.asarray(values, dtype=np.int64)
    out = []
    # Stockfish's writer: emit 7 bits, stop when the rest is all sign bits.
    # Vectorised by number of bytes needed (1..5).
    nbytes = np.ones(v.size, dtype=np.int64)
    for k in range(1, 5):
        lo = -(1 << (7 * k - 1))
        hi = (1 << (7 * k - 1)) - 1
        nbytes += ((v < lo) | (v > hi)).astype(np.int64)
    total = int(nbytes.sum())
    res = np.empty(total, dtype=np.uint8)
    starts = np.concatenate([[0], np.cumsum(nbytes)[:-1]])
    for k in range(5):
        sel = nbytes > k
        byte = ((v[sel] >> (7 * k)) & 0x7F).astype(np.uint8)
        more = nbytes[sel] > k + 1
        byte[more] |= 0x80
        res[starts[sel] + k] = byte
    out.append(res.tobytes())
    return b"".join(out)
