"""Real packed containers, so sizes are measured on bytes, not estimated.

A container is a list of named entries; each entry is either a QTensor (codes
bit-packed + fp16 scales) or a raw integer array (kept at its dtype). `pack()`
returns bytes; `size_report()` gives raw, packed and packed+xz sizes.
"""

from __future__ import annotations

import json
import lzma
import struct

import numpy as np

from .quant import QTensor


def pack_codes(codes: np.ndarray, levels: int, midrise: bool = False) -> bytes:
    c = codes.ravel().astype(np.int16)
    if midrise:                           # odd codes -> 0..levels-1, then plain packing
        c = (c + levels - 1) // 2 - levels // 2
    if levels == 3:                       # 5 trits per byte (3^5 = 243)
        t = (c + 1).astype(np.uint16)
        pad = (-t.size) % 5
        t = np.concatenate([t, np.zeros(pad, np.uint16)]).reshape(-1, 5)
        return (t @ np.array([1, 3, 9, 27, 81], np.uint16)).astype(np.uint8).tobytes()
    if levels == 2:
        return np.packbits((c > 0).astype(np.uint8)).tobytes()
    bits = int(np.ceil(np.log2(levels)))
    off = levels // 2
    u = (c + off).astype(np.uint32)
    if bits == 8:
        return u.astype(np.uint8).tobytes()
    per = 8 // bits if 8 % bits == 0 else 0
    if per:
        pad = (-u.size) % per
        u = np.concatenate([u, np.zeros(pad, np.uint32)]).reshape(-1, per)
        shifts = np.arange(per, dtype=np.uint32) * bits
        return (u << shifts).sum(axis=1).astype(np.uint8).tobytes()
    # generic bit stream (e.g. 3 bits)
    bitarr = ((u[:, None] >> np.arange(bits, dtype=np.uint32)) & 1).astype(np.uint8)
    return np.packbits(bitarr.ravel(), bitorder="little").tobytes()


def pack(entries: dict[str, object]) -> bytes:
    """entries: name -> QTensor | np.ndarray (stored raw)."""
    meta, blobs = [], []
    for name, e in entries.items():
        if isinstance(e, QTensor):
            b = pack_codes(e.codes, e.levels, e.midrise)
            s = e.scales.astype(np.float16).tobytes()
            meta.append({"n": name, "q": e.levels, "shape": list(e.codes.shape), "axis": e.axis,
                         "group": e.group, "codes": len(b), "scales": len(s)})
            blobs += [b, s]
        else:
            a = np.ascontiguousarray(e)
            b = a.tobytes()
            meta.append({"n": name, "dtype": str(a.dtype), "shape": list(a.shape), "raw": len(b)})
            blobs.append(b)
    head = json.dumps(meta, separators=(",", ":")).encode()
    return struct.pack("<4sI", b"NQC1", len(head)) + head + b"".join(blobs)


def size_report(entries: dict[str, object]) -> dict[str, int]:
    blob = pack(entries)
    return {"packed_bytes": len(blob),
            "packed_xz_bytes": len(lzma.compress(blob, preset=9 | lzma.PRESET_EXTREME))}
