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
            meta.append({"n": name, "q": e.levels, "midrise": e.midrise, "bits": e.bits,
                         "shape": list(e.codes.shape), "axis": e.axis,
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


def unpack_codes(buf: bytes, levels: int, count: int, midrise: bool = False) -> np.ndarray:
    """Inverse of pack_codes: -> int8 codes (odd integers for mid-rise grids)."""
    b = np.frombuffer(buf, np.uint8)
    if levels == 3:
        t = b.astype(np.int16)[:, None] // np.array([1, 3, 9, 27, 81], np.int16) % 3
        c = t.ravel()[:count] - 1
    elif levels == 2:
        c = np.where(np.unpackbits(b)[:count] > 0, 1, -1)
    else:
        bits = int(np.ceil(np.log2(levels)))
        off = levels // 2
        if bits == 8:
            u = b[:count].astype(np.int16)
        elif 8 % bits == 0:
            per = 8 // bits
            u = ((b[:, None] >> (np.arange(per, dtype=np.uint8) * bits)) & ((1 << bits) - 1)).ravel()[:count].astype(np.int16)
        else:
            bitarr = np.unpackbits(b, bitorder="little")[:count * bits].reshape(count, bits)
            u = (bitarr.astype(np.int16) << np.arange(bits, dtype=np.int16)).sum(1)
        c = u - off
    if midrise:
        c = 2 * (c + levels // 2) - (levels - 1)
    return c.astype(np.int8)


def unpack(blob: bytes) -> dict[str, object]:
    """Inverse of pack(): name -> QTensor | np.ndarray."""
    magic, hlen = struct.unpack_from("<4sI", blob, 0)
    if magic != b"NQC1":
        raise ValueError("not an NQC1 container")
    meta = json.loads(blob[8:8 + hlen])
    o = 8 + hlen
    out: dict[str, object] = {}
    for m in meta:
        if "q" in m:
            count = int(np.prod(m["shape"]))
            codes = unpack_codes(blob[o:o + m["codes"]], m["q"], count, m.get("midrise", False))
            o += m["codes"]
            scales = np.frombuffer(blob[o:o + m["scales"]], np.float16).astype(np.float32)
            o += m["scales"]
            out[m["n"]] = QTensor(codes.reshape(m["shape"]), scales, bits=m["bits"], levels=m["q"],
                                  axis=m["axis"], group=m["group"], midrise=m.get("midrise", False))
        else:
            a = np.frombuffer(blob[o:o + m["raw"]], np.dtype(m["dtype"])).reshape(m["shape"]).copy()
            o += m["raw"]
            out[m["n"]] = a
    return out


def materialise(entries: dict[str, object]) -> dict[str, np.ndarray]:
    """Container entries -> float/int tensors. Tiered tensors (see nnuec.mixed) are
    stored as '<name>.tier' (tier per row) plus '<name>.t<k>' (the rows of tier k);
    rows of a tier with no entry are zero (pruned)."""
    out: dict[str, np.ndarray] = {}
    tiered = {k[:-5] for k in entries if k.endswith(".tier")}
    for name in tiered:
        tier = entries[name + ".tier"]
        parts = {int(k.rsplit(".t", 1)[1]): v for k, v in entries.items()
                 if k.startswith(name + ".t") and k[len(name) + 2:].isdigit()}
        cols = next(iter(parts.values())).codes.shape[1] if parts else 0
        full = np.zeros((tier.size, cols), np.float32)
        for t, v in parts.items():
            rows = np.flatnonzero(tier == t)
            full[rows] = v.dequant() if isinstance(v, QTensor) else v
        out[name] = full
    for k, v in entries.items():
        if k.endswith(".tier") or any(k.startswith(n + ".t") and k[len(n) + 2:].isdigit() for n in tiered):
            continue
        out[k] = v.dequant() if isinstance(v, QTensor) else v
    return out
