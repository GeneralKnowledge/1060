"""PCM1: a reproducible packed container for poker models (PC0 export format).

Layout: b"PCM1" | u32 header length | JSON header | payload.
The header lists every tensor (name, dtype, shape, byte offset, byte length, codec) and the SHA-256 of
the payload, plus free-form metadata (architecture, source checkpoint, provenance). The payload holds the
tensors in header order, little endian, each 64-byte aligned. Codec "raw" stores the dtype as is; later
PC1 codecs (int8/int4/ternary with scales) are stored packed and are decoded only by the inference code
that understands them, never expanded silently by the loader.
"""
from __future__ import annotations

import hashlib
import json
import struct

import numpy as np

MAGIC = b"PCM1"
ALIGN = 64
ORDER = ["mu", "sd", "W1", "b1", "W2", "b2", "Wp", "bp", "Wv", "bv"]


def pack(tensors: dict[str, np.ndarray], meta: dict) -> bytes:
    names = [n for n in ORDER if n in tensors] + sorted(n for n in tensors if n not in ORDER)
    entries, chunks, off = [], [], 0
    for n in names:
        a = np.ascontiguousarray(tensors[n])
        b = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        pad = (-off) % ALIGN
        chunks.append(b"\0" * pad)
        off += pad
        entries.append({"name": n, "dtype": a.dtype.str.lstrip("<>|="), "shape": list(a.shape),
                        "offset": off, "nbytes": len(b), "codec": "raw"})
        chunks.append(b)
        off += len(b)
    payload = b"".join(chunks)
    header = {"format": "PCM1", "tensors": entries, "payload_sha256": hashlib.sha256(payload).hexdigest(),
              "meta": meta}
    h = json.dumps(header, sort_keys=True).encode()
    return MAGIC + struct.pack("<I", len(h)) + h + payload


def unpack(blob: bytes) -> tuple[dict[str, np.ndarray], dict]:
    assert blob[:4] == MAGIC, "not a PCM1 file"
    (hl,) = struct.unpack("<I", blob[4:8])
    header = json.loads(blob[8:8 + hl])
    payload = blob[8 + hl:]
    if hashlib.sha256(payload).hexdigest() != header["payload_sha256"]:
        raise ValueError("payload checksum mismatch")
    out = {}
    for e in header["tensors"]:
        if e["codec"] != "raw":
            raise NotImplementedError(f"codec {e['codec']} needs its own kernel")
        dt = np.dtype(e["dtype"]).newbyteorder("<")
        out[e["name"]] = np.frombuffer(payload, dt, count=int(np.prod(e["shape"])),
                                       offset=e["offset"]).reshape(e["shape"])
    return out, header


def save(path: str, tensors: dict, meta: dict) -> None:
    with open(path, "wb") as f:
        f.write(pack(tensors, meta))


def load(path: str):
    with open(path, "rb") as f:
        return unpack(f.read())
