"""Reproducibility helpers: content hashes of arrays and derived seeds."""
from __future__ import annotations

import hashlib

import numpy as np
import torch


def array_hash(*arrays) -> str:
    """sha256 over dtype, shape and C-order bytes of each array (torch or numpy)."""
    h = hashlib.sha256()
    for a in arrays:
        if isinstance(a, torch.Tensor):
            a = a.detach().cpu().numpy()
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()[:16]


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_seed(base: int, *labels: str) -> int:
    h = hashlib.sha256(f"{base}/" .encode() + "/".join(labels).encode()).digest()
    return int.from_bytes(h[:4], "little")
