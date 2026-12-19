"""Columnar decision shards (uncompressed npz, sha256-checked)."""
from __future__ import annotations

import hashlib
import io

import numpy as np

COLUMNS = {
    "exact": np.uint8, "exact_len": np.int32, "X": np.float32, "mask": bool, "action": np.int8,
    "raise_frac": np.float32, "teacher_probs": np.float32, "outcome_bb": np.float32,
    "street": np.int8, "position": np.int8, "spr_band": np.int8, "multiway": bool, "allin_or_large": bool,
    "seed": np.int32, "deck": np.int32, "rotation": np.int8, "seat": np.int8,
}


def canonical(cols: dict) -> dict:
    """Cast to the stored dtypes, so hashes are taken over exactly what is written."""
    bad = set(cols) - set(COLUMNS)
    assert not bad, f"unknown columns {bad}"
    return {k: np.ascontiguousarray(np.asarray(v, dtype=COLUMNS[k])) for k, v in cols.items()}


def write(path: str, cols: dict) -> str:
    buf = io.BytesIO()
    np.savez(buf, **canonical(cols))
    data = buf.getvalue()
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def read(path: str, sha256: str | None = None) -> dict:
    data = open(path, "rb").read()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"shard checksum mismatch: {path}")
    with np.load(io.BytesIO(data)) as z:
        return {k: z[k] for k in z.files}
