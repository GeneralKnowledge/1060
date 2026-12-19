"""Container migration contract.

Three separate guarantees, tested separately:
  1. Legacy nnuec containers still load (LegacyReader "nnuec-pack").
  2. Legacy PCM1 files still load (LegacyReader "pcm1").
  3. The new writer is deterministic: the same input gives the same bytes and the
     payload checksum in its header verifies.

Legacy files are NOT required to re-encode to identical new-format bytes. They are
required to decode to identical contents: same tensor names, dtypes, shapes and
values, and the same metadata. Legacy readers stay until every dependent experiment
has migrated.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Mapping, Protocol

import numpy as np


@dataclass
class Decoded:
    tensors: Mapping[str, np.ndarray]    # reconstructed tensors (what inference sees)
    meta: Mapping = field(default_factory=dict)
    fmt: str = ""                        # which reader produced it


class Reader(Protocol):
    name: str

    def sniff(self, blob: bytes) -> bool: ...
    def read(self, blob: bytes) -> Decoded: ...


class Writer(Protocol):
    name: str

    def write(self, tensors: Mapping, meta: Mapping) -> bytes: ...


@dataclass(frozen=True)
class Difference:
    where: str
    what: str


def differences(a: Decoded, b: Decoded, meta_keys: tuple | None = None) -> list[Difference]:
    """Content comparison: names, dtypes, shapes, exact values, then metadata
    (all keys, or only `meta_keys` when a format adds bookkeeping fields)."""
    out = []
    if set(a.tensors) != set(b.tensors):
        out.append(Difference("tensors", f"names differ: {sorted(set(a.tensors) ^ set(b.tensors))}"))
    for k in sorted(set(a.tensors) & set(b.tensors)):
        x, y = np.asarray(a.tensors[k]), np.asarray(b.tensors[k])
        if x.dtype != y.dtype:
            out.append(Difference(k, f"dtype {x.dtype} vs {y.dtype}"))
        elif x.shape != y.shape:
            out.append(Difference(k, f"shape {x.shape} vs {y.shape}"))
        elif x.tobytes() != y.tobytes():
            i = int(np.flatnonzero(x.reshape(-1).view(np.uint8) != y.reshape(-1).view(np.uint8))[0]) // x.itemsize
            out.append(Difference(k, f"first differing element {i}: {x.reshape(-1)[i]!r} vs {y.reshape(-1)[i]!r}"))
    keys = meta_keys if meta_keys is not None else tuple(sorted(set(a.meta) | set(b.meta)))
    for k in keys:
        if a.meta.get(k) != b.meta.get(k):
            out.append(Difference(f"meta.{k}", f"{a.meta.get(k)!r} vs {b.meta.get(k)!r}"))
    return out


def checksum(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_any(blob: bytes, readers: list) -> Decoded:
    hits = [r for r in readers if r.sniff(blob)]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} readers claim this blob: {[r.name for r in hits]}")
    return hits[0].read(blob)


def check_writer(writer: Writer, reader: Reader, tensors: Mapping, meta: Mapping) -> str:
    """Guarantee 3: two writes give identical bytes, and reading back gives the same
    contents. Returns the SHA-256 of the written bytes."""
    b1, b2 = writer.write(tensors, meta), writer.write(tensors, meta)
    if b1 != b2:
        raise AssertionError(f"{writer.name} is not deterministic")
    back = reader.read(b1)
    diffs = differences(Decoded(tensors, meta), back, meta_keys=tuple(meta))
    if diffs:
        raise AssertionError(f"{writer.name} round trip differs: {diffs[:3]}")
    return checksum(b1)
