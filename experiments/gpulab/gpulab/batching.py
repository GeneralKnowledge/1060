"""Batching and host->device staging.

Staging keeps one pinned host buffer and one device buffer per input, sized for the
largest batch, so a stream of batches never allocates. Variable-length inputs (sparse
feature lists) are padded to a fixed width with a pad index.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch


def pad_rows(rows: Sequence[Sequence[int]], width: int | None = None, pad: int = -1,
             dtype=np.int64) -> np.ndarray:
    width = width or max((len(r) for r in rows), default=0)
    out = np.full((len(rows), width), pad, dtype=dtype)
    for i, r in enumerate(rows):
        if len(r) > width:
            raise ValueError(f"row {i} has {len(r)} entries > width {width}")
        out[i, :len(r)] = r
    return out


def tile(arrays: Sequence[np.ndarray], n: int) -> list[np.ndarray]:
    """First n rows, repeating the data if it is shorter than n (for large batch sizes)."""
    m = len(arrays[0])
    idx = np.arange(n) % m
    return [np.ascontiguousarray(a[idx]) for a in arrays]


def batches(n: int, size: int) -> Iterable[slice]:
    for s in range(0, n, size):
        yield slice(s, min(n, s + size))


class Staging:
    """Preallocated host (pinned on CUDA) + device buffers for a fixed set of inputs."""

    def __init__(self, examples: Sequence[np.ndarray], max_batch: int, dev: torch.device):
        self.dev = dev
        self.cuda = dev.type == "cuda"
        self.host, self.devbuf = [], []
        for a in examples:
            shape = (max_batch,) + tuple(a.shape[1:])
            t = torch.from_numpy(np.zeros(shape, dtype=a.dtype))
            if self.cuda:
                t = t.pin_memory()
                self.devbuf.append(torch.empty(shape, dtype=t.dtype, device=dev))
            self.host.append(t)

    def put(self, arrays: Sequence[np.ndarray]) -> list[torch.Tensor]:
        """Copy a batch in and return device views of it (async copy on CUDA)."""
        n = len(arrays[0])
        out = []
        for i, a in enumerate(arrays):
            h = self.host[i][:n]
            h.numpy()[...] = a
            if self.cuda:
                d = self.devbuf[i][:n]
                d.copy_(h, non_blocking=True)
                out.append(d)
            else:
                out.append(h)
        return out

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.host + self.devbuf)


def to_host(outputs) -> list[np.ndarray]:
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    return [o.detach().cpu().numpy() for o in outputs]
