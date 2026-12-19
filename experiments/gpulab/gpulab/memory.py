"""Memory measurement: device peak (allocator) and host resident set."""
from __future__ import annotations

import os
from contextlib import contextmanager

import torch


def host_rss_bytes() -> int:
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return 0


def tensor_bytes(obj) -> int:
    """Bytes held by the tensors (parameters and buffers) of a module or dict."""
    if isinstance(obj, torch.nn.Module):
        ts = list(obj.parameters()) + list(obj.buffers())
    elif isinstance(obj, dict):
        ts = [v for v in obj.values() if isinstance(v, torch.Tensor)]
    else:
        ts = list(obj)
    return sum(t.numel() * t.element_size() for t in ts)


class Peak:
    def __init__(self):
        self.device_peak_bytes = 0
        self.host_rss_before = 0
        self.host_rss_after = 0

    def as_dict(self) -> dict:
        return {"device_peak_mib": round(self.device_peak_bytes / 2**20, 2),
                "host_rss_mib_after": round(self.host_rss_after / 2**20, 1),
                "host_rss_delta_mib": round((self.host_rss_after - self.host_rss_before) / 2**20, 1)}


@contextmanager
def peak(dev: torch.device):
    """Peak device memory allocated inside the block (0 on CPU) and host RSS change."""
    p = Peak()
    p.host_rss_before = host_rss_bytes()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    try:
        yield p
    finally:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            p.device_peak_bytes = torch.cuda.max_memory_allocated(dev)
        p.host_rss_after = host_rss_bytes()
