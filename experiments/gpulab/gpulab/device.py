"""Device choice, reproducibility switches and an environment fingerprint."""
from __future__ import annotations

import os
import platform
import random

import numpy as np
import torch


def pick(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but torch.cuda.is_available() is False")
    return torch.device(name)


def deterministic(seed: int = 0, threads: int | None = None) -> None:
    """Same seeds everywhere, deterministic kernels, and no reduced-precision matmuls.

    TF32 is switched off: on Ampere and later it silently rounds fp32 matmul inputs to
    10-bit mantissas, which would break the integer-exact chess path.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if threads:
        torch.set_num_threads(threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def fingerprint(dev: torch.device) -> dict:
    """What a result depends on. No hostnames, users or paths."""
    fp = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(dev),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
    }
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(dev)
        fp.update({
            "gpu": p.name,
            "gpu_capability": f"{p.major}.{p.minor}",
            "gpu_mem_gib": round(p.total_memory / 2**30, 2),
            "gpu_sms": p.multi_processor_count,
            "cuda_runtime": torch.version.cuda,
        })
    return fp
