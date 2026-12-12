"""GPU gate: the 9B stays resident on the GPU; perception may borrow what is left, one job at a time.

- One lock file (fcntl) serialises GPU work from this assistant: LLM requests and any transient GPU perception
  job take it, so a perception model never runs kernels while the 9B is generating.
- Before a perception job loads onto the GPU, the free VRAM (nvidia-smi; it counts the no-CUDA engine's memory
  even though it does not list the process) must cover the job's need plus a margin. Otherwise the job runs on
  CPU instead, and the reason is reported.
- The job's process exits when it is done, so its VRAM (including its CUDA context) is returned at once.
"""
import contextlib
import fcntl
import os
import subprocess
import time

LOCK_PATH = os.environ.get("MM_GPU_LOCK", "/tmp/mm-gpu.lock")


def gpu_free_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        free, total = (int(v) for v in out.split(","))
        return free, total
    except Exception:
        return None, None


class GpuGate:
    def __init__(self, margin_mb=int(os.environ.get("MM_GPU_MARGIN_MB", "300")), lock_path=LOCK_PATH):
        self.margin, self.path, self.last_reason = margin_mb, lock_path, ""
        self.waited_s = 0.0

    @contextlib.contextmanager
    def lock(self):
        t0 = time.time()
        with open(self.path, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.waited_s = time.time() - t0
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    @contextlib.contextmanager
    def lease(self, need_mb, who="job"):
        """Yields True if the job may use the GPU now (lock held for its duration), else False (run on CPU)."""
        with self.lock():
            free, total = gpu_free_mb()
            if free is None:
                self.last_reason = "no nvidia-smi"
                yield False
                return
            if free < need_mb + self.margin:
                self.last_reason = f"{free} MiB free < {need_mb}+{self.margin} needed by {who}"
                yield False
                return
            self.last_reason = f"{free} of {total} MiB free"
            yield True
