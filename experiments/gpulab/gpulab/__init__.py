"""Shared GPU execution layer for the chess and poker workloads.

Knows nothing about chess or poker. It provides device setup with reproducibility
switches (device.py), host<->device staging and batching (batching.py), timing with
proper synchronisation (profile.py), memory measurement (memory.py), content hashes
(repro.py), and a batch-size sweep runner plus result records (sweep.py, report.py).

A workload (see workload.py) supplies inputs, a model, a reference implementation and
a comparison; this package runs it the same way on CPU and GPU.
"""

__version__ = "0.1.0"
