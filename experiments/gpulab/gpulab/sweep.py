"""Run a workload on one device: correctness first, then a batch-size sweep.

Two throughput modes per batch size:
  resident    inputs already on the device; times the model only.
  end_to_end  host arrays -> (pinned) staging -> device -> model -> outputs back on the
              host. This is what a CPU-side producer (search, table simulator) would see.
On CPU both modes are measured the same way (no transfer exists).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import batching, memory, profile, repro


def correctness(wl, dev, variant, model, inputs, chunk=8192) -> dict:
    t0 = time.perf_counter()
    ref = wl.reference(inputs)
    t_ref = time.perf_counter() - t0
    st = batching.Staging(inputs, min(chunk, len(inputs[0])), dev)
    outs = []
    with torch.inference_mode():
        for sl in batching.batches(len(inputs[0]), chunk):
            outs.append(batching.to_host(model(*st.put([a[sl] for a in inputs]))))
    out = [np.concatenate([o[i] for o in outs]) for i in range(len(outs[0]))]
    rec = wl.compare(variant, out, ref)
    rec.update({"items": len(inputs[0]), "reference_seconds": round(t_ref, 3),
                "output_hash": repro.array_hash(*out), "reference_hash": repro.array_hash(*ref)})
    return rec


def throughput(wl, dev, variant, model, inputs, batch_sizes, min_seconds=0.1, repeats=5) -> list[dict]:
    rows = []
    st = batching.Staging(inputs, max(batch_sizes), dev)
    for b in batch_sizes:
        host = batching.tile(inputs, b)
        resident = [torch.from_numpy(a).to(dev) for a in host]
        with torch.inference_mode():
            with memory.peak(dev) as pk:
                model(*resident)
            t_res = profile.time_fn(lambda: model(*resident), dev, repeats=repeats, min_seconds=min_seconds)
            t_e2e = profile.time_fn(lambda: batching.to_host(model(*st.put(host))), dev,
                                    repeats=repeats, min_seconds=min_seconds)
        rows.append({
            "batch": b,
            "resident_items_per_s": round(b / t_res["median_s"]),
            "resident_us_per_call": round(t_res["median_s"] * 1e6, 2),
            "e2e_items_per_s": round(b / t_e2e["median_s"]),
            "e2e_us_per_call": round(t_e2e["median_s"] * 1e6, 2),
            "e2e_p90_us_per_call": round(t_e2e["p90_s"] * 1e6, 2),
            **pk.as_dict(),
        })
        del resident
    return rows


def run(wl, dev, batch_sizes, correctness_items=None, min_seconds=0.1, repeats=5) -> dict:
    inputs = wl.host_inputs()
    if correctness_items:
        inputs_c = [a[:correctness_items] for a in inputs]
    else:
        inputs_c = inputs
    res = {"workload": wl.name, "describe": wl.describe(), "input_hash": repro.array_hash(*inputs),
           "variants": {}}
    variants = wl.variants_for(dev) if hasattr(wl, "variants_for") else wl.variants
    for v in variants:
        with memory.peak(dev) as pk:
            model = wl.build(dev, v)
        rec = {"build": pk.as_dict(), "weights_mib": round(getattr(model, "weight_bytes", 0) / 2**20, 3)}
        rec["correctness"] = correctness(wl, dev, v, model, inputs_c)
        ok = getattr(wl, "valid_batch", lambda _v, _b: True)
        rec["sweep"] = throughput(wl, dev, v, model, inputs, [b for b in batch_sizes if ok(v, b)],
                                  min_seconds, repeats)
        res["variants"][v] = rec
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return res
