"""E1 variant definitions and builder: Stockfish 18 net + spec -> fake-quantised net + size report.

A spec maps a tensor class to a quantiser setting. Fake quantisation: weights are
quantised by nnuec.quant, dequantised and rounded back onto Stockfish's integer
grid, so the unmodified Stockfish runtime plays with exactly the information the
packed container holds. Sizes are measured on the real packed container.

Tensor classes: ft.psq (HalfKAv2_hm piece-square weights, i16), ft.threat (threat
weights, i8, big net only), ft.psqt / ft.threat_psqt (i32 material-ish buckets),
dense (the 8 layer stacks' fc weights, i8). Biases are always kept exactly.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnuec import mixed, pack, quant, sf18  # noqa: E402

GRID = {"ft.psq": np.int16, "ft.threat": np.int8, "ft.psqt": np.int32,
        "ft.threat_psqt": np.int32, "dense": np.int8}

# Each setting: (scheme, axis, group). axis=0 on an (inputs, neurons) FT matrix
# means groups run over inputs, i.e. one scale per output neuron when group=0.
G = 64   # default group: 64 consecutive input features share one scale per neuron


def _ft(scheme, group=G):
    return {"ft.psq": (scheme, 0, group), "ft.threat": (scheme, 0, group) if scheme != "int8" else None}


VARIANTS = {
    "K0": {},                                     # original Stockfish 18 net
    "K1": {"ft.psq": ("int16", 0, 0)},            # null test: INT16 is what SF already stores
    "K2": _ft("int8"),                            # INT8 feature transformer
    "K3": _ft("int4"),                            # INT4
    "K4": _ft("mr2"),                             # INT2, 4 levels (mid-rise)
    "Kt": _ft("ternary"),                         # ternary {-s,0,+s}
    "Kb": _ft("binary"),                          # binary {-s,+s}
    # Size-budget candidates: also compress the PSQT buckets (i32 -> int8, per bucket)
    "M1": {**_ft("ternary"), "ft.psqt": ("int8", 0, G), "ft.threat_psqt": ("int8", 0, G)},
    "K3s": _ft("int4", 16),                       # INT4 with small groups (16)
    # Usage-tiered mixed precision: FT rows ranked by how often the input feature is
    # active on calibration games (not the evaluation positions); tiers by share of
    # activations. "zero" rows are pruned (rarely or never active).
    "U1": {"ft.psq": ("tiered", [(0.95, "int8"), (0.049, "int4"), (0.001, "ternary")]),
           "ft.psqt": ("int8", 0, G)},
    "U2": {"ft.psq": ("tiered", [(0.90, "int8"), (0.099, "int4"), (0.001, "zero")]),
           "ft.psqt": ("int8", 0, G)},
}


def tensor_class(name: str) -> str:
    if name.endswith(".bias"):
        return "bias"
    if name.startswith("ft."):
        return name
    return "dense"


def build(net: sf18.Net, spec: dict, importance: dict | None = None) -> tuple[sf18.Net, dict]:
    """importance: tensor name -> per-row importance (needed by "tiered" settings)."""
    out = net.copy()
    entries: dict[str, object] = {}
    stats = {"tensors": {}}
    for name, w in net.t.items():
        cls = tensor_class(name)
        setting = spec.get(cls)
        if cls == "bias" or setting is None or w.ndim != 2:
            entries[name] = w
            continue
        if setting[0] == "tiered":
            tiers = setting[1]
            tier = mixed.assign_tiers(importance[name].astype(np.float64), tiers)
            deq, parts = mixed.quantize_rows(w, tier, tiers)
            info = np.iinfo(GRID[cls])
            new = np.clip(np.round(deq), info.min, info.max).astype(w.dtype)
            out.t[name] = new
            entries[name + ".tier"] = tier.astype(np.uint8)
            for t, sch, q, rows in parts:
                if q is not None:
                    entries[f"{name}.t{t}"] = q
            diff = new.astype(np.float64) - w
            stats["tensors"][name] = {
                "scheme": "tiered", "tiers": [[f, sch] for f, sch in tiers],
                "rows_per_tier": [int((tier == i).sum()) for i in range(len(tiers))],
                "weights": int(w.size),
                "rel_rmse": float(np.sqrt((diff ** 2).mean() / max((w.astype(np.float64) ** 2).mean(), 1e-12)))}
            continue
        scheme, axis, group = setting
        if scheme == "int16":                     # exact: weights already are int16
            entries[name] = w
            stats["tensors"][name] = {"scheme": scheme, "weights": int(w.size), "rel_rmse": 0.0}
            continue
        qt = quant.quantize(w, scheme, axis, group)
        deq = qt.dequant()
        info = np.iinfo(GRID[cls])
        new = np.clip(np.round(deq), info.min, info.max).astype(w.dtype)
        out.t[name] = new
        entries[name] = qt
        diff = new.astype(np.float64) - w
        stats["tensors"][name] = {
            "scheme": scheme, "group": group, "weights": int(w.size),
            "rel_rmse": float(np.sqrt((diff ** 2).mean() / max((w.astype(np.float64) ** 2).mean(), 1e-12))),
            "zero_frac": float((qt.codes == 0).mean()),
            "entropy_bits": quant.entropy_bits(qt.codes),
        }
    stats.update(pack.size_report(entries))
    stats["_entries"] = entries
    return out, stats


def from_container(base: sf18.Net, blob: bytes) -> sf18.Net:
    """Rebuild the exact Stockfish net from a packed container (the inverse of build()'s
    packing): materialise every entry, then round and clip onto Stockfish's grid."""
    tensors = pack.materialise(pack.unpack(blob))
    net = base.copy()
    for name, w in net.t.items():
        v = tensors[name]
        cls = tensor_class(name)
        dt = GRID.get(cls, w.dtype.type)
        info = np.iinfo(dt)
        net.t[name] = np.clip(np.round(v), info.min, info.max).astype(w.dtype).reshape(w.shape)
    return net
