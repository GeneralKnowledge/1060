#!/usr/bin/env python3
"""PTQ1_0 compatibility survey for any GGUF model (writes nothing).

PTQ1_0 is PrismML's ternary layout (128 weights + one fp16 scale in 28 bytes, 1.75 bpw), which our
no-CUDA engine runs directly from packed storage. This tool sorts every tensor of a model into:

  keep      should stay higher precision: 1-D tensors (norms, biases), small tensors, rows not a
            multiple of 128, and names like norm/ssm_a/ssm_d/conv1d
  exact     every 128-group is {-a, 0, +a} with a representable in fp16: PTQ1_0 stores it bit-exactly
  transform ternary values, but not one fp16 scale per 128 (e.g. two different per-64 scales, or a
            scale fp16 can't hold): exact in a PTQ1_0 variant, not in PTQ1_0 itself
  lossy     anything else: PTQ1_0 would change the weights; reports the relative weight error of
            PrismML-style absmax ternarisation per 128 (on a row sample) - an upper bound on what a
            careful ternary quantiser would lose, and the input for the mixed-precision step
            (best of absmax and BitNet-style absmean scaling per tensor, per 128-group scale)

Usage: python3 ptq1_compat.py MODEL.gguf|MODEL.safetensors [--sample-rows 256] [--json out.jsonl]
(.safetensors: plain F32/F16/BF16 tensors and BitNet b1.58 packed U8 + weight_scale)
Decodes F32/F16/BF16/Q8_0/Q4_0/Q2_0/PTQ1_0 natively; other types through gguf-py if importable
(pip gguf, or GGUF_PY=path/to/llama.cpp/gguf-py). Streams row slices; RAM stays well under 1 GB.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lbprep as lb  # noqa: E402

if os.environ.get("GGUF_PY"):
    sys.path.insert(0, os.environ["GGUF_PY"])
try:
    import gguf as _gguf  # type: ignore
    from gguf import quants as _quants  # type: ignore
except Exception:  # noqa: BLE001
    _gguf = _quants = None

F32, F16, Q4_0, Q8_0, BF16 = 0, 1, 2, 8, 30
NATIVE = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), Q8_0: (32, 34), Q4_0: (32, 18), 42: (64, 18), 143: (128, 28)}
KEEP_NAMES = re.compile(r"norm|ssm_a|ssm_d\b|ssm_dt|conv1d|bias|rope|pos_embd|_scale|scale$")


def block_info(ttype: int):
    if ttype in NATIVE:
        return NATIVE[ttype]
    if _gguf is not None:
        try:
            return _gguf.GGML_QUANT_SIZES[_gguf.GGMLQuantizationType(ttype)]
        except Exception:  # noqa: BLE001
            return None
    return None


def decode_rows(raw: np.ndarray, ttype: int, rows: int, inp: int) -> np.ndarray:
    """-> (rows, inp) float32 values exactly as the format defines them."""
    raw = np.asarray(raw)
    if ttype == F32:
        return raw.view(np.float32).reshape(rows, inp).copy()
    if ttype == F16:
        return raw.view(np.float16).reshape(rows, inp).astype(np.float32)
    if ttype == BF16:
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(rows, inp)
    if ttype == Q8_0:
        b = raw.reshape(rows, inp // 32, 34)
        d = b[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
        return (b[..., 2:].copy().view(np.int8).astype(np.float32) * d[..., None]).reshape(rows, inp)
    if ttype == Q4_0:
        b = raw.reshape(rows, inp // 32, 18)
        d = b[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
        q = b[..., 2:]
        v = np.concatenate([(q & 15).astype(np.int8), (q >> 4).astype(np.int8)], axis=-1) - 8
        return (v.astype(np.float32) * d[..., None]).reshape(rows, inp)
    if ttype in lb.TERNARY_TYPES:
        c, d = lb.ternary_decode(raw, ttype, rows, inp)
        return (c.astype(np.float32) * d[..., None]).reshape(rows, inp)
    if _quants is None:
        raise ValueError(f"type {ttype}: needs gguf-py")
    return np.asarray(_quants.dequantize(raw, _gguf.GGMLQuantizationType(ttype)), dtype=np.float32).reshape(rows, inp)


def classify_slice(w: np.ndarray) -> tuple[bool, bool, str]:
    """(ternary_per128_fp16, ternary_any_scale, reason) for a (rows, inp) slice, inp % 128 == 0."""
    g = w.reshape(w.shape[0], -1, 128)
    a = np.abs(g)
    amax = a.max(axis=-1, keepdims=True)
    tern = np.all((a == 0) | (a == amax), axis=-1)            # {-a, 0, +a} per 128
    if not tern.all():
        g64 = a.reshape(w.shape[0], -1, 2, 64)
        m64 = g64.max(axis=-1, keepdims=True)
        tern64 = np.all((g64 == 0) | (g64 == m64), axis=(-1, -2))
        if tern64.all():
            return False, True, "ternary per 64 with two scales per 128"
        return False, False, f"{100 * (1 - tern.mean()):.1f}% of 128-groups not ternary"
    s = amax[..., 0]
    if not np.array_equal(s.astype(np.float16).astype(np.float32), s):
        return False, True, "ternary, scale not exact in fp16"
    return True, True, ""


def absmax_ternary_err(w: np.ndarray) -> tuple[float, float]:
    """PrismML-style ternarisation per 128 (d = absmax, round(w/d)); returns (sum err^2, sum w^2)."""
    g = w.reshape(w.shape[0], -1, 128).astype(np.float32)
    d = np.abs(g).max(axis=-1, keepdims=True)
    d16 = d.astype(np.float16).astype(np.float32)
    q = np.clip(np.rint(g / np.where(d16 > 0, d16, 1)), -1, 1) * d16
    e = (q - g).astype(np.float64)
    # BitNet b1.58-style absmean scale per 128 (d = mean|w|, q = clip(round(w/d))): usually much better
    m = np.abs(g).mean(axis=-1, keepdims=True).astype(np.float16).astype(np.float32)
    q2 = np.clip(np.rint(g / np.where(m > 0, m, 1)), -1, 1) * m
    e2 = (q2 - g).astype(np.float64)
    return min(float(np.sum(e * e)), float(np.sum(e2 * e2))), float(np.sum(g.astype(np.float64) ** 2))


ST_DT = {"F32": (np.float32, 4), "F16": (np.float16, 2), "BF16": (None, 2), "U8": (np.uint8, 1), "I8": (np.int8, 1)}


def safetensors_items(path: str) -> list[dict]:
    """Tensors of a .safetensors file as survey items. BitNet b1.58 packing (HF transformers
    integrations/bitnet.py): a U8 weight of shape (out/4, in) holds 4 ternary values per byte, value i of
    byte j being row i*out/4 + j, code ((b >> 2i) & 3) - 1; '<name>_scale' ([1], BF16) gives
    W = codes / weight_scale (BitLinear: out = x_q W^T / (input_scale * weight_scale))."""
    import struct as _st
    with open(path, "rb") as f:
        (n,) = _st.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")

    def raw(meta):
        a, b = meta["data_offsets"]
        return mm[base + a: base + b]

    def to_f32(meta):
        r = np.asarray(raw(meta))
        if meta["dtype"] == "BF16":
            return (r.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return r.view(ST_DT[meta["dtype"]][0]).astype(np.float32)

    items = []
    for name, meta in hdr.items():
        if name == "__metadata__" or name.endswith("weight_scale"):
            continue
        shape = meta["shape"]
        nbytes = meta["data_offsets"][1] - meta["data_offsets"][0]
        sc = hdr.get(name + "_scale") or hdr.get(name.replace(".weight", ".weight_scale"))
        if meta["dtype"] == "U8" and sc is not None and len(shape) == 2:
            P, inp = shape
            out = P * 4
            ws = float(to_f32(sc)[0])
            packed = np.asarray(raw(meta)).reshape(P, inp)

            def rows_fn(r0, r1, packed=packed, P=P, ws=ws):
                rr = np.arange(r0, r1)
                sh = (2 * (rr // P)).astype(np.uint8)[:, None]
                codes = ((packed[rr % P] >> sh) & 3).astype(np.int8) - 1
                return codes.astype(np.float32) * np.float32(1.0 / ws)
            items.append({"name": name, "dims": [inp, out], "type": "bitnet-packed", "bytes": nbytes + 2,
                          "rows": rows_fn, "note": f"weight_scale {ws:.6g}"})
        elif meta["dtype"] in ("F32", "F16", "BF16") and len(shape) == 2:
            out, inp = shape

            def rows_fn(r0, r1, meta=meta, inp=inp):
                return to_f32(meta).reshape(-1, inp)[r0:r1]
            items.append({"name": name, "dims": [inp, out], "type": meta["dtype"], "bytes": nbytes, "rows": rows_fn})
        else:
            items.append({"name": name, "dims": list(reversed(shape)), "type": meta["dtype"], "bytes": nbytes, "rows": None})
    return items


def gguf_items(path: str) -> list[dict]:
    g = lb.Gguf(path)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    items = []
    for t in g.tensors:
        n = int(np.prod(t["dims"]))
        bi = block_info(t["type"])
        nbytes = n // bi[0] * bi[1] if bi else t["nbytes_padded"]
        fn = None
        if bi is not None and len(t["dims"]) == 2:
            inp, out = t["dims"]
            per_row = inp // bi[0] * bi[1]
            base = g.data_start + t["offset"]

            def fn(r0, r1, base=base, per_row=per_row, ty=t["type"], inp=inp):
                return decode_rows(mm[base + r0 * per_row: base + r1 * per_row], ty, r1 - r0, inp)
        items.append({"name": t["name"], "dims": t["dims"], "type": t["type"], "bytes": nbytes, "rows": fn,
                      "undecodable": bi is None})
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--sample-rows", type=int, default=256, help="rows per tensor for the lossy error (0 = all)")
    ap.add_argument("--json", help="per-tensor JSON lines")
    ap.add_argument("--keep-small", type=int, default=1 << 20, help="tensors below this many weights stay 'keep'")
    a = ap.parse_args()
    items = safetensors_items(a.model) if a.model.endswith(".safetensors") else gguf_items(a.model)
    size = os.path.getsize(a.model)
    rng = np.random.default_rng(0)
    rows_out, cls = [], {}
    t0 = time.time()
    for it in items:
        n = int(np.prod(it["dims"]))
        rec = {"tensor": it["name"], "type": it["type"], "dims": it["dims"], "weights": n, "bytes": it["bytes"]}
        if it.get("note"):
            rec["note"] = it["note"]
        if len(it["dims"]) != 2 or n < a.keep_small or KEEP_NAMES.search(it["name"]) or it["dims"][0] % 128:
            rec["class"], rec["reason"] = "keep", "1-D/small/name/row%128"
        elif it["rows"] is None:
            rec["class"], rec["reason"] = "unknown", f"type {it['type']} not decodable here"
        else:
            inp, out = it["dims"]
            step = max(1, (1 << 22) // inp)
            exact = anyt = True
            reason = ""
            for r0 in range(0, out, step):
                w = it["rows"](r0, min(out, r0 + step))
                e, at, why = classify_slice(w)
                if not e:
                    exact, anyt, reason = False, at, why
                    if not at:
                        break
            if exact:
                rec["class"] = "exact"
            elif anyt:
                rec["class"], rec["reason"] = "transform", reason
            else:
                rec["class"], rec["reason"] = "lossy", reason
                rows = np.arange(out) if not a.sample_rows or a.sample_rows >= out else \
                    np.sort(rng.choice(out, a.sample_rows, replace=False))
                se = sw = 0.0
                for r in rows:
                    x, y = absmax_ternary_err(it["rows"](int(r), int(r) + 1))
                    se, sw = se + x, sw + y
                rec["ptq1_rel_err"] = (se / sw) ** 0.5 if sw else 0.0
            rec["ptq1_bytes"] = n // 128 * 28
        cls.setdefault(rec["class"], []).append(rec)
        rows_out.append(rec)
    if a.json:
        with open(a.json, "w") as f:
            for r in rows_out:
                f.write(json.dumps(r) + "\n")
    tot_w = sum(r["weights"] for r in rows_out)
    print(f"{os.path.basename(a.model)}: {len(rows_out)} tensors, {tot_w/1e9:.3f} G weights, file {size/1e9:.3f} GB "
          f"({time.time()-t0:.0f} s)")
    summ = {"tool": "ptq1_compat", "file": os.path.basename(a.model), "file_bytes": size, "weights": tot_w}
    for c in ("exact", "transform", "lossy", "keep", "unknown"):
        rs = cls.get(c, [])
        w = sum(r["weights"] for r in rs)
        b = sum(r["bytes"] for r in rs)
        pb = sum(r.get("ptq1_bytes", r["bytes"]) for r in rs)
        extra = ""
        if c == "lossy" and rs:
            errs = sorted(r["ptq1_rel_err"] for r in rs)
            extra = f", best of absmax/absmean ternary rel err median {errs[len(errs)//2]:.3f} (min {errs[0]:.3f}, max {errs[-1]:.3f})"
        if c in ("transform", "lossy") and rs:
            reasons: dict[str, int] = {}
            for r in rs:
                k = re.sub(r"^[\d.]+% of ", "", r["reason"])
                reasons[k] = reasons.get(k, 0) + 1
            extra += f"; reasons {reasons}"
        print(f"  {c:9s} {len(rs):4d} tensors  {100*w/tot_w:5.1f}% of weights  {b/1e9:7.3f} GB"
              + (f" -> {pb/1e9:.3f} GB as PTQ1_0" if c in ("exact", "transform", "lossy") and rs else "") + extra)
        summ[c] = {"tensors": len(rs), "weights": w, "bytes": b, "ptq1_bytes": pb}
    lossless = size - summ["exact"]["bytes"] + summ["exact"]["ptq1_bytes"]
    print(f"  lossless PTQ1_0 file (exact tensors only): {size/1e9:.3f} -> {lossless/1e9:.3f} GB "
          f"(-{100*(1-lossless/size):.1f}%)")
    summ["lossless_file_bytes"] = lossless
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
