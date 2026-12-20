"""Deployment tier: a packed, aligned layout that an inference kernel reads directly.

Three tiers of one model (none of them Stockfish-specific here):
  canonical  - the float training checkpoint + config (authoritative, never overwritten)
  optimised  - the NQC1 container (nnuec.pack): codes + fp16 scales per tensor, size-oriented
  deployment - this file (NQD1): fixed-stride rows, 64-byte aligned sections, formats a
               GPU kernel can gather row by row without unpacking the whole tensor

Only *row tables* (matrices gathered one row per active input, e.g. an NNUE feature
transformer) get a special layout; every other tensor is stored raw.

Row table layout
  A table of R rows x C columns may be split into segments, each with one format:
    i16  int16 values, stored exactly              (2 B per value)
    i8   int8 codes in [-127, 127], two's complement (1 B per value)
    i4   codes in [-7, 7], stored as code+8 in a nibble; value j of a row is in byte
         j//2, low nibble for even j                 (0.5 B per value)
    t2   codes in {-1, 0, 1}, stored as code+1 in 2 bits; value j of a row is in byte
         j//4, bits 2*(j%4)..2*(j%4)+1               (0.25 B per value)
  Every row of a segment has the same stride (rounded up to 16 bytes).
  `row_seg[r]` (uint8) and `row_slot[r]` (uint32) say where row r lives.
  Quantised segments carry fp16 scales: scale of (slot s, column c) is
  scales[s // rg, c // cg]; (rg, cg) = (1, 64) means two scales per 128-wide row,
  (64, 1) means one scale per column shared by 64 consecutive slots.

Decode rule (bit-exact, what a kernel must do):
  value = clamp(rint(float32(code) * float32(scale_fp16)), lo, hi)
  float32 multiply rounded to nearest-even, rint ties to even, then clamp to the
  integer grid (int16 for the FT). This is exactly what numpy does in
  QTensor.dequant() + np.round, so a kernel that follows it reproduces the tested net.
"""

from __future__ import annotations

import hashlib
import json
import struct

import numpy as np

from .quant import QTensor

ALIGN = 64
FMT_BITS = {"i16": 16, "i8": 8, "i4": 4, "t2": 2}


def _stride(fmt: str, cols: int) -> int:
    b = -(-cols * FMT_BITS[fmt] // 8)
    return -(-b // 16) * 16


def encode_rows(codes: np.ndarray, fmt: str) -> np.ndarray:
    """(n, C) integer codes -> (n, stride) uint8 rows."""
    n, c = codes.shape
    st = _stride(fmt, c)
    out = np.zeros((n, st), np.uint8)
    if fmt == "i16":
        out[:, :2 * c] = np.ascontiguousarray(codes.astype("<i2")).view(np.uint8).reshape(n, 2 * c)
    elif fmt == "i8":
        out[:, :c] = codes.astype(np.int8).view(np.uint8)
    elif fmt == "i4":
        u = (codes.astype(np.int16) + 8).astype(np.uint8)
        if c % 2:
            u = np.concatenate([u, np.full((n, 1), 8, np.uint8)], 1)
        out[:, :u.shape[1] // 2] = u[:, 0::2] | (u[:, 1::2] << 4)
    elif fmt == "t2":
        u = (codes.astype(np.int16) + 1).astype(np.uint8)
        pad = (-c) % 4
        if pad:
            u = np.concatenate([u, np.ones((n, pad), np.uint8)], 1)
        u = u.reshape(n, -1, 4)
        out[:, :u.shape[1]] = u[..., 0] | (u[..., 1] << 2) | (u[..., 2] << 4) | (u[..., 3] << 6)
    else:
        raise ValueError(fmt)
    return out


def decode_rows(rows: np.ndarray, fmt: str, cols: int) -> np.ndarray:
    """Inverse of encode_rows -> (n, cols) int codes (int16 for i16, else int8)."""
    n = rows.shape[0]
    if fmt == "i16":
        return np.ascontiguousarray(rows[:, :2 * cols]).view("<i2").reshape(n, cols).astype(np.int16)
    if fmt == "i8":
        return rows[:, :cols].view(np.int8).copy()
    if fmt == "i4":
        b = rows[:, :-(-cols // 2)]
        u = np.stack([b & 15, b >> 4], -1).reshape(n, -1)[:, :cols]
        return (u.astype(np.int16) - 8).astype(np.int8)
    if fmt == "t2":
        b = rows[:, :-(-cols // 4)]
        u = np.stack([(b >> s) & 3 for s in (0, 2, 4, 6)], -1).reshape(n, -1)[:, :cols]
        return (u.astype(np.int16) - 1).astype(np.int8)
    raise ValueError(fmt)


def _fmt_of(qt: QTensor) -> str:
    return {255: "i8", 15: "i4", 3: "t2"}[qt.levels] if not qt.midrise else ""


def _scale_matrix(qt: QTensor) -> tuple[np.ndarray, int, int]:
    """QTensor scales -> (matrix indexed [row // rg, col // cg], rg, cg)."""
    n_rows, n_cols = qt.codes.shape
    g = qt.group
    if qt.axis == 1:                            # groups along the row: per-row scales
        ng = -(-n_cols // (g or n_cols))
        return qt.scales.reshape(n_rows, ng).astype(np.float16), 1, (g or n_cols)
    ng = -(-n_rows // (g or n_rows))            # axis 0: per-column scales shared by g rows
    return qt.scales.reshape(n_cols, ng).T.astype(np.float16), (g or n_rows), 1


def build_table(segments: list[tuple[np.ndarray, object]], n_rows: int) -> dict:
    """segments: [(row ids, QTensor | int16 array over those rows)] -> table record."""
    seg = np.full(n_rows, 255, np.uint8)
    slot = np.zeros(n_rows, np.uint32)
    parts = []
    for k, (rows, t) in enumerate(segments):
        rows = np.asarray(rows)
        seg[rows] = k
        slot[rows] = np.arange(rows.size, dtype=np.uint32)
        if isinstance(t, QTensor):
            fmt = _fmt_of(t)
            if not fmt:
                raise ValueError("midrise grids have no deployment format yet")
            sm, rg, cg = _scale_matrix(t)
            parts.append({"fmt": fmt, "codes": t.codes, "scales": sm, "rg": rg, "cg": cg})
        else:
            parts.append({"fmt": "i16", "codes": np.asarray(t), "scales": None, "rg": 0, "cg": 0})
    if (seg == 255).any():
        raise ValueError("rows without a segment")
    return {"seg": seg, "slot": slot, "parts": parts}


def dequant_table(tab: dict, lo: int = -32768, hi: int = 32767, out_dtype=np.int16) -> np.ndarray:
    """Apply the decode rule to a table record -> full integer matrix."""
    cols = tab["parts"][0]["codes"].shape[1]
    out = np.zeros((tab["seg"].size, cols), out_dtype)
    for k, p in enumerate(tab["parts"]):
        rows = np.flatnonzero(tab["seg"] == k)
        slots = tab["slot"][rows]
        c = p["codes"][slots]
        if p["scales"] is None:
            out[rows] = c
            continue
        s = p["scales"].astype(np.float32)
        si = (slots // p["rg"])[:, None]
        ci = (np.arange(cols) // p["cg"])[None, :]
        v = np.rint(c.astype(np.float32) * s[si, ci])
        out[rows] = np.clip(v, lo, hi).astype(out_dtype)
    return out


# ---------------------------------------------------------------- container

def _pad(b: bytearray):
    b.extend(b"\0" * ((-len(b)) % ALIGN))


def write(tables: dict[str, dict], raw: dict[str, np.ndarray], manifest: dict) -> bytes:
    """-> NQD1 bytes. Header: magic, u32 json length, json; every section 64-B aligned
    (offsets in the json are absolute)."""
    body = bytearray()
    sections = []

    def add(name, arr, **meta):
        _pad(body)
        a = np.ascontiguousarray(arr)
        sections.append({"name": name, "dtype": str(a.dtype), "shape": list(a.shape),
                         "off": len(body), "bytes": a.nbytes, **meta})
        body.extend(a.tobytes())

    for name, tab in tables.items():
        add(f"{name}/row_seg", tab["seg"])
        add(f"{name}/row_slot", tab["slot"])
        for k, p in enumerate(tab["parts"]):
            cols = p["codes"].shape[1]
            add(f"{name}/seg{k}/rows", encode_rows(p["codes"], p["fmt"]), fmt=p["fmt"], cols=cols,
                stride=_stride(p["fmt"], cols))
            if p["scales"] is not None:
                add(f"{name}/seg{k}/scales", p["scales"], rg=p["rg"], cg=p["cg"])
    for name, a in raw.items():
        add(name, a)
    man = dict(manifest, format="NQD1", align=ALIGN, sections=sections)
    # two passes: section offsets are relative to the body, made absolute after the header
    for _ in range(2):
        head = json.dumps(man, separators=(",", ":")).encode()
        start = -(-(8 + len(head)) // ALIGN) * ALIGN
        man["body_off"] = start
    head = json.dumps(man, separators=(",", ":")).encode()
    start = -(-(8 + len(head)) // ALIGN) * ALIGN
    if start != man["body_off"]:
        raise RuntimeError("header size did not settle")
    out = bytearray(struct.pack("<4sI", b"NQD1", len(head)) + head)
    out.extend(b"\0" * (start - len(out)))
    out.extend(body)
    return bytes(out)


def read(blob: bytes) -> tuple[dict, dict[str, dict], dict[str, np.ndarray]]:
    """-> (manifest, tables with decoded codes, raw arrays)."""
    magic, hlen = struct.unpack_from("<4sI", blob, 0)
    if magic != b"NQD1":
        raise ValueError("not an NQD1 file")
    man = json.loads(blob[8:8 + hlen])
    base = man["body_off"]
    arrs, metas = {}, {}
    for s in man["sections"]:
        if (base + s["off"]) % ALIGN:
            raise ValueError(f"section {s['name']} not aligned")
        a = np.frombuffer(blob, np.dtype(s["dtype"]), count=int(np.prod(s["shape"])),
                          offset=base + s["off"]).reshape(s["shape"])
        arrs[s["name"]], metas[s["name"]] = a, s
    tables, raw = {}, {}
    for name in {n.split("/")[0] for n in arrs if "/" in n}:
        parts, k = [], 0
        while f"{name}/seg{k}/rows" in arrs:
            m = metas[f"{name}/seg{k}/rows"]
            codes = decode_rows(arrs[f"{name}/seg{k}/rows"], m["fmt"], m["cols"])
            sc = arrs.get(f"{name}/seg{k}/scales")
            sm = metas.get(f"{name}/seg{k}/scales", {})
            parts.append({"fmt": m["fmt"], "codes": codes, "scales": sc,
                          "rg": sm.get("rg", 0), "cg": sm.get("cg", 0)})
            k += 1
        tables[name] = {"seg": arrs[f"{name}/row_seg"], "slot": arrs[f"{name}/row_slot"], "parts": parts}
    for n, a in arrs.items():
        if "/" not in n:
            raw[n] = a.copy()
    return man, tables, raw


def row_bytes(tab: dict) -> dict:
    """Bytes a kernel reads to gather one row, per segment (codes + its scales), and the
    row-weighted mean - the memory-traffic figure of an accumulator refresh/update."""
    out, tot = {}, 0.0
    n = tab["seg"].size
    for k, p in enumerate(tab["parts"]):
        cols = p["codes"].shape[1]
        b = _stride(p["fmt"], cols)
        if p["scales"] is not None:          # one row read needs its row of scales
            b += 2 * (-(-cols // p["cg"]))
        cnt = int((tab["seg"] == k).sum())
        out[f"seg{k}:{p['fmt']}"] = {"rows": cnt, "bytes_per_row": b}
        tot += b * cnt
    out["mean_bytes_per_row"] = tot / n
    return out


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
