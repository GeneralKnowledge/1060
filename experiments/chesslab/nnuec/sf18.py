"""Stockfish 18 .nnue file adapter (read, write byte-identical, extract from a blob).

This is the only Stockfish-specific part of nnuec. It turns a .nnue file into
named numpy tensors in file order (unpermuted, unscaled, as Stockfish writes them)
and back. The format was read from Stockfish 18 (tag sf_18, cb3d4ee) sources:
src/nnue/network.cpp, nnue_feature_transformer.h, nnue_architecture.h,
layers/affine_transform*.h, nnue_common.h. No Stockfish code is copied here.

File layout (all little-endian):
  u32 version 0x7AF32F20, u32 net hash, u32 desc_len, desc
  u32 FT hash, then the feature transformer:
    big   (FullThreats + HalfKAv2_hm, L1=1024):
          LEB(biases i16[L1]), threat i8[79856*L1] raw,
          LEB(psq i16[22528*L1]), LEB(psqt i32[(79856+22528)*8])
    small (HalfKAv2_hm, L1=128):
          LEB(biases i16[L1]), LEB(psq i16[22528*L1]), LEB(psqt i32[22528*8])
  8 layer stacks, each: u32 hash,
    fc_0: i32 bias[16], i8 w[16][L1]
    fc_1: i32 bias[32], i8 w[32][32]  (inputs 30, padded to 32)
    fc_2: i32 bias[1],  i8 w[1][32]
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field

import numpy as np

from . import leb128

VERSION = 0x7AF32F20
MAGIC = b"COMPRESSED_LEB128"
PSQ_DIMS = 22528          # HalfKAv2_hm: 64 * 11 * 64 / 2
THREAT_DIMS = 79856       # FullThreats
PSQT_BUCKETS = 8
LAYER_STACKS = 8
HASH_THREATS = 0x8F234CB8
HASH_PSQ = 0x7F234CB8


@dataclass
class Net:
    kind: str                         # "big" or "small"
    l1: int
    net_hash: int
    desc: bytes
    ft_hash: int
    stack_hashes: list[int]
    t: dict[str, np.ndarray] = field(default_factory=dict)   # name -> tensor

    def copy(self) -> "Net":
        return Net(self.kind, self.l1, self.net_hash, self.desc, self.ft_hash,
                   list(self.stack_hashes), {k: v.copy() for k, v in self.t.items()})


class _Reader:
    def __init__(self, data: bytes, off: int = 0):
        self.d = data
        self.o = off

    def u32(self) -> int:
        v, = struct.unpack_from("<I", self.d, self.o)
        self.o += 4
        return v

    def raw(self, dtype, count) -> np.ndarray:
        n = np.dtype(dtype).itemsize * count
        a = np.frombuffer(self.d, dtype=dtype, count=count, offset=self.o).copy()
        self.o += n
        return a

    def leb(self, *counts) -> list[np.ndarray]:
        if self.d[self.o:self.o + len(MAGIC)] != MAGIC:
            raise ValueError(f"no LEB128 magic at offset {self.o}")
        self.o += len(MAGIC)
        nbytes = self.u32()
        vals = leb128.decode(np.frombuffer(self.d, np.uint8, nbytes, self.o))
        self.o += nbytes
        if vals.size != sum(counts):
            raise ValueError(f"LEB128 block holds {vals.size} values, expected {sum(counts)}")
        out, s = [], 0
        for c in counts:
            out.append(vals[s:s + c])
            s += c
        return out


def parse(data: bytes, off: int = 0) -> tuple[Net, int]:
    """Parse a net starting at `off`. Returns (net, end offset)."""
    r = _Reader(data, off)
    if r.u32() != VERSION:
        raise ValueError("not an SF18 nnue (version mismatch)")
    net_hash = r.u32()
    dlen = r.u32()
    desc = bytes(data[r.o:r.o + dlen])
    r.o += dlen
    ft_hash = r.u32()
    t: dict[str, np.ndarray] = {}
    if ft_hash == HASH_THREATS ^ (1024 * 2):
        kind, l1 = "big", 1024
        t["ft.bias"], = (x.astype(np.int16) for x in r.leb(l1))
        t["ft.threat"] = r.raw(np.int8, THREAT_DIMS * l1).reshape(THREAT_DIMS, l1)
        t["ft.psq"], = (x.astype(np.int16).reshape(PSQ_DIMS, l1) for x in r.leb(PSQ_DIMS * l1))
        tp, pp = r.leb(THREAT_DIMS * PSQT_BUCKETS, PSQ_DIMS * PSQT_BUCKETS)
        t["ft.threat_psqt"] = tp.astype(np.int32).reshape(THREAT_DIMS, PSQT_BUCKETS)
        t["ft.psqt"] = pp.astype(np.int32).reshape(PSQ_DIMS, PSQT_BUCKETS)
    elif ft_hash == HASH_PSQ ^ (128 * 2):
        kind, l1 = "small", 128
        t["ft.bias"], = (x.astype(np.int16) for x in r.leb(l1))
        t["ft.psq"], = (x.astype(np.int16).reshape(PSQ_DIMS, l1) for x in r.leb(PSQ_DIMS * l1))
        t["ft.psqt"], = (x.astype(np.int32).reshape(PSQ_DIMS, PSQT_BUCKETS)
                         for x in r.leb(PSQ_DIMS * PSQT_BUCKETS))
    else:
        raise ValueError(f"unknown feature transformer hash {ft_hash:#x}")
    stack_hashes = []
    for s in range(LAYER_STACKS):
        stack_hashes.append(r.u32())
        for name, nout, nin in (("fc0", 16, l1), ("fc1", 32, 32), ("fc2", 1, 32)):
            t[f"s{s}.{name}.bias"] = r.raw(np.int32, nout)
            t[f"s{s}.{name}.w"] = r.raw(np.int8, nout * nin).reshape(nout, nin)
    return Net(kind, l1, net_hash, desc, ft_hash, stack_hashes, t), r.o


def _leb_block(*arrays) -> bytes:
    payload = leb128.encode(np.concatenate([np.asarray(a, np.int64).ravel() for a in arrays]))
    return MAGIC + struct.pack("<I", len(payload)) + payload


def serialize(net: Net) -> bytes:
    t = net.t
    out = [struct.pack("<III", VERSION, net.net_hash, len(net.desc)), net.desc,
           struct.pack("<I", net.ft_hash)]
    out.append(_leb_block(t["ft.bias"]))
    if net.kind == "big":
        out.append(np.ascontiguousarray(t["ft.threat"], np.int8).tobytes())
        out.append(_leb_block(t["ft.psq"]))
        out.append(_leb_block(t["ft.threat_psqt"], t["ft.psqt"]))
    else:
        out.append(_leb_block(t["ft.psq"]))
        out.append(_leb_block(t["ft.psqt"]))
    for s in range(LAYER_STACKS):
        out.append(struct.pack("<I", net.stack_hashes[s]))
        for name in ("fc0", "fc1", "fc2"):
            out.append(np.ascontiguousarray(t[f"s{s}.{name}.bias"], np.int32).tobytes())
            out.append(np.ascontiguousarray(t[f"s{s}.{name}.w"], np.int8).tobytes())
    return b"".join(out)


def load(path: str) -> Net:
    data = open(path, "rb").read()
    net, end = parse(data)
    if end != len(data):
        raise ValueError(f"{path}: {len(data) - end} trailing bytes")
    return net


def save(net: Net, path: str) -> str:
    """Write the net; returns Stockfish's canonical name nn-<sha256[:12]>.nnue."""
    data = serialize(net)
    with open(path, "wb") as f:
        f.write(data)
    return "nn-" + hashlib.sha256(data).hexdigest()[:12] + ".nnue"


def extract(blob: bytes) -> list[tuple[str, bytes]]:
    """Find every SF18 net embedded in a binary (e.g. a Stockfish wasm or exe)."""
    found = []
    pat = struct.pack("<I", VERSION)
    i = blob.find(pat)
    while i >= 0:
        try:
            _, end = parse(blob, i)
            data = bytes(blob[i:end])
            found.append(("nn-" + hashlib.sha256(data).hexdigest()[:12] + ".nnue", data))
            i = blob.find(pat, end)
            continue
        except Exception:
            pass
        i = blob.find(pat, i + 1)
    return found


# Which tensors are "weights" a compressor may touch, with their role.
def tensor_roles(net: Net) -> dict[str, str]:
    roles = {}
    for k in net.t:
        if k == "ft.bias" or k.endswith(".bias"):
            roles[k] = "bias"
        elif "psqt" in k:
            roles[k] = "psqt"
        elif k.startswith("ft."):
            roles[k] = "ft"
        else:
            roles[k] = "dense"
    return roles


# --- HalfKAv2_hm feature indices (for usage statistics; mirrors make_index in
# Stockfish 18 src/nnue/features/half_ka_v2_hm.cpp) ---------------------------------
_PS = {  # (perspective is white?, piece colour is white?, piece type 1..6) -> base
}
_KB = [28, 29, 30, 31, 31, 30, 29, 28, 24, 25, 26, 27, 27, 26, 25, 24,
       20, 21, 22, 23, 23, 22, 21, 20, 16, 17, 18, 19, 19, 18, 17, 16,
       12, 13, 14, 15, 15, 14, 13, 12, 8, 9, 10, 11, 11, 10, 9, 8,
       4, 5, 6, 7, 7, 6, 5, 4, 0, 1, 2, 3, 3, 2, 1, 0]
_PS_NB = 11 * 64


def halfka_indices(board) -> tuple[list[int], list[int]]:
    """Active HalfKAv2_hm feature indices for (white, black) perspective.

    `board` is a python-chess Board (a1 = 0, as in Stockfish)."""
    out = []
    for persp in (True, False):                     # True = white
        flip = 0 if persp else 56
        ksq = board.king(persp)
        orient = 7 if (ksq & 7) < 4 else 0
        kb = _KB[ksq ^ flip] * _PS_NB
        idx = []
        for sq, pc in board.piece_map().items():
            if pc.piece_type == 6:
                base = 10 * 64
            else:
                ours = pc.color == persp
                base = (2 * (pc.piece_type - 1) + (0 if ours else 1)) * 64
            idx.append(((sq ^ orient ^ flip) + base + kb))
        out.append(idx)
    return out[0], out[1]
