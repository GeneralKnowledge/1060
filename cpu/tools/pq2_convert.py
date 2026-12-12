#!/usr/bin/env python3
"""Lossless conversion of a Prism PQ2_0 GGUF (group-128 2-bit, Ternary-Bonsai) for the llama.cpp baselines.

    pq2_convert.py q2_0  IN-PQ2_0.gguf OUT.gguf   upstream Q2_0 (type 42, group 64): each 128-block becomes two
                                                 64-blocks with the same fp16 scale. Exact for any codes.
    pq2_convert.py ptq1  IN-PQ2_0.gguf OUT.gguf   Prism PTQ1_0 (type 143, base-3, group 128). Refuses unless every
                                                 code is ternary (-1/0/+1).

Every converted tensor is decoded again and compared bit for bit with the source (values, as float32) before the
file is renamed into place. Other tensors and all metadata are copied unchanged, except general.file_type.
Stdlib + numpy only.
"""
import os
import struct
import sys

import numpy as np

PQ2_0, Q2_0, PTQ1_0 = 142, 42, 143
FTYPE = {Q2_0: 41, PTQ1_0: 143}  # llama.h LLAMA_FTYPE_MOSTLY_*
TYPE_SIZE = {0: (1, 4), 1: (1, 2), PQ2_0: (128, 34), Q2_0: (64, 18), PTQ1_0: (128, 28), 30: (1, 2)}
VSIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_gguf(path):
    f = open(path, "rb")
    buf = f.read()
    assert buf[:4] == b"GGUF", "not a GGUF file"
    ver, nt, nkv = struct.unpack_from("<IQQ", buf, 4)
    p = 24

    def skip(p, vt):
        if vt == 8:
            (n,) = struct.unpack_from("<Q", buf, p)
            return p + 8 + n
        if vt == 9:
            at, n = struct.unpack_from("<IQ", buf, p)
            p += 12
            if at in (8, 9):
                for _ in range(n):
                    p = skip(p, at)
                return p
            return p + n * VSIZE[at]
        return p + VSIZE[vt]

    kvs, align = [], 32
    for _ in range(nkv):
        start = p
        (kl,) = struct.unpack_from("<Q", buf, p)
        key = buf[p + 8:p + 8 + kl].decode()
        p += 8 + kl
        (vt,) = struct.unpack_from("<I", buf, p)
        vstart = p + 4
        p = skip(vstart, vt)
        if key == "general.alignment":
            (align,) = struct.unpack_from("<I", buf, vstart)
        kvs.append((key, vt, buf[start:p], vstart - start))
    tensors = []
    for _ in range(nt):
        (nl,) = struct.unpack_from("<Q", buf, p)
        name = buf[p + 8:p + 8 + nl].decode()
        p += 8 + nl
        (nd,) = struct.unpack_from("<I", buf, p)
        dims = list(struct.unpack_from("<%dQ" % nd, buf, p + 4))
        p += 4 + 8 * nd
        ty, off = struct.unpack_from("<IQ", buf, p)
        p += 12
        tensors.append([name, dims, ty, off])
    base = (p + align - 1) // align * align
    return ver, kvs, tensors, buf, base, align


def nbytes(ty, dims):
    n = int(np.prod(dims))
    bs, sz = TYPE_SIZE[ty]
    return n // bs * sz


def pq2_values(raw, rows, cols):
    b = np.frombuffer(raw, np.uint8).reshape(rows, cols // 128, 34)
    d = b[:, :, :2].copy().view(np.float16).astype(np.float32)          # (rows, nb, 1)
    qs = b[:, :, 2:]
    codes = np.stack([(qs >> (2 * s)) & 3 for s in range(4)], -1).reshape(rows, cols // 128, 128)  # col 4j+s
    return codes.astype(np.int8), d


def to_q2_0(raw, rows, cols):
    b = np.frombuffer(raw, np.uint8).reshape(rows, cols // 128, 34)
    out = np.empty((rows, cols // 128, 2, 18), np.uint8)
    out[:, :, 0, :2] = b[:, :, :2]
    out[:, :, 1, :2] = b[:, :, :2]
    out[:, :, 0, 2:] = b[:, :, 2:18]
    out[:, :, 1, 2:] = b[:, :, 18:34]
    return out.tobytes()


def q2_0_values(raw, rows, cols):
    b = np.frombuffer(raw, np.uint8).reshape(rows, cols // 64, 18)
    d = b[:, :, :2].copy().view(np.float16).astype(np.float32)
    codes = np.stack([(b[:, :, 2:] >> (2 * s)) & 3 for s in range(4)], -1).reshape(rows, cols // 64, 64)
    return ((codes.astype(np.float32) - 1) * d).reshape(rows, cols)


POW3 = np.array([1, 3, 9, 27, 81], np.uint16)


def enc5(t):  # t (..., 5) trits 0..2, t[...,0] most significant -> byte
    q = np.zeros(t.shape[:-1], np.uint32)
    for n in range(t.shape[-1]):
        q = q * 3 + t[..., n]
    q = q * (3 ** (5 - t.shape[-1]))
    return ((q * 256 + 242) // 243).astype(np.uint8)


def dec(byte, n):  # trit n of byte(s)
    return ((((byte.astype(np.uint16) * int(POW3[n])) & 255) * 3) >> 8).astype(np.int8)


def to_ptq1(raw, rows, cols):
    codes, d = pq2_values(raw, rows, cols)
    if codes.max() > 2:
        raise ValueError("%d codes are +2 (not ternary)" % int((codes > 2).sum()))
    nb = cols // 128
    out = np.empty((rows, nb, 28), np.uint8)
    t = codes
    # qs[0..15]: trit n of byte m -> element 16n + m
    out[:, :, 0:16] = enc5(np.stack([t[:, :, 16 * n:16 * n + 16] for n in range(5)], -1))
    # qs[16..23]: trit n of byte m -> element 80 + 8n + m
    out[:, :, 16:24] = enc5(np.stack([t[:, :, 80 + 8 * n:88 + 8 * n] for n in range(5)], -1))
    # qh[h]: trit n -> element 120 + 2n + h
    out[:, :, 24:26] = enc5(np.stack([t[:, :, 120 + 2 * n:122 + 2 * n] for n in range(4)], -1))
    out[:, :, 26:28] = np.frombuffer(raw, np.uint8).reshape(rows, nb, 34)[:, :, :2]
    return out.tobytes()


def ptq1_values(raw, rows, cols):
    b = np.frombuffer(raw, np.uint8).reshape(rows, cols // 128, 28)
    d = b[:, :, 26:28].copy().view(np.float16).astype(np.float32)
    t = np.empty((rows, cols // 128, 128), np.int8)
    for n in range(5):
        t[:, :, 16 * n:16 * n + 16] = dec(b[:, :, 0:16], n)
        t[:, :, 80 + 8 * n:88 + 8 * n] = dec(b[:, :, 16:24], n)
    for n in range(4):
        t[:, :, 120 + 2 * n:122 + 2 * n] = dec(b[:, :, 24:26], n)
    return ((t.astype(np.float32) - 1) * d).reshape(rows, cols)


def pq2_float(raw, rows, cols):
    codes, d = pq2_values(raw, rows, cols)
    return ((codes.astype(np.float32) - 1) * d).reshape(rows, cols)


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("q2_0", "ptq1"):
        sys.exit(__doc__)
    mode, src, dst = sys.argv[1:]
    target = Q2_0 if mode == "q2_0" else PTQ1_0
    ver, kvs, tensors, buf, base, align = read_gguf(src)
    out_t, blobs, n_conv = [], [], 0
    for name, dims, ty, off in tensors:
        raw = buf[base + off:base + off + nbytes(ty, dims)]
        if ty == PQ2_0:
            cols, rows = dims[0], int(np.prod(dims[1:]))
            rb, parts = cols // 128 * 34, []
            for r0 in range(0, rows, 4096):  # row slices keep RAM low
                n = min(4096, rows - r0)
                sl = raw[r0 * rb:(r0 + n) * rb]
                try:
                    part = (to_q2_0 if target == Q2_0 else to_ptq1)(sl, n, cols)
                except ValueError as e:
                    sys.exit("NOT LOSSLESS: %s: %s; nothing written" % (name, e))
                back = (q2_0_values if target == Q2_0 else ptq1_values)(part, n, cols)
                if not np.array_equal(back.view(np.uint32), pq2_float(sl, n, cols).view(np.uint32)):
                    sys.exit("NOT LOSSLESS: %s; nothing written" % name)
                parts.append(part)
            new = b"".join(parts)
            out_t.append((name, dims, target)); blobs.append(new); n_conv += 1
        else:
            out_t.append((name, dims, ty)); blobs.append(raw)
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", ver, len(out_t), len(kvs)))
        for key, vt, rawkv, voff in kvs:
            if key == "general.file_type":
                rawkv = rawkv[:voff] + struct.pack("<I", FTYPE[target])
            f.write(rawkv)
        off = 0
        offs = []
        for (name, dims, ty), blob in zip(out_t, blobs):
            nb = name.encode()
            f.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims))
            f.write(struct.pack("<IQ", ty, off))
            offs.append(off)
            off = (off + len(blob) + align - 1) // align * align
        pos = f.tell()
        f.write(b"\0" * ((pos + align - 1) // align * align - pos))
        start = f.tell()
        for o, blob in zip(offs, blobs):
            f.write(b"\0" * (start + o - f.tell()))
            f.write(blob)
    os.replace(tmp, dst)
    print("%s: %d PQ2_0 tensors -> %s, every value bit-identical; wrote %s (%.1f MiB)" % (
        src, n_conv, mode, dst, os.path.getsize(dst) / 2 ** 20))


if __name__ == "__main__":
    main()
