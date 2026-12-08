#!/usr/bin/env python3
"""Lossless repack of a Ternary-Bonsai Q2_0 GGUF (2.25 bpw) into PTQ1_0 (1.75 bpw).

Q2_0 stores 64 weights + one fp16 scale per block; Bonsai's weights are ternary with one scale per
128 weights, so both halves of each 128-group carry the same scale and codes are only -1/0/+1.
PTQ1_0 stores exactly that (base-3 trits + one fp16 scale per 128), which our no-CUDA engine
already runs for the 27B. The repack refuses (and changes nothing) unless every Q2_0 tensor is
representable exactly; afterwards every converted tensor is decoded again and compared bit for bit.

    python3 ternary_repack.py IN-Q2_0.gguf OUT-PTQ1_0.gguf [--check-only]
    python3 ternary_repack.py --verify IN-Q2_0.gguf OUT-PTQ1_0.gguf   (independent whole-file check)

All other tensors and all metadata are copied unchanged. Streams tensors in row slices (RAM < 1 GB).
"""
from __future__ import annotations

import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lbprep as lb  # noqa: E402

Q2, PTQ = lb.Q2_0_WIRE_ID, lb.PTQ1_0_WIRE_ID


def q2_to_ptq1(raw: np.ndarray, out: int, inp: int) -> tuple[np.ndarray | None, str]:
    """raw Q2_0 bytes of `out` rows -> PTQ1_0 bytes, or (None, reason) if not exact."""
    codes, d = lb.ternary_decode(raw, Q2, out, inp)          # (out, inp/64, 64), (out, inp/64)
    if codes.max() > 1:
        return None, f"{int((codes > 1).sum())} codes are +2 (not ternary)"
    nz = np.abs(codes).reshape(out, inp // 128, 2, 64).max(axis=-1) > 0   # halves with any nonzero weight
    d16 = lb_d16(raw, out, inp).reshape(out, inp // 128, 2)
    both = nz[..., 0] & nz[..., 1]
    if np.any(both & (d16[..., 0] != d16[..., 1])):
        return None, f"{int(np.sum(both & (d16[..., 0] != d16[..., 1])))} 128-groups have two different scales"
    dd = np.where(nz[..., 0], d16[..., 0], d16[..., 1])      # the scale that matters (an all-zero half's is unused)
    blocks = lb.ptq1_0_pack(codes.reshape(out, inp // 128, 128), dd.view(np.float16))
    return blocks, ""


def lb_d16(raw: np.ndarray, out: int, inp: int) -> np.ndarray:
    """The raw fp16 scale bits of each Q2_0 block, as uint16 (exact comparison)."""
    return np.asarray(raw).reshape(out, inp // 64, 18)[..., 0:2].copy().view(np.uint16)[..., 0]


def verify(src: str, dst: str) -> int:
    """Independent whole-file check: same metadata, same tensor list; converted tensors decode to the
    same values bit for bit; every other tensor's bytes identical."""
    a, b = lb.Gguf(src), lb.Gguf(dst)
    if a.kv != b.kv or [t["name"] for t in a.tensors] != [t["name"] for t in b.tensors]:
        print("VERIFY FAILED: metadata or tensor list differs")
        return 1
    ma, mb = np.memmap(src, dtype=np.uint8, mode="r"), np.memmap(dst, dtype=np.uint8, mode="r")
    nconv = nsame = 0
    for ta, tb in zip(a.tensors, b.tensors):
        if ta["dims"] != tb["dims"]:
            print(f"VERIFY FAILED: {ta['name']} shape differs"); return 1
        if ta["type"] == Q2:
            if tb["type"] != PTQ:
                print(f"VERIFY FAILED: {ta['name']} not converted"); return 1
            out, inp = lb.ptq1_0_shape(ta)
            step = max(1, (1 << 24) // inp)
            for r0 in range(0, out, step):
                r1 = min(out, r0 + step)
                ra = ma[a.data_start + ta["offset"] + r0 * (inp // 64 * 18): a.data_start + ta["offset"] + r1 * (inp // 64 * 18)]
                rb = mb[b.data_start + tb["offset"] + r0 * (inp // 128 * 28): b.data_start + tb["offset"] + r1 * (inp // 128 * 28)]
                ca, da = lb.ternary_decode(ra, Q2, r1 - r0, inp)
                cb, db = lb.ternary_decode(rb, PTQ, r1 - r0, inp)
                va = (ca.astype(np.float32) * da[..., None]).reshape(-1)
                vb = (cb.astype(np.float32) * db[..., None]).reshape(-1)
                if not np.array_equal(va + 0.0, vb + 0.0):   # +0.0 folds -0 into 0
                    print(f"VERIFY FAILED: {ta['name']} rows {r0}..{r1} values differ"); return 1
            nconv += 1
        else:
            n = min(ta["nbytes_padded"], tb["nbytes_padded"])
            exact = lb.tensor_bytes(ta["type"], *lb.ptq1_0_shape(ta)) if ta["type"] in lb.TERNARY_TYPES else n
            n = min(n, exact)
            if tb["type"] != ta["type"] or not np.array_equal(ma[a.data_start + ta["offset"]:][:n], mb[b.data_start + tb["offset"]:][:n]):
                print(f"VERIFY FAILED: {ta['name']} bytes differ"); return 1
            nsame += 1
    print(f"VERIFY OK: {nconv} converted tensors decode to identical values, {nsame} other tensors byte-identical, metadata identical")
    return 0


def main() -> int:
    if len(sys.argv) >= 4 and sys.argv[1] == "--verify":
        return verify(sys.argv[2], sys.argv[3])
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    src, dst, check_only = sys.argv[1], sys.argv[2], "--check-only" in sys.argv
    g = lb.Gguf(src)
    align = int(g.kv.get("general.alignment", 32))
    plan = []
    for t in g.tensors:
        if t["type"] == Q2:
            out, inp = lb.ptq1_0_shape(t) if len(t["dims"]) == 2 else (None, None)
            if out is None or inp % 128:
                print(f"refusing: {t['name']} {t['dims']} cannot become PTQ1_0 (row not a multiple of 128)")
                return 1
            plan.append((t, PTQ, out * inp // 128 * 28))
        else:
            plan.append((t, t["type"], t["nbytes_padded"]))
    n_q2 = sum(1 for t, ty, _ in plan if t["type"] == Q2)
    print(f"{src}: {len(g.tensors)} tensors, {n_q2} Q2_0 -> PTQ1_0")
    t0 = time.time()
    mm = np.memmap(src, dtype=np.uint8, mode="r")
    ok_bytes = new_bytes = 0
    fout = None if check_only else open(dst + ".part", "wb")
    if fout:
        with open(src, "rb") as f:
            head = f.read(g.kv_end)
        fout.write(head)
        off = 0
        infos = b""
        for t, ty, nb in plan:
            name = t["name"].encode()
            infos += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(t["dims"]))
            infos += struct.pack(f"<{len(t['dims'])}Q", *t["dims"]) + struct.pack("<IQ", ty, off)
            t["new_offset"] = off
            off += (nb + align - 1) // align * align
        fout.write(infos)
        fout.write(b"\0" * ((-fout.tell()) % align))
        data_start = fout.tell()
    for t, ty, nb in plan:
        base = g.data_start + t["offset"]
        if fout:
            fout.seek(data_start + t["new_offset"])
        if t["type"] != Q2:
            if fout:
                fout.write(mm[base:base + nb].tobytes())
            continue
        out, inp = lb.ptq1_0_shape(t)
        rpb = inp // 64 * 18
        step = max(1, (1 << 24) // inp)
        for r0 in range(0, out, step):
            r1 = min(out, r0 + step)
            raw = mm[base + r0 * rpb: base + r1 * rpb]
            blocks, why = q2_to_ptq1(raw, r1 - r0, inp)
            if blocks is None:
                print(f"NOT LOSSLESS: {t['name']} rows {r0}..{r1}: {why}; nothing written")
                if fout:
                    fout.close()
                    os.unlink(dst + ".part")
                return 1
            # round trip: decoded PTQ1_0 values == decoded Q2_0 values, bit for bit
            c2, d2 = lb.ternary_decode(raw, Q2, r1 - r0, inp)
            c1, d1 = lb.ternary_decode(blocks.reshape(-1), PTQ, r1 - r0, inp)
            v2 = (c2.astype(np.float32) * d2[..., None]).reshape(r1 - r0, inp)
            v1 = (c1.astype(np.float32) * d1[..., None]).reshape(r1 - r0, inp)
            if not np.array_equal(v1.view(np.uint32) & 0x7FFFFFFF, v2.view(np.uint32) & 0x7FFFFFFF) or \
               not np.array_equal(np.sign(v1), np.sign(v2)):
                print(f"ROUND TRIP MISMATCH in {t['name']} rows {r0}..{r1}; nothing written")
                if fout:
                    fout.close()
                    os.unlink(dst + ".part")
                return 1
            if fout:
                fout.write(blocks.tobytes())
        ok_bytes += t["nbytes_padded"]
        new_bytes += nb
    if fout:
        fout.write(b"\0" * ((-fout.tell()) % align))
        fout.close()
        os.replace(dst + ".part", dst)
    print(f"lossless: all {n_q2} Q2_0 tensors exact; {ok_bytes/1e9:.3f} GB -> {new_bytes/1e9:.3f} GB "
          f"({new_bytes/ok_bytes:.3f}x); file {os.path.getsize(src)/1e9:.3f} -> "
          f"{(os.path.getsize(dst) if fout else float('nan'))/1e9:.3f} GB; {time.time()-t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
