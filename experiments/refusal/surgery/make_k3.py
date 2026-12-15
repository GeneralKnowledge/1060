#!/usr/bin/env python3
"""Build a ternary variant GGUF from an F pack, and a small patch that turns the original into it.

    python3 make_k3.py build BASE_Q2_0.gguf PACK.npz OUT.gguf PATCH.xz
    python3 make_k3.py apply BASE_Q2_0.gguf PATCH.xz OUT.gguf      # laptop side; checks every sha256

The pack holds per-matrix trits (int8) and fp16 scales at Bonsai's native group 128; each scale is
written to both 64-blocks of its group (the original pack's layout, see K0 round trip). The patch is
the XOR of the changed tensors' bytes against the original, xz-compressed, with the sha256 of the base,
of each new tensor and of the whole output file in its header.
"""
import hashlib
import json
import lzma
import struct
import sys

import numpy as np

from roundtrip_k0 import sha, write_variant
from ternary import nbytes, q2_decode, q2_encode, read_gguf


def build(base, pack, out, patch):
    buf, meta, t = read_gguf(base)
    z = np.load(pack)
    names = sorted({k.rsplit(".", 1)[0] for k in z.files})
    new, parts, head = {}, [], {"base_sha256": sha(base), "tensors": []}
    for name in names:
        T, S = z[f"{name}.trits"], z[f"{name}.scales"]
        ne, typ, off = t[name]
        D, K = ne[1], ne[0]
        assert T.shape == (D, K) and S.shape == (D, K // 128), name
        d64 = np.repeat(S.astype(np.float16), 2, axis=1)
        raw = q2_encode(T, d64)
        tr2, d2 = q2_decode(raw, D, K)
        assert (tr2 == T).all() and (d2 == d64).all(), f"{name}: encode/decode mismatch"
        old = bytes(buf[off:off + nbytes(ne, typ)])
        new[name] = raw
        x = np.bitwise_xor(np.frombuffer(raw, np.uint8), np.frombuffer(old, np.uint8)).tobytes()
        head["tensors"].append({"name": name, "offset": off, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        parts.append(x)
    write_variant(base, out, new)
    head["out_sha256"] = sha(out)
    hb = json.dumps(head).encode()
    with lzma.open(patch, "wb", preset=9) as f:
        f.write(struct.pack("<I", len(hb)) + hb)
        for x in parts:
            f.write(x)
    print(json.dumps({"out": out, "out_sha256": head["out_sha256"], "tensors": len(names)}))


def apply(base, patch, out):
    import shutil
    with lzma.open(patch, "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        head = json.loads(f.read(n))
        if sha(base) != head["base_sha256"]:
            sys.exit("base GGUF is not the original this patch was made from")
        shutil.copyfile(base, out)
        with open(base, "rb") as b, open(out, "r+b") as o:
            for tt in head["tensors"]:
                x = np.frombuffer(f.read(tt["size"]), np.uint8)
                b.seek(tt["offset"])
                raw = np.bitwise_xor(x, np.frombuffer(b.read(tt["size"]), np.uint8)).tobytes()
                if hashlib.sha256(raw).hexdigest() != tt["sha256"]:
                    sys.exit(f"{tt['name']}: patched bytes do not match")
                o.seek(tt["offset"])
                o.write(raw)
    if sha(out) != head["out_sha256"]:
        sys.exit("output sha256 mismatch")
    print(f"OK {out} {head['out_sha256']}")


if __name__ == "__main__":
    {"build": build, "apply": apply}[sys.argv[1]](*sys.argv[2:])
