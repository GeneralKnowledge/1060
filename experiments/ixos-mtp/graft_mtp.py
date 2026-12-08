#!/usr/bin/env python3
"""One GGUF for stock llama.cpp's MTP drafting (ixOS AI Lab on the iPhone): the Bonsai Q2_0 trunk unchanged +
the MTP (nextn) layer taken as is from PrismML's PQ2_0-MTP-Q8_0 file (Q8_0 matrices, F32 norms), with
qwen35.block_count + n and qwen35.nextn_predict_layers n.

    python3 graft_mtp.py TRUNK_Q2_0.gguf PRISM_PQ2_0-MTP.gguf OUT.gguf

Stock llama.cpp (ixOS pins b12596) has no PQ2_0 kernels, so the Prism file can't be used on the phone
directly; Q2_0 + Q8_0 + F32 all have Metal kernels. Our engine already pairs exactly these two files
(Q2_0 trunk + this MTP layer, 90%+ draft acceptance), so the residual bases match.
Refuses any MTP tensor type other than F32/F16/BF16/Q8_0. Streams the copy; RAM use small.
"""
import argparse, mmap, os, struct, sys, time

ALIGN_DEF = 32
OK_TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 30: "BF16"}


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb"); self.m = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ); self.p = 0
        assert self.m[:4] == b"GGUF", path
        self.p = 4; self.ver = self.u32(); nt, nkv = self.u64(), self.u64()
        self.kv = []        # (key, type, raw value bytes, decoded value or None)
        for _ in range(nkv):
            k = self.str(); t = self.u32(); s = self.p; v = self.val(t); self.kv.append([k, t, self.m[s:self.p], v])
        self.tensors = []
        for _ in range(nt):
            n = self.str(); nd = self.u32(); ne = [self.u64() for _ in range(nd)]; t = self.u32(); off = self.u64()
            self.tensors.append({"name": n, "ne": ne, "type": t, "off": off})
        self.align = self.get("general.alignment", ALIGN_DEF)
        self.data = (self.p + self.align - 1) // self.align * self.align
        order = sorted(self.tensors, key=lambda t: t["off"])
        for i, t in enumerate(order):
            end = order[i + 1]["off"] if i + 1 < len(order) else len(self.m) - self.data
            t["bytes"] = end - t["off"]          # includes alignment padding of this tensor; fine for copying
    def u32(self): v = struct.unpack_from("<I", self.m, self.p)[0]; self.p += 4; return v
    def u64(self): v = struct.unpack_from("<Q", self.m, self.p)[0]; self.p += 8; return v
    def str(self): n = self.u64(); s = self.m[self.p:self.p + n].decode("utf-8", "replace"); self.p += n; return s
    SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def val(self, t):
        if t == 8: return self.str()
        if t == 9:
            et, n = self.u32(), self.u64()
            if et in self.SC:
                sz = struct.calcsize(self.SC[et]); v = list(struct.unpack_from("<%d%s" % (n, self.SC[et]), self.m, self.p)) if n < 4096 else None
                self.p += n * sz; return ("arr", et, n, v)
            return ("arr", et, n, [self.val(et) for _ in range(n)])
        f = self.SC[t]; v = struct.unpack_from("<" + f, self.m, self.p)[0]; self.p += struct.calcsize(f); return v
    def get(self, k, d=None):
        for e in self.kv:
            if e[0] == k: return e[3]
        return d
    def tensor(self, name):
        for t in self.tensors:
            if t["name"] == name: return t
        return None

def enc_str(s): b = s.encode(); return struct.pack("<Q", len(b)) + b
def enc_kv_u32(k, v): return enc_str(k) + struct.pack("<I", 4) + struct.pack("<I", v)

def read_safetensors(path):
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    out = {}
    for k, v in h.items():
        if k == "__metadata__": continue

def enc_str(s): b = s.encode(); return struct.pack("<Q", len(b)) + b
def enc_kv_u32(k, v): return enc_str(k) + struct.pack("<I", 4) + struct.pack("<I", v)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trunk"); ap.add_argument("mtp"); ap.add_argument("out")
    a = ap.parse_args(); t0 = time.time()
    R = Reader(a.trunk); arch = R.get("general.architecture"); L = R.get(f"{arch}.block_count")
    if R.get(f"{arch}.nextn_predict_layers"): raise SystemExit(f"{a.trunk} already has nextn layers")
    M = Reader(a.mtp); Lm = M.get(f"{arch}.block_count"); n = M.get(f"{arch}.nextn_predict_layers") or 0
    if M.get("general.architecture") != arch or not n: raise SystemExit(f"{a.mtp}: not a {arch} file with nextn layers")
    if Lm - n != L: raise SystemExit(f"trunk has {L} layers, the MTP file's trunk {Lm - n}")
    for k in (f"{arch}.embedding_length", f"{arch}.feed_forward_length", f"{arch}.vocab_size"):
        if R.get(k) != M.get(k): raise SystemExit(f"{k}: trunk {R.get(k)} vs MTP file {M.get(k)}")
    new = [t for t in M.tensors if any(t["name"].startswith(f"blk.{l}.") for l in range(L, Lm))]
    bad = [(t["name"], t["type"]) for t in new if t["type"] not in OK_TYPES]
    if bad: raise SystemExit(f"MTP tensors of types stock llama.cpp Metal can't run: {bad}")
    print(f"{a.trunk}: {arch}, {L} layers, {len(R.tensors)} tensors")
    print(f"{a.mtp}: {n} nextn layer(s), {len(new)} tensors:", ", ".join(f"{t['name']} {OK_TYPES[t['type']]}" for t in new))
    kvb = []; nkv = 0; changed = []
    for k, t, raw, v in R.kv:
        if k == f"{arch}.block_count":
            kvb.append(enc_kv_u32(k, Lm)); changed.append(f"{k} {L} -> {Lm}")
        elif t == 9 and isinstance(v, tuple) and v[2] == L:
            mv = M.get(k)   # per-layer arrays: take the MTP file's own (length Lm) when it has one
            if not (isinstance(mv, tuple) and mv[2] == Lm and mv[3] is not None): raise SystemExit(f"{k}: per-layer array, no {Lm}-long copy in the MTP file")
            et = mv[1]; vals = mv[3]
            if v[3] is not None and list(v[3]) != list(vals[:L]): raise SystemExit(f"{k}: the trunk's per-layer values differ from the MTP file's")
            kvb.append(enc_str(k) + struct.pack("<I", 9) + struct.pack("<IQ", et, len(vals)) + struct.pack("<%d%s" % (len(vals), Reader.SC[et]), *vals))
            changed.append(f"{k}: per-layer array {L} -> {Lm} (from the MTP file)")
        else:
            kvb.append(enc_str(k) + struct.pack("<I", t) + raw)
        nkv += 1
    kvb.append(enc_kv_u32(f"{arch}.nextn_predict_layers", n)); nkv += 1; changed.append(f"{arch}.nextn_predict_layers = {n}")
    print("metadata:", "; ".join(changed))
    al = R.align
    def pad(x): return (x + al - 1) // al * al
    order = sorted(R.tensors, key=lambda t: t["off"])
    infos = []; off = 0
    for t in order: infos.append((t["name"], t["ne"], t["type"], off, R, t)); off = pad(off + t["bytes"])
    for t in new: infos.append((t["name"], t["ne"], t["type"], off, M, t)); off = pad(off + t["bytes"])
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(infos), nkv) + b"".join(kvb)
    for name, ne, ty, o, _, _ in infos:
        hdr += enc_str(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", x) for x in ne) + struct.pack("<IQ", ty, o)
    hdr += b"\0" * (pad(len(hdr)) - len(hdr))
    tmp = a.out + ".part"
    with open(tmp, "wb") as f:
        f.write(hdr); base = f.tell()
        for name, ne, ty, o, src_r, t in infos:
            f.seek(base + o); src = src_r.data + t["off"]; left = t["bytes"]
            while left:
                c = min(left, 64 << 20); f.write(src_r.m[src:src + c]); src += c; left -= c
        f.truncate(base + off)
    os.replace(tmp, a.out)
    nb = sum(t["bytes"] for t in new)
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 1e9:.3f} GB (+{nb / 1e6:.0f} MB MTP) in {time.time() - t0:.0f} s")

if __name__ == "__main__":
    sys.exit(main())
