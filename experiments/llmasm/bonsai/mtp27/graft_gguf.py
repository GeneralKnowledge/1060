#!/usr/bin/env python3
"""Graft Qwen3.5-27B's MTP layer onto Ternary-Bonsai-2-27B: write a new GGUF = the Bonsai GGUF unchanged +
blk.<L>.* nextn tensors (Q8_0 matrices, F32 norms) + qwen35.block_count L+1, qwen35.nextn_predict_layers 1.
The same layout as PrismML's Bonsai-9B "PQ2_0-MTP-Q8_0" file, so the PrismML fork (--spec-type draft-mtp)
and our engine (BONSAI_MTP=<this file>) can both load it.

    python3 graft_gguf.py BONSAI_27B.gguf MTP_DIR/mtp.safetensors OUT.gguf [--ref9b Bonsai-9B-PQ2_0-MTP-Q8_0.gguf]

Why the weights can be used unchanged (low-bit thread, PrismML fork source): Prism's Hadamard folding is per
matmul input and the token embedding is an inverse-after-lookup table, so the residual stream between layers
is in Qwen's own basis. The MTP tensors are therefore NOT listed in prism.hadamard.weight_names.
Norms: Qwen3.5 stores zero-centred RMSNorm weights (applied as 1 + w); GGUF stores 1 + w. The script checks
this against the Bonsai trunk's own q_norm before adding 1, and says what it did.
--ref9b: compares the tensor names / nextn keys with PrismML's 9B MTP file and stops on a mismatch.
Streams the 5.9 GB copy (64 MB chunks); RAM use ~1 GB. Needs numpy.
"""
import argparse, json, mmap, os, struct, sys, time
import numpy as np

T_F32, T_Q8_0 = 0, 8
ALIGN_DEF = 32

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
    def f32(self, name):
        t = self.tensor(name); n = int(np.prod(t["ne"]))
        assert t["type"] == T_F32, (name, t["type"])
        return np.frombuffer(self.m, dtype=np.float32, count=n, offset=self.data + t["off"])

def enc_str(s): b = s.encode(); return struct.pack("<Q", len(b)) + b
def enc_kv_u32(k, v): return enc_str(k) + struct.pack("<I", 4) + struct.pack("<I", v)

def read_safetensors(path):
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    out = {}
    for k, v in h.items():
        if k == "__metadata__": continue
        b0, b1 = v["data_offsets"]; raw = m[base + b0:base + b1]
        if v["dtype"] == "BF16": a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif v["dtype"] == "F16": a = np.frombuffer(raw, np.float16).astype(np.float32)
        elif v["dtype"] == "F32": a = np.frombuffer(raw, np.float32).copy()
        else: raise SystemExit(f"{k}: dtype {v['dtype']} unsupported")
        out[k[k.index("mtp."):]] = a.reshape(v["shape"])
    return out

def read_safetensors_any(path):   # {full name: float32 array}
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; out = {}
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    for k, v in h.items():
        if k == "__metadata__": continue
        raw = m[base + v["data_offsets"][0]:base + v["data_offsets"][1]]
        out[k] = ((np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32) if v["dtype"] == "BF16"
                  else np.frombuffer(raw, np.float16 if v["dtype"] == "F16" else np.float32).astype(np.float32))
    return out

def q8_0(w):   # ggml quantize_row_q8_0_ref: d = amax / 127, q = roundf(x / d)
    x = w.reshape(-1, 32).astype(np.float32)
    amax = np.abs(x).max(axis=1); d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0).astype(np.float32)
    v = x * inv[:, None]; q = np.trunc(v + np.copysign(0.5, v)).astype(np.int8)
    out = np.empty((x.shape[0], 34), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2); out[:, 2:] = q.view(np.uint8)
    return out.tobytes()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("gguf"); ap.add_argument("mtp"); ap.add_argument("out"); ap.add_argument("--ref9b")
    ap.add_argument("--ref", help="trunk_ref.safetensors (fetch_mtp.py): the checkpoint's own layer-3 norms, to decide the norm convention exactly")
    ap.add_argument("--fix-norms", action="store_true", help="OUT exists: rewrite only its MTP norm tensors in place (seconds, no 6 GB copy)")
    a = ap.parse_args(); t0 = time.time()
    R = Reader(a.gguf); arch = R.get("general.architecture"); L = R.get(f"{arch}.block_count")
    assert arch == "qwen35", arch
    if R.get(f"{arch}.nextn_predict_layers"): raise SystemExit("this GGUF already has nextn layers")
    D = R.get(f"{arch}.embedding_length"); F = R.get(f"{arch}.feed_forward_length")
    print(f"{a.gguf}: {arch}, {L} layers, D {D}, F {F}, {len(R.tensors)} tensors, alignment {R.align}")
    W = read_safetensors(a.mtp)
    print(f"{a.mtp}: {len(W)} tensors:", ", ".join(f"{k} {list(v.shape)}" for k, v in sorted(W.items())))
    nl = L  # the new layer index
    P = "mtp.layers.0."
    mapping = [  # (gguf name, hf name, kind)
        (f"blk.{nl}.nextn.eh_proj.weight", "mtp.fc.weight", "mat"),
        (f"blk.{nl}.nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", "norm"),
        (f"blk.{nl}.nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight", "norm"),
        (f"blk.{nl}.nextn.shared_head_norm.weight", "mtp.norm.weight", "norm"),
        (f"blk.{nl}.attn_norm.weight", P + "input_layernorm.weight", "norm"),
        (f"blk.{nl}.post_attention_norm.weight", P + "post_attention_layernorm.weight", "norm"),
        (f"blk.{nl}.attn_q.weight", P + "self_attn.q_proj.weight", "mat"),
        (f"blk.{nl}.attn_k.weight", P + "self_attn.k_proj.weight", "mat"),
        (f"blk.{nl}.attn_v.weight", P + "self_attn.v_proj.weight", "mat"),
        (f"blk.{nl}.attn_output.weight", P + "self_attn.o_proj.weight", "mat"),
        (f"blk.{nl}.attn_q_norm.weight", P + "self_attn.q_norm.weight", "norm"),
        (f"blk.{nl}.attn_k_norm.weight", P + "self_attn.k_norm.weight", "norm"),
        (f"blk.{nl}.ffn_gate.weight", P + "mlp.gate_proj.weight", "mat"),
        (f"blk.{nl}.ffn_up.weight", P + "mlp.up_proj.weight", "mat"),
        (f"blk.{nl}.ffn_down.weight", P + "mlp.down_proj.weight", "mat"),
    ]
    missing = [h for _, h, _ in mapping if h not in W]
    if missing: raise SystemExit(f"MTP tensors not found: {missing}")
    extra = sorted(set(W) - {h for _, h, _ in mapping})
    if extra: print("note: unused checkpoint tensors (embed/lm_head copies are not needed):", extra)
    # shape checks against the trunk (an attention layer of the trunk = the first layer with attn_q)
    al = next(l for l in range(L) if R.tensor(f"blk.{l}.attn_q.weight"))
    for g, h, kind in mapping:
        if kind != "mat" or "nextn" in g: continue
        ref = R.tensor(g.replace(f"blk.{nl}.", f"blk.{al}."))
        if list(W[h].shape[::-1]) != ref["ne"]: raise SystemExit(f"{h} {list(W[h].shape)} vs trunk {ref['name']} ne {ref['ne']}")
    if list(W["mtp.fc.weight"].shape) != [D, 2 * D]: raise SystemExit(f"mtp.fc {list(W['mtp.fc.weight'].shape)} != [{D}, {2 * D}]")
    # norm convention: compare with the trunk's own q_norm (same role, GGUF convention)
    tq = R.f32(f"blk.{al}.attn_q_norm.weight"); hq = W[P + "self_attn.q_norm.weight"].ravel()
    add1 = abs(float(hq.mean()) + 1 - float(tq.mean())) < abs(float(hq.mean()) - float(tq.mean()))
    how = f"trunk blk.{al}.attn_q_norm mean {tq.mean():.3f} vs MTP q_norm mean {hq.mean():.3f} (weak: different layers)"
    if a.ref:   # exact: the same trunk tensors in both files
        Rf = read_safetensors_any(a.ref); d0 = d1 = 0.0; parts = []
        for suf, g in (("layers.3.self_attn.q_norm.weight", "blk.3.attn_q_norm.weight"), ("layers.3.self_attn.k_norm.weight", "blk.3.attn_k_norm.weight"),
                       ("layers.3.input_layernorm.weight", "blk.3.attn_norm.weight"), ("layers.3.post_attention_layernorm.weight", "blk.3.post_attention_norm.weight")):
            k = next((k for k in Rf if k.endswith(suf)), None)
            if k is None or R.tensor(g) is None: continue
            h = Rf[k].ravel(); gg = R.f32(g)
            e0, e1 = float(np.abs(gg - h).mean()), float(np.abs(gg - (h + 1)).mean()); d0 += e0; d1 += e1
            parts.append(f"{g}: |gguf - ckpt| {e0:.4f}, |gguf - (ckpt + 1)| {e1:.4f}")
        if parts:
            add1 = d1 < d0; how = "exact check on the trunk's layer-3 norms: " + "; ".join(parts)
    print(f"norm convention: {how} -> {'adding 1 (zero-centred)' if add1 else 'used as is'}")
    if a.ref9b:   # PrismML's 9B MTP file: same nextn tensor names / keys?
        R9 = Reader(a.ref9b); L9 = R9.get("qwen35.block_count"); n9 = R9.get("qwen35.nextn_predict_layers"); m9 = L9 - n9
        s9 = {t["name"][len(f"blk.{m9}."):]: t["type"] for t in R9.tensors if t["name"].startswith(f"blk.{m9}.")}
        s27 = {g[len(f"blk.{nl}."):] for g, _, _ in mapping}
        print(f"9B reference: block_count {L9}, nextn {n9}, MTP layer blk.{m9}: {sorted(s9)}")
        if set(s9) != s27: raise SystemExit(f"tensor names differ from the 9B MTP file: only 9B {sorted(set(s9) - s27)}, only ours {sorted(s27 - set(s9))}")
        k27 = {e[0] for e in R.kv}; extra9 = [e[0] for e in R9.kv if e[0] not in k27 and "nextn" in e[0]]
        print("9B nextn keys:", extra9)
    # new tensors
    new = []
    for g, h, kind in mapping:
        w = W[h]
        if kind == "norm":
            v = w.astype(np.float32).ravel() + (1.0 if add1 else 0.0); new.append((g, [v.size], T_F32, v.tobytes()))
        else:
            rows, K = w.shape; new.append((g, [K, rows], T_Q8_0, q8_0(w)))
    if a.fix_norms:   # rewrite the norm tensors of an existing graft in place
        O = Reader(a.out); n_fixed = 0
        with open(a.out, "r+b") as f:
            for g, ne, ty, data in new:
                if ty != T_F32: continue
                t = O.tensor(g)
                if t is None or t["type"] != T_F32 or int(np.prod(t["ne"])) * 4 != len(data): raise SystemExit(f"{a.out}: {g} missing or different")
                f.seek(O.data + t["off"]); f.write(data); n_fixed += 1
        print(f"rewrote {n_fixed} norm tensors of {a.out} in place ({'+1' if add1 else 'as is'}) in {time.time() - t0:.0f} s")
        return 0
    # KV: block_count + 1, nextn_predict_layers 1; per-layer arrays of length L get one more element (copy of the last)
    kvb = []; nkv = 0; changed = []
    for k, t, raw, v in R.kv:
        if k == f"{arch}.block_count":
            kvb.append(enc_kv_u32(k, L + 1)); changed.append(f"{k} {L} -> {L + 1}")
        elif t == 9 and isinstance(v, tuple) and v[2] == L and v[3] is not None and v[1] in Reader.SC:
            et = v[1]; vals = list(v[3]) + [v[3][-1]]
            kvb.append(enc_str(k) + struct.pack("<I", 9) + struct.pack("<IQ", et, len(vals)) + struct.pack("<%d%s" % (len(vals), Reader.SC[et]), *vals))
            changed.append(f"{k}: per-layer array {L} -> {L + 1} (last value repeated)")
        else:
            kvb.append(enc_str(k) + struct.pack("<I", t) + raw)
        nkv += 1
    kvb.append(enc_kv_u32(f"{arch}.nextn_predict_layers", 1)); nkv += 1; changed.append(f"{arch}.nextn_predict_layers = 1 (new)")
    print("metadata:", "; ".join(changed))
    # tensor infos with new offsets: originals in file order, then the new ones
    al_ = R.align
    def pad(n): return (n + al_ - 1) // al_ * al_
    order = sorted(R.tensors, key=lambda t: t["off"])
    infos = []; off = 0
    for t in order:
        infos.append((t["name"], t["ne"], t["type"], off)); off = pad(off + t["bytes"])
    for g, ne, ty, data in new:
        infos.append((g, ne, ty, off)); off = pad(off + len(data))
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(infos), nkv) + b"".join(kvb)
    for n, ne, ty, o in infos:
        hdr += enc_str(n) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", x) for x in ne) + struct.pack("<IQ", ty, o)
    hdr += b"\0" * (pad(len(hdr)) - len(hdr))
    tmp = a.out + ".part"
    with open(tmp, "wb") as f:
        f.write(hdr); base = f.tell()
        for (n, ne, ty, o), t in zip(infos, order):
            f.seek(base + o); src = R.data + t["off"]; left = t["bytes"]
            while left:
                c = min(left, 64 << 20); f.write(R.m[src:src + c]); src += c; left -= c
        for (n, ne, ty, o), (g, _, _, data) in zip(infos[len(order):], new):
            f.seek(base + o); f.write(data)
        f.truncate(base + off)
    os.replace(tmp, a.out)
    nb = sum(len(d) for *_, d in new)
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 1e9:.2f} GB (MTP layer {nb / 1e6:.0f} MB: Q8_0 matrices + F32 norms) in {time.time() - t0:.0f} s")
    return 0

if __name__ == "__main__":
    sys.exit(main())
