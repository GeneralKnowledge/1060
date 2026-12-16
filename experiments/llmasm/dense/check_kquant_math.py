# Emulate dense_kernels.cu Q4_K / Q6_K mat-vec math (integer dp4a + float combine) on real MiniCPM5 rows fetched
# by HTTP range, against gguf-py's reference dequantize + the same int8 activations.
import struct, sys, urllib.request, numpy as np
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as T
URL = "https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/resolve/8ad02b786ab81e33d465e1c80562640c55ab2877/MiniCPM5-2B-Q4_K_M.gguf"
def rng(a, b):
    r = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b-1}"}); return urllib.request.urlopen(r).read()
hdr = rng(0, 12_000_000); o = 4
def u32():
    global o; v = struct.unpack_from('<I', hdr, o)[0]; o += 4; return v
def u64():
    global o; v = struct.unpack_from('<Q', hdr, o)[0]; o += 8; return v
def s():
    global o; n = u64(); v = hdr[o:o+n]; o += n; return v.decode()
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(t):
    global o
    if t == 8: return s()
    if t == 9:
        et = u32(); n = u64(); [val(et) for _ in range(n)]; return None
    v = hdr[o:o+SZ[t]]; o += SZ[t]; return v
ver = u32(); nt = u64(); nk = u64(); align = 32
for _ in range(nk):
    k = s(); t = u32(); v = val(t)
    if k == 'general.alignment': align = struct.unpack('<I', v)[0]
tens = {}
for _ in range(nt):
    n = s(); nd = u32(); dims = [u64() for _ in range(nd)]; t = u32(); off = u64(); tens[n] = (dims, t, off)
data0 = (o + align - 1) // align * align

def quant_act(x):   # k_quant / k_rmsnorm_q: per 32, d = amax/127, round half away? __float2int_rn = nearest even
    x = x.reshape(-1, 32); amax = np.abs(x).max(1); d = (amax / 127).astype(np.float32)
    inv = np.where(d > 0, 1 / np.where(d > 0, d, 1), 0).astype(np.float32)
    q = np.rint(x * inv[:, None]).astype(np.int8); return q.reshape(-1), d

def emul_q4k(rowb, K, xq, xd):
    acc = np.float32(0)
    for p in range(K // 64):
        blk = rowb[(p >> 2) * 144:(p >> 2) * 144 + 144]; jj = p & 3
        d, dmin = np.frombuffer(blk[:4], np.float16).astype(np.float32)
        a, b, c = struct.unpack('<III', blk[4:16])
        def sm(j):
            k = 8 * (j & 3)
            if j < 4: return (a >> k) & 63, (b >> k) & 63
            return ((c >> k) & 0xF) | (((a >> k) >> 6 & 3) << 4), ((c >> k) >> 4 & 0xF) | (((b >> k) >> 6 & 3) << 4)
        sc0, m0 = sm(2 * jj); sc1, m1 = sm(2 * jj + 1)
        qs = np.frombuffer(blk[16 + 32 * jj:48 + 32 * jj], np.uint8).astype(np.int32)
        x0 = p * 64
        lo = xq[x0:x0 + 32].astype(np.int32); hi = xq[x0 + 32:x0 + 64].astype(np.int32)
        d0 = int(((qs & 15) * lo).sum()); d1 = int(((qs >> 4) * hi).sum()); s0 = int(lo.sum()); s1 = int(hi.sum())
        acc += np.float32(xd[x0 // 32] * (d * sc0 * d0 - dmin * m0 * s0) + xd[x0 // 32 + 1] * (d * sc1 * d1 - dmin * m1 * s1))
    return acc

def repack_q6k(rowb, K):   # host repack (dense_pascal.c does the same): ql, qh, sc, d planes
    nb = K // 256; ql = bytearray(); qh = bytearray(); sc = bytearray(); dd = bytearray()
    for b in range(nb):
        blk = rowb[b * 210:(b + 1) * 210]
        ql += blk[0:128]; qh += blk[128:192]; sc += blk[192:208]; dd += blk[208:210]
    return bytes(ql), bytes(qh), np.frombuffer(bytes(sc), np.int8), np.frombuffer(bytes(dd), np.float16).astype(np.float32)

def emul_q6k(rowb, K, xq, xd):
    ql, qh, sc, dd = repack_q6k(rowb, K); acc = np.float32(0)
    for u in range(K // 32):
        b, n, t = u >> 3, (u >> 2) & 1, u & 3
        o1 = b * 128 + n * 64 + 8 * t; oh = b * 64 + n * 32 + 8 * t
        A = struct.unpack('<II', ql[o1:o1 + 8]); B = struct.unpack('<II', ql[o1 + 32:o1 + 40]); H = struct.unpack('<II', qh[oh:oh + 8])
        base = b * 256 + n * 128 + 8 * t; d = dd[b]
        for g in range(4):
            dot = 0; sm = 0
            for h in range(2):
                a, bb, hh = A[h], B[h], H[h]
                q = [(a & 0x0F0F0F0F) | ((hh << 4) & 0x30303030), (bb & 0x0F0F0F0F) | ((hh << 2) & 0x30303030),
                     ((a >> 4) & 0x0F0F0F0F) | (hh & 0x30303030), ((bb >> 4) & 0x0F0F0F0F) | ((hh >> 2) & 0x30303030)][g] & 0xFFFFFFFF
                qb = np.frombuffer(struct.pack('<I', q), np.uint8).astype(np.int32)
                xv = xq[base + 32 * g + 4 * h: base + 32 * g + 4 * h + 4].astype(np.int32)
                dot += int((qb * xv).sum()); sm += int(xv.sum())
            acc += np.float32(xd[(base + 32 * g) // 32] * d * float(sc[b * 16 + n * 8 + (t >> 1) + 2 * g]) * (dot - 32 * sm))
    return acc

rs = np.random.default_rng(0); worst = 0
for name, nrows in (("blk.0.ffn_gate.weight", 3), ("blk.0.ffn_down.weight", 3), ("blk.0.attn_v.weight", 2), ("blk.1.ffn_down.weight", 2), ("output.weight", 2), ("blk.5.attn_q.weight", 2)):
    dims, t, off = tens[name]; K = dims[0]; bpr = K // 256 * (144 if t == 12 else 210)
    raw = rng(data0 + off, data0 + off + nrows * bpr)
    x = (rs.standard_normal(K) * (1 + 3 * (rs.random(K) < 0.02))).astype(np.float32)
    xq, xd = quant_act(x); xdeq = (xq.reshape(-1, 32).astype(np.float32) * xd[:, None]).reshape(-1)
    for r in range(nrows):
        rowb = raw[r * bpr:(r + 1) * bpr]
        w = dequantize(np.frombuffer(rowb, np.uint8), T(t)).reshape(-1)[:K].astype(np.float64)
        ref = float(w @ xdeq.astype(np.float64))
        got = float(emul_q4k(rowb, K, xq, xd) if t == 12 else emul_q6k(rowb, K, xq, xd))
        rel = abs(got - ref) / (np.abs(w) @ np.abs(xdeq) + 1e-12); worst = max(worst, rel)
        print(f"{name:24s} type {'Q4_K' if t == 12 else 'Q6_K'} K {K} row {r}: ref {ref:+.6f} emul {got:+.6f} rel {rel:.2e}")
print("worst rel err", worst, "PASS" if worst < 1e-5 else "FAIL")
