// kv8_kernels.cuh - quantized K/V cache: 8, 4 or 3 bits (thread "Test 8-bit KV cache quality on the 9B", 2026-12-08).
// LOSSY, opt-in only (bonsai_serve BONSAI_KV=8|4|3, kv8.h). Separate copies of the K/V write, the tiled attention and
// the combine kernels, so the exact fp16 / fp32 kernels are untouched (their code is byte-identical with this file).
//
// A K or V row = one (position, KV head), HD = 256 values, stored in RB = 256 * B / 8 bytes:
//   B = 8: int8 codes -127..127, value = code * scale
//   B = 4: nibbles (element e: byte e / 2, low nibble = even e), value = cb[code] * scale
//   B = 3: 2 planes: low 2 bits (byte e / 4, bits 2 * (e % 4)) in bytes 0..63, high bit (byte 64 + e / 8, bit e % 8);
//          value = cb[code] * scale
// Scales: NG groups per row (1 = per row, 8 = per 32 values), fp32 [row][NG], dynamic (absmax, or RMS with a
// Lloyd-Max codebook) unless st != 0 (B = 8, NG = 1 only: static per-head / per-tensor row scale from calibration;
// values past it saturate). cf (optional, [KV][HD]): per-channel factor, x is divided by it before quantization
// (static per-channel scaling, or smoothing). rot (optional): the row is multiplied by a fixed orthonormal
// randomized Hadamard matrix before quantization (QuaRot / TurboQuant style: spreads outlier channels). K rotation
// rotates the query the same way (scores unchanged); V rotation is undone in k_attn_combine_kq.
// cb: the 2^B levels (B < 8). Uniform: (c - (2^B - 1) / 2), scale = absmax / ((2^B - 1) / 2). Lloyd-Max (lm = 1):
// Gaussian levels, scale = group RMS.

template <int B> struct KQ { static constexpr int RB = 256 * B / 8; };

__device__ __forceinline__ float block_max(float v, float *red) {   // red: >= 32 floats; all threads call
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float t = lane < nw ? red[lane] : 0.f;
    return warp_max(t);
}
__device__ __forceinline__ float kq_sign(int t) { return ((unsigned)(t * 0x9E3779B1u) >> 31) ? -1.f : 1.f; }
// orthonormal randomized Hadamard over a 256-thread block: forward y = H (s * x) / 16, inverse x = s * (H y) / 16
__device__ __forceinline__ float kq_fwht(float x, float *buf, bool inverse) {
    int t = threadIdx.x;
    if (!inverse) x *= kq_sign(t);
    __syncthreads();
    buf[t] = x;
    #pragma unroll
    for (int h = 1; h < 256; h <<= 1) {
        __syncthreads();
        float a = buf[t], b = buf[t ^ h];
        __syncthreads();
        buf[t] = (t & h) ? b - a : a + b;
    }
    __syncthreads();
    float y = buf[t] * 0.0625f;
    return inverse ? y * kq_sign(t) : y;
}

// decode 8 consecutive values at element e (multiple of 8) of a row; cb: shared codebook
template <int B> __device__ __forceinline__ void kq_ld8(const uint8_t *row, int e, const float *cb, float *o) {
    if constexpr (B == 8) {
        uint2 u = *(const uint2 *)(row + e);
        #pragma unroll
        for (int k = 0; k < 4; k++) { o[k] = (float)(int8_t)(u.x >> (8 * k)); o[4 + k] = (float)(int8_t)(u.y >> (8 * k)); }
    } else if constexpr (B == 4) {
        uint32_t u = *(const uint32_t *)(row + e / 2);
        #pragma unroll
        for (int k = 0; k < 8; k++) o[k] = cb[(u >> (4 * k)) & 15];
    } else {
        uint32_t lo = *(const unsigned short *)(row + e / 4), hi = row[64 + e / 8];
        #pragma unroll
        for (int k = 0; k < 8; k++) o[k] = cb[((lo >> (2 * k)) & 3) | (((hi >> k) & 1) << 2)];
    }
}

// kq_ld8 split in two for B = 4 / 3: the raw load (issued early, a chunk ahead) and the codebook decode
struct KQRaw { uint32_t lo, hi; };
template <int B> __device__ __forceinline__ KQRaw kq_raw8(const uint8_t *row, int e) {
    if constexpr (B == 4) return KQRaw{*(const uint32_t *)(row + e / 2), 0u};
    else return KQRaw{(uint32_t)*(const unsigned short *)(row + e / 4), (uint32_t)row[64 + e / 8]};
}
template <int B> __device__ __forceinline__ void kq_dec8(KQRaw r, const float *cb, float *o) {
    #pragma unroll
    for (int k = 0; k < 8; k++)
        o[k] = B == 4 ? cb[(r.lo >> (4 * k)) & 15] : cb[((r.lo >> (2 * k)) & 3) | (((r.hi >> k) & 1) << 2)];
}

// one K or V row (this thread's value xv) -> codes + scale(s); all 256 threads of the CTA call it
template <int B>
__device__ __forceinline__ void kq_put_row(float xv, const float *cf, int rot, const float *stv, int ng, int lm, float *sc, uint8_t *dst,
                                           const float *cb, float *buf, float *r32, int kh, size_t row) {
    const int HD = 256, L = 1 << B;
    int t = threadIdx.x, lane = t & 31;
    if (cf) xv /= cf[kh * HD + t];
    if (rot) xv = kq_fwht(xv, buf, false);
    float s;
    if (stv) s = stv[kh];
    else if (ng == 1) {
        if (lm) s = sqrtf(block_sum(xv * xv, r32) / 256.f);
        else s = block_max(fabsf(xv), r32);
    } else {   // ng == 8: one warp = one group of 32
        if (lm) s = sqrtf(warp_sum(xv * xv) / 32.f);
        else s = warp_max(fabsf(xv));
    }
    if (!stv) {
        if (!lm) s /= B == 8 ? 127.f : (L - 1) * 0.5f;
        if (!(s > 0.f)) s = 1.f;
    }
    int g = ng == 1 ? 0 : t >> 5;
    if (ng == 1 ? t == 0 : lane == 0) sc[row * ng + g] = s;
    float y = xv / s;
    if constexpr (B == 8) {
        dst[t] = (uint8_t)(int8_t)max(-127, min(127, __float2int_rn(y)));
    } else {
        int code;
        if (!lm) code = max(0, min(L - 1, __float2int_rn(y + (L - 1) * 0.5f)));
        else { code = 0; for (int i = 1; i < L; i++) code += y > 0.5f * (cb[i - 1] + cb[i]); }
        if constexpr (B == 4) {
            int nb = __shfl_down_sync(0xffffffffu, code, 1);
            if (!(t & 1)) dst[t >> 1] = (uint8_t)(code | (nb << 4));
        } else {
            int lo = code & 3;
            int l1 = __shfl_down_sync(0xffffffffu, lo, 1), l2 = __shfl_down_sync(0xffffffffu, lo, 2), l3 = __shfl_down_sync(0xffffffffu, lo, 3);
            if (!(t & 3)) dst[t >> 2] = (uint8_t)(lo | (l1 << 2) | (l2 << 4) | (l3 << 6));
            unsigned hb = __ballot_sync(0xffffffffu, code >> 2);
            if (!(t & 7)) dst[64 + (t >> 3)] = (uint8_t)(hb >> lane);
        }
    }
}
// = k_qk_rope_cols (grid (H + KV, T), block 256): Q as before (rotated if rk), K (BK bits) / V (BV bits) quantized.
// cbg: the levels of the narrower width when it is below 8 (one codebook: mixed widths are 8 + 4 or 8 + 3)
template <int BK, int BV>
__device__ __forceinline__ void qk_rope_kq(const State *st, const float *qkv, int qkv_stride, const float *qn,
        const float *kn, float *q, uint8_t *kc, uint8_t *vc, int H, int KV, int n_rot, float eps, float theta,
        float *ksc, float *vsc, const float *kcf, const float *vcf, const float *kst, const float *vst,
        const float *cbg, int ngk, int ngv, int lm, int rk, int rv) {
    __shared__ float buf[256], r32[32], cb[16];
    const int HD = 256;
    int h = blockIdx.x, t = threadIdx.x, c = blockIdx.y;
    if ((BK < 8 || BV < 8) && t < 16) cb[t] = cbg[t];
    uint32_t pos = st->pos + c;
    qkv += (size_t)c * qkv_stride;
    bool isq = h < H;
    int kh = h - H;
    const float *src = isq ? qkv + h * 2 * HD : qkv + H * 2 * HD + kh * HD;
    float v = src[t];
    float ss = block_sum(v * v, r32);
    v = v * rsqrtf(ss / HD + eps) * (isq ? qn[t] : kn[t]);
    buf[t] = v;
    __syncthreads();
    int half = n_rot / 2;
    float o = v;
    if (t < n_rot) {
        int i = t % half;
        float ang = (float)pos * powf(theta, -2.f * i / n_rot), cs, sn;
        sincosf(ang, &sn, &cs);
        o = t < half ? buf[t] * cs - buf[t + half] * sn : buf[t] * cs + buf[t - half] * sn;
    }
    if (isq) {   // the whole CTA takes this branch (h is per CTA)
        if (rk) o = kq_fwht(o, buf, false);
        q[(size_t)c * H * HD + h * HD + t] = o;
        return;
    }
    size_t row = (size_t)pos * KV + kh;
    float vx = qkv[H * 2 * HD + KV * HD + kh * HD + t];
    kq_put_row<BK>(o, kcf, rk, kst, ngk, BK == 8 ? 0 : lm, ksc, kc + row * KQ<BK>::RB, cb, buf, r32, kh, row);
    kq_put_row<BV>(vx, vcf, rv, vst, ngv, BV == 8 ? 0 : lm, vsc, vc + row * KQ<BV>::RB, cb, buf, r32, kh, row);
}
#define ROPE_KQ(NAME, BK, BV) \
extern "C" __global__ void __launch_bounds__(256) NAME(const State *st, const float *qkv, int qkv_stride, const float *qn, \
        const float *kn, float *q, uint8_t *kc, uint8_t *vc, int H, int KV, int n_rot, float eps, float theta, \
        float *ksc, float *vsc, const float *kcf, const float *vcf, const float *kst, const float *vst, const float *cb, int ngk, int ngv, int lm, int rk, int rv) \
{ qk_rope_kq<BK, BV>(st, qkv, qkv_stride, qn, kn, q, kc, vc, H, KV, n_rot, eps, theta, ksc, vsc, kcf, vcf, kst, vst, cb, ngk, ngv, lm, rk, rv); }
ROPE_KQ(k_qk_rope_cols_kq8, 8, 8) ROPE_KQ(k_qk_rope_cols_kq4, 4, 4) ROPE_KQ(k_qk_rope_cols_kq3, 3, 3)
ROPE_KQ(k_qk_rope_cols_kq84, 8, 4) ROPE_KQ(k_qk_rope_cols_kq83, 8, 3)   // K 8 bits, V 4 / 3 bits

// = attn_fl (tune_kernels.cuh) over a quantized cache, contiguous layout only. Dequantization: K in the staging
// (codes * group scale; the K slice of FL_DK = 32 dims is one group when NG = 8), cf of K folded into the query;
// V: codes * group scale of the lane's 8 dims (staged per sub-tile in sVs), cf of V applied to the output.
template <int BK, int BV, int MR, int VS>
__device__ __forceinline__ void attn_fl_kq(const State *st, const float *q, const uint8_t *kc, const uint8_t *vc, float2 *pml, float *pacc,
                                           int H, int KV, int T, int NS, unsigned by,
                                           const float *ksc, const float *vsc, const float *kcf, const float *vcf, const float *cbg, int ngk, int ngv) {
    const int HD = 256, RG = MR / 4, PGN = 256 / RG, PP = FL_PT / PGN, RPW = MR / 8, RBK = KQ<BK>::RB, RBV = KQ<BV>::RB;
    __shared__ __align__(16) float sQ[MR][FL_DK + 4];
    __shared__ __align__(16) float sK[FL_PT][FL_DK + 4];
    __shared__ float sS[MR][FL_PT + 1];
    __shared__ float sM[MR], sL[MR], sC[MR];
    __shared__ float sVs[FL_PT][8];
    __shared__ float cb[16];
    int kvh = blockIdx.x, s = by % NS, t = threadIdx.x, w = t >> 5, lane = t & 31;
    if ((BK < 8 || BV < 8) && t < 16) cb[t] = cbg[t];
    int G = H / KV, cpg = MR / G, cb0 = (by / NS) * cpg;
    if (cb0 >= T) return;
    int ncg = min(cpg, T - cb0) * G;
    int pos = st->pos + cb0, j0 = s * ATT_S;
    int nmax = pos + ncg / G;
    if (j0 >= nmax) return;
    int len = min(ATT_S, nmax - j0);
    const float scale = rsqrtf((float)HD);
    for (int r = t; r < MR; r += blockDim.x) { sM[r] = -1e30f; sL[r] = 0.f; sC[r] = 0.f; }
    int rg = t / PGN, pg = t % PGN;
    int vg = ngv == 1 ? 0 : lane >> 2;   // the V group of this lane's 8 dims
    float acc_o[RPW][8];
    #pragma unroll
    for (int i = 0; i < RPW; i++)
        #pragma unroll
        for (int k = 0; k < 8; k++) acc_o[i][k] = 0.f;
    for (int sub0 = 0; sub0 < len; sub0 += FL_PT) {
        int plen = min(FL_PT, len - sub0);
        __syncthreads();                        // the previous sub-tile's readers of sVs are done
        for (int i = t; i < FL_PT * ngv; i += blockDim.x) {
            int p = i / ngv, g = i % ngv;
            sVs[p][g] = p < plen ? vsc[((size_t)(j0 + sub0 + p) * KV + kvh) * ngv + g] : 0.f;
        }
        float sacc[4][PP];
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int k = 0; k < PP; k++) sacc[i][k] = 0.f;
        for (int d0 = 0; d0 < HD; d0 += FL_DK) {
            __syncthreads();
            for (int i = t; i < MR * (FL_DK / 4); i += blockDim.x) {
                int r = i / (FL_DK / 4), k4 = i % (FL_DK / 4);
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < ncg) {
                    v = *(const float4 *)(q + ((size_t)(cb0 + r / G) * H + kvh * G + r % G) * HD + d0 + 4 * k4);
                    float4 f = kcf ? *(const float4 *)(kcf + kvh * HD + d0 + 4 * k4) : make_float4(1.f, 1.f, 1.f, 1.f);
                    v.x *= scale * f.x; v.y *= scale * f.y; v.z *= scale * f.z; v.w *= scale * f.w;
                }
                *(float4 *)&sQ[r][4 * k4] = v;
            }
            for (int i = t; i < FL_PT * (FL_DK / 8); i += blockDim.x) {
                int p = i / (FL_DK / 8), part = i % (FL_DK / 8);
                float o[8];
                if (p < plen) {
                    size_t row = (size_t)(j0 + sub0 + p) * KV + kvh;
                    kq_ld8<BK>(kc + row * RBK, d0 + part * 8, cb, o);
                    float gs = ksc[row * ngk + (ngk == 1 ? 0 : d0 / 32)];
                    #pragma unroll
                    for (int k = 0; k < 8; k++) o[k] *= gs;
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; k++) o[k] = 0.f;
                }
                *(float4 *)&sK[p][part * 8] = make_float4(o[0], o[1], o[2], o[3]);
                *(float4 *)&sK[p][part * 8 + 4] = make_float4(o[4], o[5], o[6], o[7]);
            }
            __syncthreads();
            #pragma unroll
            for (int k4 = 0; k4 < FL_DK / 4; k4++) {
                float4 qa[4], kb[PP];
                #pragma unroll
                for (int i = 0; i < 4; i++) qa[i] = *(const float4 *)&sQ[rg * 4 + i][4 * k4];
                #pragma unroll
                for (int k = 0; k < PP; k++) kb[k] = *(const float4 *)&sK[pg + PGN * k][4 * k4];
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    #pragma unroll
                    for (int k = 0; k < PP; k++)
                        sacc[i][k] += qa[i].x * kb[k].x + qa[i].y * kb[k].y + qa[i].z * kb[k].z + qa[i].w * kb[k].w;
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int k = 0; k < PP; k++) {
                int r = rg * 4 + i, p = pg + PGN * k;
                bool ok = r < ncg && p < plen && j0 + sub0 + p <= pos + r / G;
                sS[r][p] = ok ? sacc[i][k] : -1e30f;
            }
        __syncthreads();
        for (int r = w; r < MR; r += 8) {
            float v0 = sS[r][lane], v1 = sS[r][lane + 32];
            float mo = sM[r];
            float mn = fmaxf(mo, warp_max(fmaxf(v0, v1)));
            float e0 = v0 > -1e29f ? __expf(v0 - mn) : 0.f, e1 = v1 > -1e29f ? __expf(v1 - mn) : 0.f;
            sS[r][lane] = e0; sS[r][lane + 32] = e1;
            float ls = warp_sum(e0 + e1);
            float corr = mo > -1e29f ? __expf(mo - mn) : 0.f;
            if (lane == 0) { sL[r] = sL[r] * corr + ls; sM[r] = mn; sC[r] = corr; }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < RPW; i++) {
            float c = sC[w * RPW + i];
            #pragma unroll
            for (int k = 0; k < 8; k++) acc_o[i][k] *= c;
        }
        if constexpr (!VS && BV < 8) {
            // 4 / 3-bit V: decode each row once per CTA into shared memory (reusing sK, idle in this phase), not once
            // per warp: warp w decodes row c0 + w (the same lane * 8 dims it reads back), so the codebook lookups and
            // the global row loads drop 8x. Values and the per-row FMA order are unchanged (bit-identical output).
            static_assert(FL_PT * (FL_DK + 4) >= 8 * 256, "V row staging reuses sK");
            float *sVd = &sK[0][0];
            // the raw row bits of the next chunk are loaded before this chunk's FMAs (hides the global load latency)
            KQRaw nx = w < plen ? kq_raw8<BV>(vc + ((size_t)(j0 + sub0 + w) * KV + kvh) * RBV, lane * 8) : KQRaw{0u, 0u};
            for (int c0 = 0; c0 < plen; c0 += 8) {
                __syncthreads();                // the previous chunk's readers (or the QK phase's sK readers) are done
                if (c0 + w < plen) {
                    float v[8];
                    kq_dec8<BV>(nx, cb, v);
                    *(float4 *)&sVd[w * 256 + lane * 8] = make_float4(v[0], v[1], v[2], v[3]);
                    *(float4 *)&sVd[w * 256 + lane * 8 + 4] = make_float4(v[4], v[5], v[6], v[7]);
                }
                __syncthreads();
                if (c0 + 8 + w < plen) nx = kq_raw8<BV>(vc + ((size_t)(j0 + sub0 + c0 + 8 + w) * KV + kvh) * RBV, lane * 8);
                int pe = min(8, plen - c0);
                for (int pp = 0; pp < pe; pp++) {
                    float4 a = *(const float4 *)&sVd[pp * 256 + lane * 8], b = *(const float4 *)&sVd[pp * 256 + lane * 8 + 4];
                    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                    float vs = sVs[c0 + pp][vg];
                    #pragma unroll
                    for (int i = 0; i < RPW; i++) {
                        float pr = sS[w * RPW + i][c0 + pp] * vs;
                        #pragma unroll
                        for (int k = 0; k < 8; k++) acc_o[i][k] += pr * v[k];
                    }
                }
            }
        } else if constexpr (!VS) {
            for (int p = 0; p < plen; p++) {
                float v[8];
                kq_ld8<BV>(vc + ((size_t)(j0 + sub0 + p) * KV + kvh) * RBV, lane * 8, cb, v);
                float vs = sVs[p][vg];
                #pragma unroll
                for (int i = 0; i < RPW; i++) {
                    float pr = sS[w * RPW + i][p] * vs;
                    #pragma unroll
                    for (int k = 0; k < 8; k++) acc_o[i][k] += pr * v[k];
                }
            }
        } else {
            static_assert(BV == 8, "V staging: 8-bit rows only");
            constexpr int VP = FL_VB / RBV, U4R = RBV / 16, NU = VP * U4R / 256;   // 16 rows per chunk, one uint4 per thread
            __shared__ __align__(16) uint4 sV[VP * U4R];
            for (int c0 = 0; c0 < plen; c0 += VP) {
                uint4 pre[NU];
                #pragma unroll
                for (int u = 0; u < NU; u++) {
                    int i = t + 256 * u, p = c0 + i / U4R;
                    pre[u] = p < plen ? ((const uint4 *)(vc + ((size_t)(j0 + sub0 + p) * KV + kvh) * RBV))[i % U4R] : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
                #pragma unroll
                for (int u = 0; u < NU; u++) sV[t + 256 * u] = pre[u];
                __syncthreads();
                int pe = min(VP, plen - c0);
                for (int pp = 0; pp < pe; pp++) {
                    float v[8];
                    kq_ld8<BV>((const uint8_t *)&sV[pp * U4R], lane * 8, cb, v);
                    float vs = sVs[c0 + pp][vg];
                    #pragma unroll
                    for (int i = 0; i < RPW; i++) {
                        float pr = sS[w * RPW + i][c0 + pp] * vs;
                        #pragma unroll
                        for (int k = 0; k < 8; k++) acc_o[i][k] += pr * v[k];
                    }
                }
            }
        }
    }
    float vf[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) vf[k] = vcf ? vcf[kvh * HD + lane * 8 + k] : 1.f;
    #pragma unroll
    for (int i = 0; i < RPW; i++) {
        int r = w * RPW + i;
        if (r < ncg) {
            int c = cb0 + r / G, h = kvh * G + r % G;
            size_t o = ((size_t)c * H + h) * NS + s;
            if (lane == 0) pml[o] = make_float2(sM[r], sL[r]);
            float *pa = pacc + o * HD + lane * 8;
            *(float4 *)pa = make_float4(acc_o[i][0] * vf[0], acc_o[i][1] * vf[1], acc_o[i][2] * vf[2], acc_o[i][3] * vf[3]);
            *(float4 *)(pa + 4) = make_float4(acc_o[i][4] * vf[4], acc_o[i][5] * vf[5], acc_o[i][6] * vf[6], acc_o[i][7] * vf[7]);
        }
    }
}
// min CTAs per SM: without it the compiler held fl16 to 64 registers and spilled (nvp.h refuses spilling kernels);
// with 1 it took 91-98 (fl16) / 144-146 (fl64) registers. These keep 3 / 2 CTAs per SM without spills (kernel_audit.py;
// fl64 4-bit spills at 2, so it keeps 1).
// Turing (sm_75, Kaggle T4): the 2-3 CTA/SM register caps make these kernels spill (LDL/STL), which nvt.h refuses;
// min-blocks 1 there. sm_61 keeps its caps, so its code is unchanged.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#define KQ_MB16 1
#define KQ_MB64 1
#endif
#ifndef KQ_MB16
#define KQ_MB16 3
#endif
#ifndef KQ_MB64
#define KQ_MB64 2
#endif
#define ATTN_FLKQ(NAME, BK, BV, MR, VS) \
extern "C" __global__ void __launch_bounds__(256, MR == 16 ? KQ_MB16 : BK == 4 ? 1 : KQ_MB64) NAME(const State *st, const float *q, const uint8_t *kc, const uint8_t *vc, float2 *pml, float *pacc, \
        int H, int KV, int T, int NS, const float *ksc, const float *vsc, const float *kcf, const float *vcf, const float *cb, int ngk, int ngv) \
{ attn_fl_kq<BK, BV, MR, VS>(st, q, kc, vc, pml, pacc, H, KV, T, NS, blockIdx.y, ksc, vsc, kcf, vcf, cb, ngk, ngv); }
ATTN_FLKQ(k_attn_fl16_kq8, 8, 8, 16, 0)  ATTN_FLKQ(k_attn_fl64_kq8, 8, 8, 64, 0)  ATTN_FLKQ(k_attn_fl64v_kq8, 8, 8, 64, 1)
ATTN_FLKQ(k_attn_fl16_kq4, 4, 4, 16, 0)  ATTN_FLKQ(k_attn_fl64_kq4, 4, 4, 64, 0)
ATTN_FLKQ(k_attn_fl16_kq3, 3, 3, 16, 0)  ATTN_FLKQ(k_attn_fl64_kq3, 3, 3, 64, 0)
ATTN_FLKQ(k_attn_fl16_kq84, 8, 4, 16, 0) ATTN_FLKQ(k_attn_fl64_kq84, 8, 4, 64, 0)   // K 8 bits, V 4 / 3 bits
ATTN_FLKQ(k_attn_fl16_kq83, 8, 3, 16, 0) ATTN_FLKQ(k_attn_fl64_kq83, 8, 3, 64, 0)

// = k_attn_combine, plus the inverse V rotation (rv) before the gate. grid (H, T), block 256
extern "C" __global__ void __launch_bounds__(256) k_attn_combine_kq(const State *st, const float2 *pml, const float *pacc,
        const float *qkv, int qkv_stride, float *out, int H, int NS, int rv) {
    __shared__ float buf[256];
    const int HD = 256;
    int h = blockIdx.x, c = blockIdx.y, t = threadIdx.x;
    int n = st->pos + c + 1, ns = (n + ATT_S - 1) / ATT_S;
    const float2 *ml = pml + ((size_t)c * H + h) * NS;
    float M = -1e30f;
    for (int s = 0; s < ns; s++) M = fmaxf(M, ml[s].x);
    float L = 0.f, acc = 0.f;
    for (int s = 0; s < ns; s++) {
        float f = __expf(ml[s].x - M);
        L += ml[s].y * f;
        acc += pacc[(((size_t)c * H + h) * NS + s) * HD + t] * f;
    }
    float a = acc / L;
    if (rv) a = kq_fwht(a, buf, true);
    float gt = qkv[(size_t)c * qkv_stride + h * 2 * HD + HD + t];
    out[(size_t)c * H * HD + h * HD + t] = a / (1.f + __expf(-gt));
}

// log-sum-exp of each column's logits (teacher-forced scoring, kv8.h): grid T, block 1024
extern "C" __global__ void __launch_bounds__(1024) k_lse_cols(const float *logits, int V, float *out) {
    __shared__ float red[32];
    const float *x = logits + (size_t)blockIdx.x * V;
    float m = -3e38f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) m = fmaxf(m, x[i]);
    m = block_max(m, red);
    float s = 0.f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) s += expf(x[i] - m);
    s = block_sum(s, red);
    if (threadIdx.x == 0) out[blockIdx.x] = m + logf(s);
}
