// tune_kernels.cuh - model-specific kernels from the thread "Tune the engine for Bonsai's architecture"
// (2026-12-06). Included at the end of bonsai_kernels.cu. Every kernel here has an older twin that stays
// selectable at run time (bonsai_serve: BONSAI_FUSE_DELTA=0, BONSAI_PF_ATT=1, BONSAI_SV_ATT=1).
//
// 1. Fused causal conv + Gated DeltaNet for decode (k_cdelta_cols). The conv of a
//    DeltaNet layer is a depthwise 4-tap filter, so the channels a DeltaNet head needs (its key head's q
//    and k, its own v: 384 of the CC channels) can be filtered by the head's own CTA straight into shared
//    memory. That removes one launch per DeltaNet layer and the conv output's round trip through global
//    memory. The conv state of the q / k channels is written only by the first CTA of each key head
//    (h < nk: with h % nk == kh that CTA is h == kh), the v channels by their head's CTA, so every state
//    value has exactly one writer. Same expressions as k_conv_cols / k_conv_pf and k_delta_cols /
//    k_delta_pf2, in the same order, so the results are meant to be bit-identical to the separate kernels.
//    Decode only: there a column's new state goes to another ring slot than the one every CTA reads. The
//    prefill pass updates the state in place, where the two CTAs that share a key head would race (one
//    overwriting the q / k state the other has not read yet), and the gain there is ~0.3% of a pass.
//
// 2. Tiled attention for the split-attention layout (k_attn_fl{64,16}[_h]): one CTA per (KV head, ATT_S
//    chunk of positions, group of query rows) like k_attn_split, but all MR = 64 (prefill: 16 columns x
//    4 query heads) or 16 (decode) query rows in one CTA, so K and V of a chunk are read once per pass
//    instead of once per 4-column group, and the dot products are register-tiled (each thread 4 rows x
//    MR/16 positions, operands from shared memory) instead of one warp-shuffle reduction per (row,
//    position). Online softmax over 64-position sub-tiles; writes the same partials (max, sum, acc) as
//    k_attn_split, so k_attn_combine is unchanged. Float sums run in a different order: results agree to
//    rounding, not bit for bit.

// ------------------------------------------------------------------------------------------------
// 1a. decode: conv over T <= 4 columns (state slots [NRING][3][C], column t's state to slot (ring+1+t) %
// NRING) + k_delta_cols. in = the in-projection output (column stride in_stride: conv input at channel 0,
// z at channel CC). grid nvh, block 512.
#define CD_TMAX 4
extern "C" __global__ void __launch_bounds__(512) k_cdelta_cols(const State *st, const float *in, int in_stride, float *cslots,
        const float *cw, int CC, const float *hn, const float *wb, const float *wa, const float *dt_bias, const float *ssm_a,
        float *Sslots, const float *nw, float *out, int D, int nk, int grouped, float eps, int T) {
    __shared__ float cvs[CD_TMAX][384];
    __shared__ float sq[128], sk[128], red[4][128], r32[32], sb[2];
    const int HK = 128;
    int h = blockIdx.x, t = threadIdx.x, nvh = gridDim.x;
    int kh = h % nk, j = t & 127, g = t >> 7;
    int DIN = nvh * HK;
    uint32_t cur = st->ring;
    // conv of this head's 384 channels: t < 128 q of key head kh, < 256 k of kh, < 384 v of head h
    if (t < 384) {
        int ch = t < 128 ? kh * HK + t : t < 256 ? nk * HK + kh * HK + (t - 128) : 2 * nk * HK + h * HK + (t - 256);
        bool writer = t >= 256 || h < nk;
        const float *sp = cslots + (size_t)cur * 3 * CC;
        float4 w = ((const float4 *)cw)[ch];
        float s0 = sp[ch], s1 = sp[CC + ch], s2 = sp[2 * CC + ch];
        for (int c = 0; c < T; c++) {
            float v = in[(size_t)c * in_stride + ch];
            float a = s0 * w.x + s1 * w.y + s2 * w.z + v * w.w;
            cvs[c][t] = a / (1.f + __expf(-a));
            s0 = s1; s1 = s2; s2 = v;
            if (writer) {
                float *dp = cslots + (size_t)((cur + 1 + c) % NRING) * 3 * CC;
                dp[ch] = s0; dp[CC + ch] = s1; dp[2 * CC + ch] = s2;
            }
        }
    }
    __syncthreads();
    size_t slot_sz = (size_t)nvh * HK * HK;
    const float *S0 = Sslots + cur * slot_sz + (size_t)h * HK * HK;
    float sr[32];
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) sr[ii] = S0[(g * 32 + ii) * HK + j];
    for (int c = 0; c < T; c++) {
        const float *hc = hn + (size_t)c * D, *z = in + (size_t)c * in_stride + CC;
        float pb = 0.f, pa = 0.f;
        for (int i = t; i < D; i += blockDim.x) { float v = hc[i]; pb += v * wb[(size_t)h * D + i]; pa += v * wa[(size_t)h * D + i]; }
        pb = block_sum(pb, r32);
        pa = block_sum(pa, r32);
        if (t == 0) {
            float a = pa + dt_bias[h];
            float sp = a > 20.f ? a : log1pf(__expf(a));
            sb[0] = 1.f / (1.f + __expf(-pb)); sb[1] = __expf(sp * ssm_a[h]);
        }
        float qv = 0.f, kv = 0.f;
        if (t < HK) { qv = cvs[c][t]; kv = cvs[c][128 + t]; }
        float qs2 = block_sum(qv * qv, r32);
        float ks2 = block_sum(kv * kv, r32);
        if (t < HK) { sq[t] = qv * rsqrtf(qs2 + eps) * rsqrtf((float)HK); sk[t] = kv * rsqrtf(ks2 + eps); }
        __syncthreads();
        float beta = sb[0], eg = sb[1];
        float part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { sr[ii] *= eg; part += sk[g * 32 + ii] * sr[ii]; }
        red[g][j] = part;
        __syncthreads();
        float vj = cvs[c][256 + j];
        float delta = (vj - (red[0][j] + red[1][j] + red[2][j] + red[3][j])) * beta;
        __syncthreads();
        float *Sd = Sslots + (size_t)((cur + 1 + c) % NRING) * slot_sz + (size_t)h * HK * HK;
        part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { int i = g * 32 + ii; sr[ii] += sk[i] * delta; Sd[i * HK + j] = sr[ii]; part += sq[i] * sr[ii]; }
        red[g][j] = part;
        __syncthreads();
        float o = (t < HK) ? red[0][j] + red[1][j] + red[2][j] + red[3][j] : 0.f;
        float os2 = block_sum(o * o, r32);
        if (t < HK) {
            float zz = z[h * HK + j];
            float r = o * rsqrtf(os2 / HK + eps) * nw[j] * (zz / (1.f + __expf(-zz)));
            int dst = grouped ? kh * (nvh / nk) + h / nk : h;
            out[(size_t)c * DIN + dst * HK + j] = r;
        }
        __syncthreads();   // sq/sk/red/sb are rewritten by the next column
    }
}


// ------------------------------------------------------------------------------------------------
// 2. tiled split attention. Same arguments, grid and outputs as k_attn_split (grid (KV, NS * ngroups),
// ngroups = ceil(T * G / MR), block 256); needs MR % G == 0.
__device__ __forceinline__ void kv_ld8(const float *p, float *o) {
    float4 a = *(const float4 *)p, b = *(const float4 *)(p + 4);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void kv_ld8(const __half *p, float *o) {
    uint4 u = *(const uint4 *)p;
    float2 a = __half22float2(*(const __half2 *)&u.x), b = __half22float2(*(const __half2 *)&u.y);
    float2 c = __half22float2(*(const __half2 *)&u.z), e = __half22float2(*(const __half2 *)&u.w);
    o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y; o[4] = c.x; o[5] = c.y; o[6] = e.x; o[7] = e.y;
}
// K/V row of position j, KV head kh (times HD = element offset). PG = 0: contiguous [pos][KV][HD]. PG = 1 (paged
// K/V, agent mode BONSAI_AGENT_PAGED): 32-position blocks; bt[j / 32] = the block of position j, blk = rows per
// block (all attention layers: the caller's kc / vc already point at this layer's K / V inside block 0)
template <int PG>
__device__ __forceinline__ size_t kv_row(int j, int KV, int kh, const uint32_t *bt, size_t blk) {
    if (PG) return (size_t)bt[j >> 5] * blk + (size_t)((j & 31) * KV + kh);
    return (size_t)j * KV + kh;
}
#define FL_PT 64      // positions per sub-tile
#define FL_DK 32      // head dims per staged slice
// VS = 1 (BONSAI_PF_ATT=3, k_attn_fl64v*): the V rows of a sub-tile go through shared memory in chunks of FL_VP
// positions (coalesced uint4 loads, all of a chunk in flight at once) instead of
// every warp loading each V row from global memory in a dependent loop (8 warps x the same row, one load latency
// per position). Same values, same accumulation order: output bit-identical to VS = 0.
#define FL_VB 4096    // bytes of V staged per chunk: one uint4 per thread (two in flight need 131 registers or spill)
template <typename KT, int MR, int PG = 0, int VS = 0>
__device__ __forceinline__ void attn_fl(const State *st, const float *q, const KT *kc, const KT *vc, float2 *pml, float *pacc,
                                        int H, int KV, int T, int NS, unsigned by, const uint32_t *bt = nullptr, size_t blk = 0) {   // by: blockIdx.y (split s + column group)
    const int HD = 256, RG = MR / 4, PGN = 256 / RG, PP = FL_PT / PGN, RPW = MR / 8;
    __shared__ __align__(16) float sQ[MR][FL_DK + 4];
    __shared__ __align__(16) float sK[FL_PT][FL_DK + 4];
    __shared__ float sS[MR][FL_PT + 1];
    __shared__ float sM[MR], sL[MR], sC[MR];
    int kvh = blockIdx.x, s = by % NS, t = threadIdx.x, w = t >> 5, lane = t & 31;
    int G = H / KV, cpg = MR / G, cb = (by / NS) * cpg;
    if (cb >= T) return;
    int ncg = min(cpg, T - cb) * G;            // query rows in use: row r = local column r / G, head kvh * G + r % G
    int pos = st->pos + cb, j0 = s * ATT_S;   // local column c is at position pos + c
    int nmax = pos + ncg / G;
    if (j0 >= nmax) return;
    int len = min(ATT_S, nmax - j0);
    const float scale = rsqrtf((float)HD);
    for (int r = t; r < MR; r += blockDim.x) { sM[r] = -1e30f; sL[r] = 0.f; sC[r] = 0.f; }
    int rg = t / PGN, pg = t % PGN;
    float acc_o[RPW][8];
    #pragma unroll
    for (int i = 0; i < RPW; i++)
        #pragma unroll
        for (int k = 0; k < 8; k++) acc_o[i][k] = 0.f;
    for (int sub0 = 0; sub0 < len; sub0 += FL_PT) {
        int plen = min(FL_PT, len - sub0);
        float sacc[4][PP];
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int k = 0; k < PP; k++) sacc[i][k] = 0.f;
        for (int d0 = 0; d0 < HD; d0 += FL_DK) {
            __syncthreads();                    // previous slice's / sub-tile's readers are done
            for (int i = t; i < MR * (FL_DK / 4); i += blockDim.x) {
                int r = i / (FL_DK / 4), k4 = i % (FL_DK / 4);
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < ncg) {
                    v = *(const float4 *)(q + ((size_t)(cb + r / G) * H + kvh * G + r % G) * HD + d0 + 4 * k4);
                    v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
                }
                *(float4 *)&sQ[r][4 * k4] = v;
            }
            for (int i = t; i < FL_PT * (FL_DK / 8); i += blockDim.x) {
                int p = i / (FL_DK / 8), part = i % (FL_DK / 8);
                float o[8];
                if (p < plen) kv_ld8(kc + kv_row<PG>(j0 + sub0 + p, KV, kvh, bt, blk) * HD + d0 + part * 8, o);
                else {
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
        for (int r = w; r < MR; r += 8) {      // online softmax, one warp per row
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
        if constexpr (!VS) {
        for (int p = 0; p < plen; p++) {
            float v[8];
            kv_ld8(vc + kv_row<PG>(j0 + sub0 + p, KV, kvh, bt, blk) * HD + lane * 8, v);
            #pragma unroll
            for (int i = 0; i < RPW; i++) {
                float pr = sS[w * RPW + i][p];
                #pragma unroll
                for (int k = 0; k < 8; k++) acc_o[i][k] += pr * v[k];
            }
        }
        } else {
            constexpr int VP = FL_VB / (HD * (int)sizeof(KT)), U4R = HD * (int)sizeof(KT) / 16, NU = VP * U4R / 256;   // half: 16 rows, 2 uint4 per thread
            __shared__ __align__(16) uint4 sV[VP * U4R];
            uint4 pre[NU];
            auto vload = [&](int c0) {         // chunk at sub-tile position c0 -> pre[] (rows past plen: zeros, never read)
                #pragma unroll
                for (int u = 0; u < NU; u++) {
                    int i = t + 256 * u, p = c0 + i / U4R;
                    pre[u] = p < plen ? ((const uint4 *)(vc + kv_row<PG>(j0 + sub0 + p, KV, kvh, bt, blk) * HD))[i % U4R]
                                      : make_uint4(0u, 0u, 0u, 0u);
                }
            };
            for (int c0 = 0; c0 < plen; c0 += VP) {
                vload(c0);                     // all NU loads in flight at once (a register prefetch of the next chunk spills)
                __syncthreads();               // the previous chunk's readers are done
                #pragma unroll
                for (int u = 0; u < NU; u++) sV[t + 256 * u] = pre[u];
                __syncthreads();
                int pe = min(VP, plen - c0);
                for (int pp = 0; pp < pe; pp++) {
                    float v[8];
                    kv_ld8((const KT *)&sV[pp * U4R] + lane * 8, v);
                    #pragma unroll
                    for (int i = 0; i < RPW; i++) {
                        float pr = sS[w * RPW + i][c0 + pp];
                        #pragma unroll
                        for (int k = 0; k < 8; k++) acc_o[i][k] += pr * v[k];
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < RPW; i++) {
        int r = w * RPW + i;
        if (r < ncg) {
            int c = cb + r / G, h = kvh * G + r % G;
            size_t o = ((size_t)c * H + h) * NS + s;
            if (lane == 0) pml[o] = make_float2(sM[r], sL[r]);
            float *pa = pacc + o * HD + lane * 8;
            *(float4 *)pa = make_float4(acc_o[i][0], acc_o[i][1], acc_o[i][2], acc_o[i][3]);
            *(float4 *)(pa + 4) = make_float4(acc_o[i][4], acc_o[i][5], acc_o[i][6], acc_o[i][7]);
        }
    }
}
// sm_75 (Kaggle T4): with plain __launch_bounds__(256) the compiler held fl16 to 64 registers and spilled
// (1 LDL + 1 STL), which nvt.h refuses; min-blocks 1 lets it use 96 (no spills). sm_61 keeps the plain bound
// (63-64 registers, no spills there), so its code is unchanged.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#define FL_LB __launch_bounds__(256, 1)
#else
#define FL_LB __launch_bounds__(256)
#endif
#define ATTN_FL(NAME, KT, MR) \
extern "C" __global__ void FL_LB NAME(const State *st, const float *q, const KT *kc, const KT *vc, float2 *pml, float *pacc, \
                                                      int H, int KV, int T, int NS) \
{ attn_fl<KT, MR>(st, q, kc, vc, pml, pacc, H, KV, T, NS, blockIdx.y); }
ATTN_FL(k_attn_fl64, float, 64) ATTN_FL(k_attn_fl64_h, __half, 64)
ATTN_FL(k_attn_fl16, float, 16) ATTN_FL(k_attn_fl16_h, __half, 16)
#define ATTN_FLV(NAME, KT) \
extern "C" __global__ void FL_LB NAME(const State *st, const float *q, const KT *kc, const KT *vc, float2 *pml, float *pacc, \
                                                      int H, int KV, int T, int NS) \
{ attn_fl<KT, 64, 0, 1>(st, q, kc, vc, pml, pacc, H, KV, T, NS, blockIdx.y); }
ATTN_FLV(k_attn_fl64v, float) ATTN_FLV(k_attn_fl64v_h, __half)   // BONSAI_PF_ATT=3 (V staged in shared memory)
// paged K/V (bt: the sequence's block table, blk: rows per block): the prefill pass of an agent
extern "C" __global__ void FL_LB k_attn_fl64_hp(const State *st, const float *q, const __half *kc, const __half *vc, float2 *pml,
        float *pacc, int H, int KV, int T, int NS, const uint32_t *bt, size_t blk)
{ attn_fl<__half, 64, 1>(st, q, kc, vc, pml, pacc, H, KV, T, NS, blockIdx.y, bt, blk); }
extern "C" __global__ void FL_LB k_attn_fl64v_hp(const State *st, const float *q, const __half *kc, const __half *vc, float2 *pml,
        float *pacc, int H, int KV, int T, int NS, const uint32_t *bt, size_t blk)
{ attn_fl<__half, 64, 1, 1>(st, q, kc, vc, pml, pacc, H, KV, T, NS, blockIdx.y, bt, blk); }

// ------------------------------------------------------------------------------------------------
// 3. decode GEMV register audit (kernel_audit.py): the 3-column k_q2c3_* kernels use 166-168 registers, so
// only 3 CTAs = 12 warps fit an SM (19% occupancy). Capping registers with __launch_bounds__(128, 4 / 6 / 8)
// (128 / 80 / 64 registers) made the compiler SPILL (16 / 193 / 275 LDL+STL per kernel), and spilling kernels
// fault on this driver path (laptop 2026-12-06: Xid 13 + MMU fault at 0x0; nvp.h now refuses them at launch).
// A spill per block iteration would also cost more than the occupancy gains, so those families were removed;
// raising occupancy needs a restructured kernel (fewer accumulators live), not a register cap.


// ------------------------------------------------------------------------------------------------
// 4. decode mat-vec restructure, bench-only (q2_bench): half a Q2_0 block (32 weights = one uint2 of codes,
// one int4 pair of activations, one float2 of activation scales) per lane per step instead of a whole block,
// so each step keeps half as many weight / activation registers live (the 3-column k_q2c3_* kernels use 166).
// Same products and the same per-32 scale arithmetic, but the per-lane partial sums group the halves
// differently, so the result is NOT bit-identical to k_q2c3_*: only for measuring whether fewer live
// registers (more CTAs per SM) buys bandwidth. Not wired into the engine.
template <int R, int NC, int MODE = 0>   // MODE 0: y = Wx, 1: y += Wx
__device__ __forceinline__ void gemv_q2_cols_hb(const uint4 *qs, const __half *d, const int8_t *xq8, const float2 *xf,
                                                float *y, int rows, int K) {
    int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    int lane = threadIdx.x & 31;
    if (row0 >= rows) return;
    int nb = K / 64, nh = K / 32;
    const uint2 *q2 = (const uint2 *)qs;
    float acc[NC][R];
    #pragma unroll
    for (int c = 0; c < NC; c++)
        #pragma unroll
        for (int r = 0; r < R; r++) acc[c][r] = 0.f;
    for (int h = lane; h < nh; h += 32) {
        uint2 w[R]; float dw[R];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            int row = min(row0 + r, rows - 1);
            w[r] = __ldg(q2 + (size_t)row * nh + h);
            dw[r] = __half2float(__ldg(d + (size_t)row * nb + (h >> 1)));
        }
        #pragma unroll
        for (int c = 0; c < NC; c++) {
            const int4 *xq = (const int4 *)(xq8 + (size_t)c * K);
            int4 x0 = xq[h * 2], x1 = xq[h * 2 + 1];
            float2 f = xf[(size_t)c * nh + h];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                int s = dot16(w[r].y, x1, dot16(w[r].x, x0, 0));
                acc[c][r] += dw[r] * (f.x * (float)s - f.y);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < NC; c++)
        #pragma unroll
        for (int r = 0; r < R; r++) {
            float a = warp_sum(acc[c][r]);
            if (lane == 0 && row0 + r < rows) {
                if (MODE == 0) y[(size_t)c * rows + row0 + r] = a;
                else y[(size_t)c * rows + row0 + r] += a;
            }
        }
}
extern "C" __global__ void __launch_bounds__(128) k_q2c3_set_hb(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf,
                                                                float *y, int rows, int K)
{ gemv_q2_cols_hb<4, 3>(qs, d, xq, xf, y, rows, K); }
extern "C" __global__ void __launch_bounds__(128) k_q2c3_set_hb2(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf,
                                                                 float *y, int rows, int K)
{ gemv_q2_cols_hb<2, 3>(qs, d, xq, xf, y, rows, K); }
// engine twins of k_q2c{NC}_{set,add} for the trunk (bonsai_serve BONSAI_SV_GEMV=hb, off by default; the head's
// arg/argm kernels stay k_q2c*: hb was 1-3% slower there)
#define GEMV_HB(NAME, NC, MODE) \
extern "C" __global__ void __launch_bounds__(128) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, \
                                                      float *y, int rows, int K) \
{ gemv_q2_cols_hb<4, NC, MODE>(qs, d, xq, xf, y, rows, K); }
GEMV_HB(k_q2c1_set_hb, 1, 0) GEMV_HB(k_q2c1_add_hb, 1, 1) GEMV_HB(k_q2c2_set_hb, 2, 0) GEMV_HB(k_q2c2_add_hb, 2, 1)
GEMV_HB(k_q2c3_add_hb, 3, 1) GEMV_HB(k_q2c4_set_hb, 4, 0) GEMV_HB(k_q2c4_add_hb, 4, 1)

// ------------------------------------------------------------------------------------------------
// 5. MTP tail: the draft head only for the column that will be accepted (bonsai_serve BONSAI_MTP_PICK).
// The accept count k is already fixed when the tail runs (amax from the trunk head, vtok from the last
// pass), and only column k-1's draft is used (k_sv_accept: d1 = bestm[k-1]). k_pick_q computes k with
// k_sv_accept's rule and copies column k-1 of the head's int8 input (xq, xf) to column 0 in place, so the
// draft head runs with 1 column instead of T; k_sv_accept(nd = 2) then reads the draft from bestm[0].
extern "C" __global__ void __launch_bounds__(256) k_pick_q(const State *st, int8_t *xq, float2 *xf, int n, int T) {
    uint32_t pos = st->pos, np = st->n_prompt;
    int k = 1;
    while (k < T && (pos + k < np || st->vtok[k] == st->amax[k - 1])) k++;
    if (k == 1) return;
    int c = k - 1;
    for (int i = threadIdx.x; i < n / 16; i += blockDim.x) ((int4 *)xq)[i] = ((const int4 *)(xq + (size_t)c * n))[i];
    for (int i = threadIdx.x; i < n / 32; i += blockDim.x) xf[i] = xf[(size_t)c * (n / 32) + i];
}

// ------------------------------------------------------------------------------------------------
// 6. (removed) Q8_0 MTP mat-vecs with 4 / 8 rows per warp: bit-identical but no end-to-end gain (run 7: 1.002x /
// 0.999x decode; 1-column calls 2-10% slower, 3-column 3-7% faster), so dropped per the keep-only-gains rule.

// ------------------------------------------------------------------------------------------------
// 7. MTP layer at 4 bits (bonsai_serve BONSAI_MTP_Q4, default 1 since run 7; 0 = Q8_0). The loader requantizes the Q8_0 MTP
// weights to Q4_0 (llama.cpp's rule: d = signed max / -8, q = round(w / d) + 8 in 0..15). The output is
// unchanged by construction (the trunk verifies every draft greedily); only the drafts, and so the
// acceptance rate, can change. Layout per 32-block: one int4 (16 bytes): byte 4k+j holds element 4k+j in its
// low nibble and element 16+4k+j in its high nibble, so (w & 0x0f0f0f0f) pairs with activation int k and
// (w >> 4 & 0x0f0f0f0f) with int 4+k; d [rows][K/32] fp16. Activations as the Q8_0 path (k_q8prep_cols).
// sum((q + 8) x) - 8 sum(x) is exact in int32. R rows per warp (4: half the weight bytes, so activations
// matter more).
template <int R, int NC, int MODE>
__device__ __forceinline__ void gemv_q4_cols(const int4 *qs, const __half *d, const int8_t *xq8, const float *xs,
                                             float *y, int rows, int K) {
    int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    int lane = threadIdx.x & 31;
    if (row0 >= rows) return;
    int nb = K / 32;
    float acc[NC][R];
    #pragma unroll
    for (int c = 0; c < NC; c++)
        #pragma unroll
        for (int r = 0; r < R; r++) acc[c][r] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int4 w[R]; float dw[R];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            int row = min(row0 + r, rows - 1);
            w[r] = __ldg(qs + (size_t)row * nb + b);
            dw[r] = __half2float(__ldg(d + (size_t)row * nb + b));
        }
        #pragma unroll
        for (int c = 0; c < NC; c++) {
            const int4 *xq = (const int4 *)(xq8 + (size_t)c * K);
            int4 x0 = xq[b * 2], x1 = xq[b * 2 + 1];
            float dx = xs[(size_t)c * nb + b];
            int sx = __dp4a(x0.x, 0x01010101, 0); sx = __dp4a(x0.y, 0x01010101, sx); sx = __dp4a(x0.z, 0x01010101, sx); sx = __dp4a(x0.w, 0x01010101, sx);
            sx = __dp4a(x1.x, 0x01010101, sx); sx = __dp4a(x1.y, 0x01010101, sx); sx = __dp4a(x1.z, 0x01010101, sx); sx = __dp4a(x1.w, 0x01010101, sx);
            #pragma unroll
            for (int r = 0; r < R; r++) {
                const int m = 0x0f0f0f0f;
                int s = -8 * sx;
                s = __dp4a(w[r].x & m, x0.x, s); s = __dp4a(w[r].y & m, x0.y, s); s = __dp4a(w[r].z & m, x0.z, s); s = __dp4a(w[r].w & m, x0.w, s);
                s = __dp4a((w[r].x >> 4) & m, x1.x, s); s = __dp4a((w[r].y >> 4) & m, x1.y, s);
                s = __dp4a((w[r].z >> 4) & m, x1.z, s); s = __dp4a((w[r].w >> 4) & m, x1.w, s);
                acc[c][r] += dw[r] * dx * (float)s;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < NC; c++)
        #pragma unroll
        for (int r = 0; r < R; r++) {
            float a = warp_sum(acc[c][r]);
            if (lane == 0 && row0 + r < rows) {
                if (MODE == 0) y[(size_t)c * rows + row0 + r] = a;
                else y[(size_t)c * rows + row0 + r] += a;
            }
        }
}
#define GEMV_Q4C(NAME, NC, MODE) \
extern "C" __global__ void __launch_bounds__(128) NAME(const int4 *qs, const __half *d, const int8_t *xq, const float *xs, float *y, int rows, int K) \
{ gemv_q4_cols<4, NC, MODE>(qs, d, xq, xs, y, rows, K); }
GEMV_Q4C(k_q4c1_set, 1, 0) GEMV_Q4C(k_q4c1_add, 1, 1) GEMV_Q4C(k_q4c2_set, 2, 0) GEMV_Q4C(k_q4c2_add, 2, 1)
GEMV_Q4C(k_q4c3_set, 3, 0) GEMV_Q4C(k_q4c3_add, 3, 1) GEMV_Q4C(k_q4c4_set, 4, 0)

// ------------------------------------------------------------------------------------------------
// 8. Prep chained into the mat-vec (bonsai_serve BONSAI_PREP_CHAIN=1, off by default). The decode trunk's
// prep (RMSNorm / swiglu + signs + 4096-point Hadamard + int8, k_prep_cols3) needs the whole vector per
// output, so it cannot run inside a 16-row mat-vec CTA without redoing the transform in every CTA. Instead
// the pair is launched back to back without a WAIT_FOR_IDLE: k_prep_cols3_sig publishes a per-CTA flag, and
// the k_q2c*_w mat-vec's CTAs, already resident, prefetch their weights into L2 and wait on the flags. The
// prep's work and the launch gap overlap the weight fetch; both kernels compute exactly as before.
// Run 8 (activations via ld.global.cg): 0.75x decode; fixed to plain (L1) loads. l2pf 0 skips the prefetch.
#define GEMV_Q2CW(NAME, NC, MODE) \
extern "C" __global__ void __launch_bounds__(128) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K, \
                                                      const unsigned *epoch, const unsigned *wf, int nw, int l2pf) \
{ gemv_q2_cols<4, NC, MODE, false, 0, true>(qs, d, xq, xf, y, rows, K, 0, 0, epoch, wf, nw, l2pf); }
GEMV_Q2CW(k_q2c1_set_w, 1, 0) GEMV_Q2CW(k_q2c1_add_w, 1, 1) GEMV_Q2CW(k_q2c2_set_w, 2, 0) GEMV_Q2CW(k_q2c2_add_w, 2, 1)
GEMV_Q2CW(k_q2c3_set_w, 3, 0) GEMV_Q2CW(k_q2c3_add_w, 3, 1) GEMV_Q2CW(k_q2c4_set_w, 4, 0) GEMV_Q2CW(k_q2c4_add_w, 4, 1)
