// prefill_kernels.cuh - batched prefill for the one-token engine (hetero thread, after the PR #23
// review): the prompt runs through the layers TT tokens per pass with a Q2_0 dp4a GEMM, and the
// pass writes straight into the one-token path's conv state, DeltaNet state and KV cache, so decode
// continues from it unchanged. Included at the end of bonsai_kernels.cu.

// ---- Q2_0 GEMM: y[c][row] (+)= W[row,:] . x_c for c < nc <= TT -------------------------------
// CTA = 64 rows x all columns, 8 warps split K. Lane owns 2 rows and reads 2 consecutive 64-blocks
// (32 bytes = one full sector) of each per step, decodes each 32-weight half once into 8 dp4a
// operands per row, and reuses them for every column. Activations (permuted int8 + {d, d*sum}, column
// c at xq + c*K / xf + c*K/32, as k_prep_cols2 writes them) are warp-uniform loads through L1.
// Partials meet in shared memory (float atomics), then one write per output.
// Needs K % 128 == 0. grid = ceil(rows / 64), block 256.
#define GEMM_ROWS 64
// v2 (after the first laptop run: v1 loaded activations straight from global memory, one uniform load
// per column per 32 weights, and ran at 4-27 GB/s, i.e. no better per column than the GEMV: the warps
// sat on load latency). Now the CTA stages a 1024-weight chunk of all columns' activations in shared
// memory (TT=16: 16 KB + 4 KB of scales), the 8 warps take 128 weights each of that chunk, and every
// column's operands are broadcast shared-memory reads. Weights of the next chunk are loaded before
// computing the current one. The partials of the 8 warps reuse the same shared buffer for the sum.
// v3 (2026-12-06 laptop profile: the GEMMs are 70% of a 16-token pass at 25-54 GB/s, and removing I2F
// changed little, so the loop is not issue bound): WR row groups per CTA. The 8 warps are WR groups of
// KW = 8 / WR K-warps; each group owns 32 R rows, so the staged activation chunk feeds 32 R WR rows
// instead of 32 R (activation bytes staged per weight byte: 1/WR). WR = 1 is v2.
// C64 (BONSAI_PF_SCALE >= 64, lossy, tune thread 2026-12-07): the activations were quantized with one scale per 64
// (or coarser; k_prep_cols3c), so a 64-weight block (one weight scale) needs one int sum: 16 dp4a in one chain, one
// FADD, two FMAs and one float4 scale load per column, instead of twice that per 32. Same xf layout (per 32 entries,
// the pair shares d), so the per-32 kernels stay correct on coarse input.
// SKIPZ (Track A verify-width test, 2026-12-12): stage only the nc live columns instead of zero-filling all TT (the
// compute loop never reads columns >= nc), same arithmetic. Default false: existing kernels unchanged.
template <int TT, int MODE, int R, int WR, bool C64 = false, bool SKIPZ = false>   // MODE 0: y = Wx, 1: y += Wx; R rows per lane; CTA = 32 R WR rows
__device__ __forceinline__ void gemm_q2(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf,
                                        float *y, int rows, int K, int nc) {
    const int NW = 8, CH = 1024, KW = NW / WR, GR = 32 * R * WR;   // block = 256 threads; chunk = 8 x 128 weights
    // RC: columns per round of the final cross-warp sum (TT 32, tune thread: the sum goes in two rounds so the
    // buffer stays at 40 KB); smem = max(staging CH*TT bytes + CH/32*TT float2, partials of one round)
    const int RC = TT > 16 ? 16 : TT, SM_STAGE = CH * TT / 4 + (CH / 32) * TT * 2, SM_RED = NW * R * RC * 32;
    __shared__ __align__(16) float smem[SM_STAGE > SM_RED ? SM_STAGE : SM_RED];   // TT 16: 32 KB
    int4 *sx = (int4 *)smem;                                 // [TT][CH / 16]
    float2 *sf = (float2 *)(smem + CH * TT / 4);             // [TT][CH / 32]
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wr = warp / KW, kw = warp % KW;
    int nb = K >> 6;
    int rbase = blockIdx.x * GR + wr * 32 * R + lane * R;
    int rowc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) rowc[r] = min(rbase + r, rows - 1);   // clamp; results of clamped rows are dropped
    float acc[R][TT];
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int c = 0; c < TT; c++) acc[r][c] = 0.f;
    uint4 wn[R][2]; __half2 dn[R];
    // a warp's 128-weight steps: in chunk q (q * 8 steps), steps q * 8 + kw + KW * s for s < WR
    int pp = kw;
    #define GEMM_LOADW(P) do { _Pragma("unroll") for (int r = 0; r < R; r++) { if ((P) * 2 < nb) { \
        const uint4 *wp = qs + (size_t)rowc[r] * nb + 2 * (P); wn[r][0] = __ldg(wp); wn[r][1] = __ldg(wp + 1); \
        dn[r] = __ldg((const __half2 *)(d + (size_t)rowc[r] * nb + 2 * (P))); } } } while (0)
    GEMM_LOADW(pp);
    for (int k0 = 0; k0 < K; k0 += CH) {
        int kc = min(CH, K - k0);
        __syncthreads();                                     // previous chunk's readers are done
        for (int i = threadIdx.x; i < (SKIPZ ? nc : TT) * (CH / 16); i += blockDim.x) {
            int c = i / (CH / 16), j = i % (CH / 16);
            sx[i] = (c < nc && j * 16 < kc) ? __ldg((const int4 *)(xq + (size_t)c * K + k0) + j) : make_int4(0, 0, 0, 0);
        }
        for (int i = threadIdx.x; i < (SKIPZ ? nc : TT) * (CH / 32); i += blockDim.x) {
            int c = i / (CH / 32), j = i % (CH / 32);
            sf[i] = (c < nc && j * 32 < kc) ? __ldg(xf + (size_t)c * (K >> 5) + (k0 >> 5) + j) : make_float2(0.f, 0.f);
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < WR; s++) {
            bool active = pp * 2 < nb;
            uint4 w[R][2]; float dw[R][2];
            #pragma unroll
            for (int r = 0; r < R; r++) { w[r][0] = wn[r][0]; w[r][1] = wn[r][1]; dw[r][0] = __low2float(dn[r]); dw[r][1] = __high2float(dn[r]); }
            int pnext = (s + 1 < WR) ? pp + KW : pp - KW * (WR - 1) + CH / 128;   // next step of this warp
            int kl = pp * 128 - k0;                          // offset inside the chunk
            GEMM_LOADW(pnext);
            if (C64 && active) {
                #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    int m[R][16];
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        uint32_t a0 = w[r][hh].x, b0 = w[r][hh].y, a1 = w[r][hh].z, b1 = w[r][hh].w;
                        #pragma unroll
                        for (int s2 = 0; s2 < 4; s2++) {
                            m[r][s2] = (int)((a0 >> (2 * s2)) & 0x03030303u); m[r][4 + s2] = (int)((b0 >> (2 * s2)) & 0x03030303u);
                            m[r][8 + s2] = (int)((a1 >> (2 * s2)) & 0x03030303u); m[r][12 + s2] = (int)((b1 >> (2 * s2)) & 0x03030303u);
                        }
                    }
                    int q16 = (kl + hh * 64) >> 4, q32 = (kl + hh * 64) >> 5;
                    #pragma unroll
                    for (int c = 0; c < TT; c++) {
                        if (c < nc) {
                            int4 x0 = sx[c * (CH / 16) + q16], x1 = sx[c * (CH / 16) + q16 + 1], x2 = sx[c * (CH / 16) + q16 + 2], x3 = sx[c * (CH / 16) + q16 + 3];
                            float4 f = *(const float4 *)&sf[c * (CH / 32) + q32];
                            float fy = f.y + f.w;
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                int sm = __dp4a(m[r][0], x0.x, 0x4B400000);
                                sm = __dp4a(m[r][1], x0.y, sm); sm = __dp4a(m[r][2], x0.z, sm); sm = __dp4a(m[r][3], x0.w, sm);
                                sm = __dp4a(m[r][4], x1.x, sm); sm = __dp4a(m[r][5], x1.y, sm); sm = __dp4a(m[r][6], x1.z, sm); sm = __dp4a(m[r][7], x1.w, sm);
                                sm = __dp4a(m[r][8], x2.x, sm); sm = __dp4a(m[r][9], x2.y, sm); sm = __dp4a(m[r][10], x2.z, sm); sm = __dp4a(m[r][11], x2.w, sm);
                                sm = __dp4a(m[r][12], x3.x, sm); sm = __dp4a(m[r][13], x3.y, sm); sm = __dp4a(m[r][14], x3.z, sm); sm = __dp4a(m[r][15], x3.w, sm);
                                float fs = __fadd_rn(__int_as_float(sm), -12582912.0f);   // |sum| <= 64 * 3 * 128 < 2^22
                                acc[r][c] = fmaf(dw[r][hh], fmaf(f.x, fs, -fy), acc[r][c]);
                            }
                        }
                    }
                }
            } else if (active) {
                #pragma unroll
                for (int h = 0; h < 4; h++) {
                    int m[R][8];
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        uint32_t a = (h & 1) ? w[r][h >> 1].z : w[r][h >> 1].x, b = (h & 1) ? w[r][h >> 1].w : w[r][h >> 1].y;
                        #pragma unroll
                        for (int s2 = 0; s2 < 4; s2++) { m[r][s2] = (int)((a >> (2 * s2)) & 0x03030303u); m[r][4 + s2] = (int)((b >> (2 * s2)) & 0x03030303u); }
                    }
                    int q16 = (kl + h * 32) >> 4, q32 = (kl + h * 32) >> 5;
                    #pragma unroll
                    for (int c = 0; c < TT; c++) {
                        if (c < nc) {
                            int4 x0 = sx[c * (CH / 16) + q16], x1 = sx[c * (CH / 16) + q16 + 1];
                            float2 f = sf[c * (CH / 32) + q32];
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                // the dp4a chain starts at the bits of 1.5 * 2^23, so the int sum lands in the mantissa
                                // (|sm| <= 32 * 3 * 128 < 2^22) and one exact FADD gives (float)sm: I2F is quarter rate
                                int sm = __dp4a(m[r][0], x0.x, 0x4B400000);
                                sm = __dp4a(m[r][1], x0.y, sm); sm = __dp4a(m[r][2], x0.z, sm); sm = __dp4a(m[r][3], x0.w, sm);
                                sm = __dp4a(m[r][4], x1.x, sm); sm = __dp4a(m[r][5], x1.y, sm); sm = __dp4a(m[r][6], x1.z, sm); sm = __dp4a(m[r][7], x1.w, sm);
                                float fs = __fadd_rn(__int_as_float(sm), -12582912.0f);
                                acc[r][c] = fmaf(dw[r][h >> 1], fmaf(f.x, fs, -f.y), acc[r][c]);
                            }
                        }
                    }
                }
            }
            pp = pnext;
        }
    }
    #undef GEMM_LOADW
    float (*red)[R * RC][32] = (float (*)[R * RC][32])smem;
    #pragma unroll
    for (int c0 = 0; c0 < TT; c0 += RC) {
    __syncthreads();                                         // staging buffer (or the previous round) becomes the partial-sum buffer
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int c = 0; c < RC; c++)
            red[warp][r * RC + c][lane] = acc[r][c0 + c];
    __syncthreads();
    for (int i = threadIdx.x; i < WR * R * RC * 32; i += blockDim.x) {
        int ln = i & 31, rest = i >> 5, rc = rest % (R * RC), g = rest / (R * RC), r = rc / RC, c = c0 + rc % RC;
        int row = blockIdx.x * GR + g * 32 * R + ln * R + r;
        if (row < rows && c < nc) {
            float v = 0.f;
            #pragma unroll
            for (int w2 = 0; w2 < KW; w2++) v += red[g * KW + w2][rc][ln];
            if (MODE == 0) y[(size_t)c * rows + row] = v;
            else y[(size_t)c * rows + row] += v;
        }
    }
    }
}
#define GEMM_Q2(NAME, TT, MODE, R, WR) \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_q2<TT, MODE, R, WR>(qs, d, xq, xf, y, rows, K, nc); }
// grid = ceil(rows / (32 R WR)): g* = R 2 (64 rows per CTA), g*r4 = R 4 (128), g16w2 = R 2 WR 2 (128),
// g16w4 = R 2 WR 4 (256)
GEMM_Q2(k_q2g16_set, 16, 0, 2, 1) GEMM_Q2(k_q2g16_add, 16, 1, 2, 1)
GEMM_Q2(k_q2g8_set, 8, 0, 2, 1)   GEMM_Q2(k_q2g8_add, 8, 1, 2, 1)
GEMM_Q2(k_q2g8r4_set, 8, 0, 4, 1) GEMM_Q2(k_q2g8r4_add, 8, 1, 4, 1)
GEMM_Q2(k_q2g16w2_set, 16, 0, 2, 2) GEMM_Q2(k_q2g16w2_add, 16, 1, 2, 2)
GEMM_Q2(k_q2g16w4_set, 16, 0, 2, 4) GEMM_Q2(k_q2g16w4_add, 16, 1, 2, 4)
// tune thread, prefill GEMM sweep (kernel-only in q2_bench first): occupancy (launch bounds), activation
// reuse (R rows per lane), weight reuse (TT columns per weight read)
#define GEMM_Q2V(NAME, TT, MODE, R, WR, MB) \
extern "C" __global__ void __launch_bounds__(256, MB) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_q2<TT, MODE, R, WR>(qs, d, xq, xf, y, rows, K, nc); }
// (k_q2g16w4_set_lb3, 3 CTAs = <= 85 registers, spilled 74 LDL/STL: removed, spilling kernels fault on this path)
GEMM_Q2V(k_q2g16w8r1_set, 16, 0, 1, 8, 1)      // R 1, no K split (256 rows per CTA)
GEMM_Q2V(k_q2g32w4_set, 32, 0, 2, 4, 1)        // 32 columns per weight read (256 rows per CTA)
GEMM_Q2V(k_q2g32w8r1_set, 32, 0, 1, 8, 1)      // 32 columns, R 1, no K split
#define GEMM_Q2C(NAME, MODE) \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_q2<16, MODE, 2, 4, true>(qs, d, xq, xf, y, rows, K, nc); }
GEMM_Q2C(k_q2g16w4c_set, 0) GEMM_Q2C(k_q2g16w4c_add, 1)   // per-64 activation scales (lossy toggle BONSAI_PF_SCALE)
#ifdef Q2_VERIFY_WIDTH_TEST
// Track A verify-width test (2026-12-12, TEST cubin q2width_test.cubin only; the served cubin does not contain these):
// narrower column tiles of the k_q2g16w4 arithmetic (same R 2 / WR 4, so every column's sum is bit-identical to
// k_q2g16w4 at the same nc), with and without zero-fill skipping, and higher occupancy targets. Question: how much of
// the 24 ms fixed cost of a 2-8 column verify pass is the 16-wide tile (registers, staging, occupancy).
#define GEMM_Q2S(NAME, TT, R, WR, MB, SK) \
extern "C" __global__ void __launch_bounds__(256, MB) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_q2<TT, 0, R, WR, false, SK>(qs, d, xq, xf, y, rows, K, nc); }
GEMM_Q2S(k_q2g16w4s_set, 16, 2, 4, 1, true)
GEMM_Q2S(k_q2g8w4_set, 8, 2, 4, 1, false)     GEMM_Q2S(k_q2g8w4s_set, 8, 2, 4, 1, true)
GEMM_Q2S(k_q2g8w4s_set_mb2, 8, 2, 4, 2, true)
GEMM_Q2S(k_q2g4w4_set, 4, 2, 4, 1, false)     GEMM_Q2S(k_q2g4w4s_set, 4, 2, 4, 1, true)
GEMM_Q2S(k_q2g4w4s_set_mb2, 4, 2, 4, 2, true) GEMM_Q2S(k_q2g4w4s_set_mb3, 4, 2, 4, 3, true)
GEMM_Q2S(k_q2g6w4s_set, 6, 2, 4, 1, true)
GEMM_Q2S(k_q2g6w4s_set_mb3, 6, 2, 4, 3, true)   // (g8 mb3 and g4 mb4 spill: left out)
// verify-pass wiring (BONSAI_LV_NARROW=1, lv_bench.h): add mode and the per-64 (C64) arithmetic of k_q2g16w4c, so a
// narrow verify pass is bit-identical to the 16-column one with the engine's prompt scales (per 64 by default)
#define GEMM_Q2N(NAME, TT, MODE, C64) \
extern "C" __global__ void __launch_bounds__(256, 2) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_q2<TT, MODE, 2, 4, C64, true>(qs, d, xq, xf, y, rows, K, nc); }
GEMM_Q2N(k_q2g4w4s_add, 4, 1, false)  GEMM_Q2N(k_q2g4w4sc_set, 4, 0, true)  GEMM_Q2N(k_q2g4w4sc_add, 4, 1, true)
GEMM_Q2N(k_q2g6w4s_add, 6, 1, false)  GEMM_Q2N(k_q2g6w4sc_set, 6, 0, true)  GEMM_Q2N(k_q2g6w4sc_add, 6, 1, true)
GEMM_Q2N(k_q2g8w4s_add, 8, 1, false)  GEMM_Q2N(k_q2g8w4sc_set, 8, 0, true)  GEMM_Q2N(k_q2g8w4sc_add, 8, 1, true)
#endif
// (removed 2026-12-07, tune thread) bit-identical variants of k_q2g16w4 keeping its K split and step order:
// split dp4a chain 0.986-1.000x, R 1 (63 regs, 4 CTAs/SM) 0.89-0.97x, both 0.85-0.91x per kernel; TTFT 0.99x /
// 0.89x / 0.86x. More occupancy and more ILP both lose: the loop is issue-bound (TUNE_RESULTS.md).

// ---- prompt plumbing -------------------------------------------------------------------------
// toks[c] = prompt[pos + c] for c < T (feeds k_embed_cols)
extern "C" __global__ void k_pf_tokens(const State *st, uint32_t *toks, int T) {
    int c = threadIdx.x;
    if (c < T) toks[c] = st->prompt[st->pos + c];
}
// after a pass of T prompt tokens: the one-token path continues at pos + T
extern "C" __global__ void k_pf_advance(State *st, int T) {
    if (threadIdx.x) return;
    uint32_t pos = st->pos + T;
    st->pos = pos; st->token = st->prompt[pos]; st->best = 0;
}

// causal conv over T columns, state [3][C] read once and written once. st == 0: stc is the state;
// else the state is slot st->ring of a ring (stc + ring * slot_stride floats), updated in place.
extern "C" __global__ void __launch_bounds__(256) k_conv_pf(const State *st, unsigned long long slot_stride, const float *in,
        int in_stride, float *stc, const float *cw, float *out, int C, int T) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    if (st) stc += (size_t)st->ring * slot_stride;
    float4 w = ((const float4 *)cw)[ch];
    float s0 = stc[ch], s1 = stc[C + ch], s2 = stc[2 * C + ch];
    for (int t = 0; t < T; t++) {
        float v = in[(size_t)t * in_stride + ch];
        float a = s0 * w.x + s1 * w.y + s2 * w.z + v * w.w;
        out[(size_t)t * C + ch] = a / (1.f + __expf(-a));
        s0 = s1; s1 = s2; s2 = v;
    }
    stc[ch] = s0; stc[C + ch] = s1; stc[2 * C + ch] = s2;
}

// DeltaNet over T columns (k_delta_cols' math, same order of operations per column), on the state
// S [nvh][128][128]: read once, kept in registers, written once at the end. st != 0: S is slot
// st->ring of a ring (S + ring * slot_stride floats), updated in place.
extern "C" __global__ void __launch_bounds__(512) k_delta_pf(const State *st, unsigned long long slot_stride, const float *conv, int CC, const float *hn,
        const float *wb, const float *wa, const float *dt_bias, const float *ssm_a, float *S, const float *zbase,
        int z_stride, const float *nw, float *out, int D, int nk, int grouped, float eps, int T) {
    __shared__ float sq[128], sk[128], red[4][128], r32[32], sb[2];
    const int HK = 128;
    int h = blockIdx.x, t = threadIdx.x, nvh = gridDim.x;
    int kh = h % nk, j = t & 127, g = t >> 7;
    int DIN = nvh * HK;
    if (st) S += (size_t)st->ring * slot_stride;
    float *Sh = S + (size_t)h * HK * HK;
    float sr[32];
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) sr[ii] = Sh[(g * 32 + ii) * HK + j];
    for (int c = 0; c < T; c++) {
        const float *cv = conv + (size_t)c * CC, *hc = hn + (size_t)c * D, *z = zbase + (size_t)c * z_stride;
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
        if (t < HK) { qv = cv[kh * HK + t]; kv = cv[nk * HK + kh * HK + t]; }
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
        float vj = cv[2 * nk * HK + h * HK + j];
        float delta = (vj - (red[0][j] + red[1][j] + red[2][j] + red[3][j])) * beta;
        __syncthreads();
        part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { int i = g * 32 + ii; sr[ii] += sk[i] * delta; part += sq[i] * sr[ii]; }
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
        __syncthreads();
    }
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) Sh[(g * 32 + ii) * HK + j] = sr[ii];
}

// v2 of k_delta_pf (2026-12-06 profile: 425 us per layer for 16 tokens, 14% of a pass, ~12 block-wide
// syncs per token). Everything that does not depend on the state is computed for all T <= 16 tokens up
// front, one warp per token (beta / decay dots over D, q / k L2 norms); the sequential token loop then
// has 3 syncs per token. Same signature and launch (grid NVH, block 512) as k_delta_pf.
extern "C" __global__ void __launch_bounds__(512) k_delta_pf2(const State *st, unsigned long long slot_stride, const float *conv, int CC, const float *hn,
        const float *wb, const float *wa, const float *dt_bias, const float *ssm_a, float *S, const float *zbase,
        int z_stride, const float *nw, float *out, int D, int nk, int grouped, float eps, int T) {
    __shared__ float sq[16][128], sk[16][128], redA[4][128], redB[4][128], o4[4], sbeta[16], seg[16];
    const int HK = 128;
    int h = blockIdx.x, t = threadIdx.x, nvh = gridDim.x;
    int kh = h % nk, j = t & 127, g = t >> 7, lane = t & 31, warp = t >> 5;
    int DIN = nvh * HK;
    if (st) S += (size_t)st->ring * slot_stride;
    float *Sh = S + (size_t)h * HK * HK;
    float sr[32];
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) sr[ii] = Sh[(g * 32 + ii) * HK + j];
    for (int c = warp; c < T && c < 16; c += 16) {
        const float *cv = conv + (size_t)c * CC, *hc = hn + (size_t)c * D;
        float pb = 0.f, pa = 0.f;
        for (int i = lane; i < D; i += 32) { float v = hc[i]; pb += v * wb[(size_t)h * D + i]; pa += v * wa[(size_t)h * D + i]; }
        pb = warp_sum(pb); pa = warp_sum(pa);
        float qv[4], kv[4], qs2 = 0.f, ks2 = 0.f;
        #pragma unroll
        for (int u = 0; u < 4; u++) { qv[u] = cv[kh * HK + lane + 32 * u]; kv[u] = cv[nk * HK + kh * HK + lane + 32 * u]; qs2 += qv[u] * qv[u]; ks2 += kv[u] * kv[u]; }
        qs2 = warp_sum(qs2); ks2 = warp_sum(ks2);
        float rq = rsqrtf(qs2 + eps) * rsqrtf((float)HK), rk = rsqrtf(ks2 + eps);
        #pragma unroll
        for (int u = 0; u < 4; u++) { sq[c][lane + 32 * u] = qv[u] * rq; sk[c][lane + 32 * u] = kv[u] * rk; }
        if (lane == 0) {
            float a = pa + dt_bias[h];
            float sp = a > 20.f ? a : log1pf(__expf(a));
            sbeta[c] = 1.f / (1.f + __expf(-pb)); seg[c] = __expf(sp * ssm_a[h]);
        }
    }
    __syncthreads();
    for (int c = 0; c < T; c++) {
        const float *cv = conv + (size_t)c * CC, *z = zbase + (size_t)c * z_stride;
        float eg = seg[c], beta = sbeta[c];
        float vj = cv[2 * nk * HK + h * HK + j];
        float part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { sr[ii] *= eg; part += sk[c][g * 32 + ii] * sr[ii]; }
        redA[g][j] = part;
        __syncthreads();
        float delta = (vj - (redA[0][j] + redA[1][j] + redA[2][j] + redA[3][j])) * beta;
        part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { int i = g * 32 + ii; sr[ii] += sk[c][i] * delta; part += sq[c][i] * sr[ii]; }
        redB[g][j] = part;
        __syncthreads();
        float o = 0.f;
        if (t < HK) {
            o = redB[0][j] + redB[1][j] + redB[2][j] + redB[3][j];
            float s2 = warp_sum(o * o);
            if (lane == 0) o4[warp] = s2;
        }
        __syncthreads();
        if (t < HK) {
            float os2 = o4[0] + o4[1] + o4[2] + o4[3];
            float zz = z[h * HK + j];
            float r = o * rsqrtf(os2 / HK + eps) * nw[j] * (zz / (1.f + __expf(-zz)));
            int dst = grouped ? kh * (nvh / nk) + h / nk : h;
            out[(size_t)c * DIN + dst * HK + j] = r;
        }
    }
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) Sh[(g * 32 + ii) * HK + j] = sr[ii];
}

// ---- prep v3 for prefill (B = chunk = 4096 only): RMSNorm / swiglu, signs, the 4096-point Hadamard as
// 64 x 64 (row FWHTs, then column FWHTs with shuffles on a padded [64][65] tile, instead of the
// 64-term sums per output of prep2_body), int8 quantisation. 2026-12-06 profile: k_prep_cols2 with
// G = 1 was ~10% of a 16-token pass. Same arguments as k_prep_cols2 (G ignored); grid (n / 4096, T),
// block 1024. Natural (Sylvester) order, the same transform as prep2_body.
__device__ __forceinline__ void fwht64_lane(float &a, float &b, int lane) {   // a = element lane, b = lane + 32
    float a2 = a + b, b2 = a - b; a = a2; b = b2;
    #pragma unroll
    for (int h = 16; h > 0; h >>= 1) {
        float pa = __shfl_xor_sync(0xffffffffu, a, h), pb = __shfl_xor_sync(0xffffffffu, b, h);
        a = (lane & h) ? pa - a : a + pa;
        b = (lane & h) ? pb - b : b + pb;
    }
}
__device__ __forceinline__ void prep_cols3_body(const float *x, int in_stride, const float *w, const float *signs,
        int8_t *xq, float2 *xf, float *hn, int n, float eps, int swiglu, float *s, float *red) {
    int c = blockIdx.y;
    x += (size_t)c * in_stride; xq += (size_t)c * n; xf += (size_t)c * (n / 32); if (hn) hn += (size_t)c * n;
    int c0 = blockIdx.x * 4096, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float v[4], ss = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int i = t + u * 1024;
        if (swiglu) { float gt = x[c0 + i], up = x[n + c0 + i]; v[u] = gt / (1.f + __expf(-gt)) * up; }
        else v[u] = x[c0 + i];
        ss += v[u] * v[u];
    }
    float r = 1.f;
    if (w) r = rsqrtf(block_sum(ss, red) / n + eps);
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int i = t + u * 1024;
        float a = v[u];
        if (w) { a = a * r * w[c0 + i]; if (hn) hn[c0 + i] = a; }
        if (signs) a *= signs[c0 + i];
        s[(i >> 6) * 65 + (i & 63)] = a;
    }
    __syncthreads();
    for (int row = warp; row < 64; row += 32) {        // rows: 64 contiguous elements
        float a = s[row * 65 + lane], b = s[row * 65 + 32 + lane];
        fwht64_lane(a, b, lane);
        s[row * 65 + lane] = a; s[row * 65 + 32 + lane] = b;
    }
    __syncthreads();
    for (int col = warp; col < 64; col += 32) {        // columns: stride 65, conflict-free
        float a = s[lane * 65 + col], b = s[(lane + 32) * 65 + col];
        fwht64_lane(a, b, lane);
        s[lane * 65 + col] = a; s[(lane + 32) * 65 + col] = b;
    }
    __syncthreads();
    const float scale = 1.f / 64.f;                    // rsqrt(4096)
    #pragma unroll
    for (int u = 0; u < 4; u++) {                      // whole warps: 32 consecutive outputs per warp
        int o = t + u * 1024;
        quant_store(s[(o >> 6) * 65 + (o & 63)] * scale, c0 + o, xq, xf);
    }
}
extern "C" __global__ void __launch_bounds__(1024) k_prep_cols3(const float *x, int in_stride, const float *w, const float *signs,
        int8_t *xq, float2 *xf, float *hn, int n, int chunk, int B, float eps, int swiglu, int G) {
    __shared__ float s[64 * 65];
    __shared__ float red[32];
    prep_cols3_body(x, in_stride, w, signs, xq, xf, hn, n, eps, swiglu, s, red);
}
template <int G> __device__ __forceinline__ void prep_cols3c_body(const float *x, int in_stride, const float *w, const float *signs,
        int8_t *xq, float2 *xf, float *hn, int n, float eps, int swiglu, float *s, float *red) {
    int c = blockIdx.y;
    x += (size_t)c * in_stride; xq += (size_t)c * n; xf += (size_t)c * (n / 32); if (hn) hn += (size_t)c * n;
    int c0 = blockIdx.x * 4096, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float v[4], ss = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int i = t + u * 1024;
        if (swiglu) { float gt = x[c0 + i], up = x[n + c0 + i]; v[u] = gt / (1.f + __expf(-gt)) * up; }
        else v[u] = x[c0 + i];
        ss += v[u] * v[u];
    }
    float r = 1.f;
    if (w) r = rsqrtf(block_sum(ss, red) / n + eps);
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int i = t + u * 1024;
        float a = v[u];
        if (w) { a = a * r * w[c0 + i]; if (hn) hn[c0 + i] = a; }
        if (signs) a *= signs[c0 + i];
        s[(i >> 6) * 65 + (i & 63)] = a;
    }
    __syncthreads();
    for (int row = warp; row < 64; row += 32) {        // rows: 64 contiguous elements
        float a = s[row * 65 + lane], b = s[row * 65 + 32 + lane];
        fwht64_lane(a, b, lane);
        s[row * 65 + lane] = a; s[row * 65 + 32 + lane] = b;
    }
    __syncthreads();
    for (int col = warp; col < 64; col += 32) {        // columns: stride 65, conflict-free
        float a = s[lane * 65 + col], b = s[(lane + 32) * 65 + col];
        fwht64_lane(a, b, lane);
        s[lane * 65 + col] = a; s[(lane + 32) * 65 + col] = b;
    }
    __syncthreads();
    const float scale = 1.f / 64.f;                    // rsqrt(4096)
    // one scale per G outputs (G 64: warp pair 2m, 2m+1 of the same u; G 4096: the whole chunk); xf keeps the per-32
    // layout {d, d * sum q} with the pair (or all) sharing d
    __shared__ float am[4][32];
    float vq[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int o = t + u * 1024;
        vq[u] = s[(o >> 6) * 65 + (o & 63)] * scale;
        float m = warp_max(fabsf(vq[u]));
        if (lane == 0) am[u][warp] = m;
    }
    __syncthreads();
    if (G > 64 && warp == 0) {
        float m = 0.f;
        #pragma unroll
        for (int u = 0; u < 4; u++) m = fmaxf(m, am[u][lane]);
        m = warp_max(m);
        __syncwarp();
        if (lane == 0) am[0][0] = m;
    }
    if (G > 64) __syncthreads();
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int o = t + u * 1024, e = c0 + o;
        float amax = G > 64 ? am[0][0] : fmaxf(am[u][warp & ~1], am[u][warp | 1]);
        float dq = amax / 127.f;
        float inv = dq > 0.f ? 1.f / dq : 0.f;
        int q = __float2int_rn(vq[u] * inv);
        int sm = warp_sum_i(q);
        int i = e & 15;
        xq[(e & ~15) + (i & 3) * 4 + (i >> 2)] = (int8_t)q;
        if (lane == 0) xf[e / 32] = make_float2(dq, dq * (float)sm);
    }
}
// k_prep_cols3 with coarser activation scales for the prefill GEMM (lossy toggle BONSAI_PF_SCALE 64 / 4096, tune thread)
#define PREP3C(NAME, G) \
extern "C" __global__ void __launch_bounds__(1024) NAME(const float *x, int in_stride, const float *w, const float *signs, \
        int8_t *xq, float2 *xf, float *hn, int n, int chunk, int B, float eps, int swiglu, int Gx) { \
    __shared__ float s[64 * 65]; \
    __shared__ float red[32]; \
    prep_cols3c_body<G>(x, in_stride, w, signs, xq, xf, hn, n, eps, swiglu, s, red); \
}
PREP3C(k_prep_cols3c64, 64) PREP3C(k_prep_cols3c4k, 4096)

// ---- DeltaNet v3 for prefill: each head's value columns split over 4 CTAs (grid NVH * 4, block 128),
// state slice [128 k][32 v] in registers (thread = k-group g of 32 x value column j), so a 16-token pass
// keeps 4x more SMs busy than k_delta_pf2 (32 CTAs of 512). The state-free per-token work (beta, decay,
// q / k norms) is computed by every CTA of the head, one warp per 4 tokens. Writes o un-normalised to
// out at the head's destination slot; k_gnorm_pf then applies RMSNorm * nw * silu(z) in place.
extern "C" __global__ void __launch_bounds__(128) k_delta_pf3(const State *st, unsigned long long slot_stride, const float *conv, int CC, const float *hn,
        const float *wb, const float *wa, const float *dt_bias, const float *ssm_a, float *S, const float *zbase,
        int z_stride, const float *nw, float *out, int D, int nk, int grouped, float eps, int T) {
    __shared__ float sq[16][128], sk[16][128], redA[4][32], redB[4][32], sbeta[16], seg[16];
    const int HK = 128;
    int h = blockIdx.x >> 2, vq = blockIdx.x & 3, t = threadIdx.x, nvh = gridDim.x >> 2;
    int kh = h % nk, jl = t & 31, g = t >> 5, j = vq * 32 + jl, lane = t & 31, warp = t >> 5;
    int DIN = nvh * HK;
    if (st) S += (size_t)st->ring * slot_stride;
    float *Sh = S + (size_t)h * HK * HK;
    float sr[32];
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) sr[ii] = Sh[(g * 32 + ii) * HK + j];
    for (int c = warp; c < T && c < 16; c += 4) {
        const float *cv = conv + (size_t)c * CC, *hc = hn + (size_t)c * D;
        float pb = 0.f, pa = 0.f;
        for (int i = lane; i < D; i += 32) { float v = hc[i]; pb += v * wb[(size_t)h * D + i]; pa += v * wa[(size_t)h * D + i]; }
        pb = warp_sum(pb); pa = warp_sum(pa);
        float qv[4], kv[4], qs2 = 0.f, ks2 = 0.f;
        #pragma unroll
        for (int u = 0; u < 4; u++) { qv[u] = cv[kh * HK + lane + 32 * u]; kv[u] = cv[nk * HK + kh * HK + lane + 32 * u]; qs2 += qv[u] * qv[u]; ks2 += kv[u] * kv[u]; }
        qs2 = warp_sum(qs2); ks2 = warp_sum(ks2);
        float rq = rsqrtf(qs2 + eps) * rsqrtf((float)HK), rk = rsqrtf(ks2 + eps);
        #pragma unroll
        for (int u = 0; u < 4; u++) { sq[c][lane + 32 * u] = qv[u] * rq; sk[c][lane + 32 * u] = kv[u] * rk; }
        if (lane == 0) {
            float a = pa + dt_bias[h];
            float sp = a > 20.f ? a : log1pf(__expf(a));
            sbeta[c] = 1.f / (1.f + __expf(-pb)); seg[c] = __expf(sp * ssm_a[h]);
        }
    }
    __syncthreads();
    int dst = grouped ? kh * (nvh / nk) + h / nk : h;
    for (int c = 0; c < T; c++) {
        const float *cv = conv + (size_t)c * CC;
        float eg = seg[c], beta = sbeta[c];
        float vj = cv[2 * nk * HK + h * HK + j];
        float part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { sr[ii] *= eg; part += sk[c][g * 32 + ii] * sr[ii]; }
        redA[g][jl] = part;
        __syncthreads();
        float delta = (vj - (redA[0][jl] + redA[1][jl] + redA[2][jl] + redA[3][jl])) * beta;
        part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { int i = g * 32 + ii; sr[ii] += sk[c][i] * delta; part += sq[c][i] * sr[ii]; }
        redB[g][jl] = part;
        __syncthreads();
        if (g == 0) out[(size_t)c * DIN + dst * HK + j] = redB[0][jl] + redB[1][jl] + redB[2][jl] + redB[3][jl];
    }
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) Sh[(g * 32 + ii) * HK + j] = sr[ii];
}
// gated RMSNorm of k_delta_pf3's output, in place: grid (NVH, T), block 128
extern "C" __global__ void __launch_bounds__(128) k_gnorm_pf(const float *zbase, int z_stride, const float *nw, float *out,
        int nk, int grouped, float eps) {
    __shared__ float r4[4];
    const int HK = 128;
    int h = blockIdx.x, c = blockIdx.y, nvh = gridDim.x, j = threadIdx.x, kh = h % nk;
    int DIN = nvh * HK, dst = grouped ? kh * (nvh / nk) + h / nk : h;
    float *o = out + (size_t)c * DIN + dst * HK;
    float v = o[j], s2 = warp_sum(v * v);
    if ((j & 31) == 0) r4[j >> 5] = s2;
    __syncthreads();
    float os2 = r4[0] + r4[1] + r4[2] + r4[3];
    float zz = zbase[(size_t)c * z_stride + h * HK + j];
    o[j] = v * rsqrtf(os2 / HK + eps) * nw[j] * (zz / (1.f + __expf(-zz)));
}

// ---- DeltaNet v4 for prefill (tune thread, 2026-12-07; BONSAI_PF_DELTA=4), bit-identical to k_delta_pf2 by
// construction (every float op of each value column in the same order). k_delta_pf2 holds 92 registers x 512
// threads, so 1 CTA per SM: the 9B's 32 heads run in 4 waves (k_delta_pf3: 3), each wave repeating the
// state-free work and the serial token loop. v4:
//   k_delta_pre4 does the state-free work for all (head, token) pairs at once, one warp per head and 4 tokens (pf2's math):
//     beta / decay -> pre[c][0 .. NVH) / pre[c][NVH .. 2 NVH); the L2-normed q / k are written back over the
//     conv output in place (heads h < nk, one per key head; cv is read by nothing after the DeltaNet).
//   k_delta_pf4: one CTA of 256 per head, 2 value columns per thread (j and j + 64), so 64 state registers
//     per thread and the head's 512 threads' work in half the threads: 2 CTAs per SM, 2 waves; the two
//     columns' FMA chains interleave (ILP). The gated RMSNorm is deferred to after the loop (all tokens in
//     parallel, outputs kept in shared memory), so each token costs 2 block syncs instead of 3, and the
//     next token's v is loaded ahead.
extern "C" __global__ void __launch_bounds__(128) k_delta_pre4(float *conv, int CC, const float *hn, const float *wb, const float *wa,
        const float *dt_bias, const float *ssm_a, float *pre, int D, int nk, float eps, int T) {
    // grid (NVH / 4, ceil(T / 4)), block 128: warp = head h, up to 4 tokens c0 .. c0 + 3 (each wb / wa element loaded once
    // for the 4 tokens; every (head, token) dot keeps k_delta_pf2's per-lane order, then the same warp_sum)
    const int HK = 128;
    int lane = threadIdx.x & 31, h = blockIdx.x * 4 + (threadIdx.x >> 5), nvh = gridDim.x * 4, c0 = blockIdx.y * 4;
    int nt = T - c0 < 4 ? T - c0 : 4;
    float pb[4] = {0.f, 0.f, 0.f, 0.f}, pa[4] = {0.f, 0.f, 0.f, 0.f};
    const float *hc = hn + (size_t)c0 * D;
    for (int i = lane; i < D; i += 32) {
        float b = wb[(size_t)h * D + i], a = wa[(size_t)h * D + i];
        #pragma unroll
        for (int u = 0; u < 4; u++) if (u < nt) { float v = hc[(size_t)u * D + i]; pb[u] += v * b; pa[u] += v * a; }
    }
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        if (u >= nt) break;
        int c = c0 + u;
        float qb = warp_sum(pb[u]), qa = warp_sum(pa[u]);
        if (h < nk) {
            int kh = h;
            float *cv = conv + (size_t)c * CC;
            float qv[4], kv[4], qs2 = 0.f, ks2 = 0.f;
            #pragma unroll
            for (int w = 0; w < 4; w++) { qv[w] = cv[kh * HK + lane + 32 * w]; kv[w] = cv[nk * HK + kh * HK + lane + 32 * w]; qs2 += qv[w] * qv[w]; ks2 += kv[w] * kv[w]; }
            qs2 = warp_sum(qs2); ks2 = warp_sum(ks2);
            float rq = rsqrtf(qs2 + eps) * rsqrtf((float)HK), rk = rsqrtf(ks2 + eps);
            #pragma unroll
            for (int w = 0; w < 4; w++) { cv[kh * HK + lane + 32 * w] = qv[w] * rq; cv[nk * HK + kh * HK + lane + 32 * w] = kv[w] * rk; }
        }
        if (lane == 0) {
            float a = qa + dt_bias[h];
            float sp = a > 20.f ? a : log1pf(__expf(a));
            pre[(size_t)c * 2 * nvh + h] = 1.f / (1.f + __expf(-qb)); pre[(size_t)c * 2 * nvh + nvh + h] = __expf(sp * ssm_a[h]);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) k_delta_pf4(const State *st, unsigned long long slot_stride, const float *conv, int CC, const float *hn,
        const float *wb, const float *wa, const float *dt_bias, const float *ssm_a, float *S, const float *zbase,
        int z_stride, const float *nw, float *out, int D, int nk, int grouped, float eps, int T, const float *pre) {
    __shared__ float sq[16][128], sk[16][128], so[16][128], redA[4][128], redB[4][128], o4[16][4], sbeta[16], seg[16];
    const int HK = 128;
    int h = blockIdx.x, t = threadIdx.x, nvh = gridDim.x;
    int kh = h % nk, jl = t & 63, g = t >> 6, lane = t & 31;
    int j0 = jl, j1 = jl + 64;
    int DIN = nvh * HK;
    if (T > 16) T = 16;
    if (st) S += (size_t)st->ring * slot_stride;
    float *Sh = S + (size_t)h * HK * HK;
    float s0[32], s1[32];
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) { s0[ii] = Sh[(g * 32 + ii) * HK + j0]; s1[ii] = Sh[(g * 32 + ii) * HK + j1]; }
    for (int e = t; e < T * HK; e += 256) {
        int c = e >> 7, i = e & 127;
        const float *cv = conv + (size_t)c * CC;
        sq[c][i] = cv[kh * HK + i]; sk[c][i] = cv[nk * HK + kh * HK + i];
    }
    if (t < T) { sbeta[t] = pre[(size_t)t * 2 * nvh + h]; seg[t] = pre[(size_t)t * 2 * nvh + nvh + h]; }
    const float *vb = conv + 2 * nk * HK + h * HK;
    float v0 = vb[j0], v1 = vb[j1];
    __syncthreads();
    for (int c = 0; c < T; c++) {
        float eg = seg[c], beta = sbeta[c];
        float vj0 = v0, vj1 = v1;
        if (c + 1 < T) { v0 = vb[(size_t)(c + 1) * CC + j0]; v1 = vb[(size_t)(c + 1) * CC + j1]; }
        float p0 = 0.f, p1 = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) {
            float kk = sk[c][g * 32 + ii];
            s0[ii] *= eg; p0 += kk * s0[ii];
            s1[ii] *= eg; p1 += kk * s1[ii];
        }
        redA[g][j0] = p0; redA[g][j1] = p1;
        __syncthreads();
        float d0 = (vj0 - (redA[0][j0] + redA[1][j0] + redA[2][j0] + redA[3][j0])) * beta;
        float d1 = (vj1 - (redA[0][j1] + redA[1][j1] + redA[2][j1] + redA[3][j1])) * beta;
        p0 = 0.f; p1 = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) {
            int i = g * 32 + ii; float kk = sk[c][i], qq = sq[c][i];
            s0[ii] += kk * d0; p0 += qq * s0[ii];
            s1[ii] += kk * d1; p1 += qq * s1[ii];
        }
        redB[g][j0] = p0; redB[g][j1] = p1;
        __syncthreads();
        if (g == 0) {
            so[c][j0] = redB[0][j0] + redB[1][j0] + redB[2][j0] + redB[3][j0];
            so[c][j1] = redB[0][j1] + redB[1][j1] + redB[2][j1] + redB[3][j1];
        }
    }
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) { Sh[(g * 32 + ii) * HK + j0] = s0[ii]; Sh[(g * 32 + ii) * HK + j1] = s1[ii]; }
    __syncthreads();
    // gated RMSNorm, 2 tokens per round (thread = token half t >> 7, column t & 127), as k_delta_pf2's tail
    int j = t & 127, w = (t >> 5) & 3, dst = grouped ? kh * (nvh / nk) + h / nk : h;
    for (int c = t >> 7; c < T; c += 2) {
        float s2 = warp_sum(so[c][j] * so[c][j]);
        if (lane == 0) o4[c][w] = s2;
    }
    __syncthreads();
    for (int c = t >> 7; c < T; c += 2) {
        float o = so[c][j];
        float os2 = o4[c][0] + o4[c][1] + o4[c][2] + o4[c][3];
        float zz = zbase[(size_t)c * z_stride + h * HK + j];
        out[(size_t)c * DIN + dst * HK + j] = o * rsqrtf(os2 / HK + eps) * nw[j] * (zz / (1.f + __expf(-zz)));
    }
}
