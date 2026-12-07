// tc_kernels.cuh - Turing (sm_75+) tensor-core prefill GEMM for Q2_0 (Kaggle thread, after T4 bundle v5:
// long prompts ran ~3.4x slower than llama-server, whose prompt GEMMs use int8 tensor cores). Included at the
// end of bonsai_kernels.cu; on sm_6x the kernels compile to a trap and the engine never selects them
// (prefill_build.h: BONSAI_PF_MMA needs the Turing runtime, kaggle/nvt.h).
//
// k_q2m16_{set,add}: a drop-in for k_q2g16w4_{set,add} (same arguments, same activation layout from
// k_prep_cols*), meant to be BIT-IDENTICAL to it:
//   - every 32-weight half's integer sum sum(q_i * x_i) is exact in both kernels (dp4a chain there,
//     two mma.m8n8k16 s8 here; |sum| <= 32 * 3 * 128 < 2^22, so the conversion to float is exact too);
//   - the float work per (row, column, half) is the same expression, acc = fma(dw, fma(dx, s, -dxsum), acc),
//     taken in the same order: K is split over KW = 2 warps exactly as in k_q2g16w4 (warp kw takes the
//     128-weight steps kw, kw + 2, kw + 4, kw + 6 of every 1024-weight chunk, halves in order), and the two
//     partials are added as (0 + p0) + p1.
// Only the row grouping differs (it does not touch any row's arithmetic): CTA = 4 row groups x 2 K-warps,
// a row group = RT 8-row tiles (RT 4: 32 rows), so a CTA covers 128 rows (grid = ceil(rows / 128)).
// Tensor-core mapping (PTX m8n8k16, A row-major 8 x 16 s8, B col-major 16 x 8 s8, C 8 x 8 s32), lane = 4 g + t:
//   A: row g of the tile, k = 4t..4t+3. In a 32-weight half the k order is the activations' (permuted) order:
//      int32 group j (j < 8) of the activations pairs with ((word >> 2 (j % 4)) & 0x03030303), word = x / z for
//      j < 4 and y / w for j >= 4 of the block's uint4 (k_q2g16w4: m[j] . x_j). So the lane's A operand for
//      k-chunk 0 is (a >> 2t) & 0x03030303 and for k-chunk 1 (b >> 2t) & 0x03030303.
//   B: token g of the 8-token tile, k = 4t..4t+3 = int32 t of the half's first / second 16 activations.
//   C: row g, tokens 2t and 2t + 1.
// Activations are staged per 1024-weight chunk in shared memory as in k_q2g16w4, with the per-token stride
// padded by 16 bytes so the 8 tokens of a B fragment fall in different banks.
template <int MODE, int RT, int TT = 16, int CH = 1024>
__device__ __forceinline__ void gemm_q2_mma(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf,
                                            float *y, int rows, int K, int nc) {
#if __CUDA_ARCH__ >= 750
    const int NW = 8, KW = 2, WR = NW / KW, GR = 8 * RT * WR, SXS = CH / 16 + 1, NS = CH / 128 / KW, NCT = TT / 8;
    static_assert(CH % 256 == 0 && TT % 8 == 0, "chunk = whole step pairs, tokens = whole 8-token tiles");
    const int SM_STAGE = TT * SXS * 4 + (CH / 32) * TT * 2, SM_RED = NW * 8 * RT * TT;
    __shared__ __align__(16) float smem[SM_STAGE > SM_RED ? SM_STAGE : SM_RED];
    int4 *sx = (int4 *)smem;                                 // [TT][SXS] (int4 units)
    float2 *sf = (float2 *)(smem + TT * SXS * 4);            // [TT][CH / 32]
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wr = warp / KW, kw = warp % KW;
    int g = lane >> 2, t = lane & 3;
    int nb = K >> 6;
    int rowc[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; rt++) rowc[rt] = min(blockIdx.x * GR + wr * 8 * RT + rt * 8 + g, rows - 1);   // clamp; dropped at the end
    float acc[RT][NCT][2];                                   // [row tile][token tile][token 2t + i]
    #pragma unroll
    for (int rt = 0; rt < RT; rt++)
        #pragma unroll
        for (int ct = 0; ct < NCT; ct++) { acc[rt][ct][0] = 0.f; acc[rt][ct][1] = 0.f; }
    uint4 wn[RT][2]; __half2 dn[RT];
    int pp = kw;
    #define MMA_LOADW(P) do { _Pragma("unroll") for (int rt = 0; rt < RT; rt++) { if ((P) * 2 < nb) { \
        const uint4 *wp = qs + (size_t)rowc[rt] * nb + 2 * (P); wn[rt][0] = __ldg(wp); wn[rt][1] = __ldg(wp + 1); \
        dn[rt] = __ldg((const __half2 *)(d + (size_t)rowc[rt] * nb + 2 * (P))); } } } while (0)
    MMA_LOADW(pp);
    for (int k0 = 0; k0 < K; k0 += CH) {
        int kc = min(CH, K - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < TT * (CH / 16); i += blockDim.x) {
            int c = i / (CH / 16), j = i % (CH / 16);
            sx[c * SXS + j] = (c < nc && j * 16 < kc) ? __ldg((const int4 *)(xq + (size_t)c * K + k0) + j) : make_int4(0, 0, 0, 0);
        }
        for (int i = threadIdx.x; i < TT * (CH / 32); i += blockDim.x) {
            int c = i / (CH / 32), j = i % (CH / 32);
            sf[i] = (c < nc && j * 32 < kc) ? __ldg(xf + (size_t)c * (K >> 5) + (k0 >> 5) + j) : make_float2(0.f, 0.f);
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < NS; s++) {                       // NS = (CH / 128) / KW steps of this warp per chunk
            bool active = pp * 2 < nb;
            uint4 w[RT][2]; float dw[RT][2];
            #pragma unroll
            for (int rt = 0; rt < RT; rt++) { w[rt][0] = wn[rt][0]; w[rt][1] = wn[rt][1]; dw[rt][0] = __low2float(dn[rt]); dw[rt][1] = __high2float(dn[rt]); }
            int pnext = (s + 1 < NS) ? pp + KW : pp - KW * (NS - 1) + CH / 128;
            int kl = pp * 128 - k0;
            MMA_LOADW(pnext);
            if (active) {
                #pragma unroll
                for (int h = 0; h < 4; h++) {
                    int q16 = (kl + h * 32) >> 4, q32 = (kl + h * 32) >> 5;
                    int bx[NCT][2];                          // [token tile][k-chunk]
                    #pragma unroll
                    for (int ct = 0; ct < NCT; ct++) {
                        const int *xr = (const int *)(sx + (ct * 8 + g) * SXS + q16);
                        bx[ct][0] = xr[t]; bx[ct][1] = xr[4 + t];
                    }
                    float2 f[NCT][2];
                    #pragma unroll
                    for (int ct = 0; ct < NCT; ct++) { f[ct][0] = sf[(ct * 8 + 2 * t) * (CH / 32) + q32]; f[ct][1] = sf[(ct * 8 + 2 * t + 1) * (CH / 32) + q32]; }
                    #pragma unroll
                    for (int rt = 0; rt < RT; rt++) {
                        uint32_t a = (h & 1) ? w[rt][h >> 1].z : w[rt][h >> 1].x, b = (h & 1) ? w[rt][h >> 1].w : w[rt][h >> 1].y;
                        int a0 = (int)((a >> (2 * t)) & 0x03030303u), a1 = (int)((b >> (2 * t)) & 0x03030303u);
                        #pragma unroll
                        for (int ct = 0; ct < NCT; ct++) {
                            int c0 = 0, c1 = 0;
                            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                                         : "+r"(c0), "+r"(c1) : "r"(a0), "r"(bx[ct][0]));
                            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                                         : "+r"(c0), "+r"(c1) : "r"(a1), "r"(bx[ct][1]));
                            // exact int -> float as in k_q2g16w4 (|c| < 2^22)
                            float s0 = __fadd_rn(__int_as_float(c0 + 0x4B400000), -12582912.0f);
                            float s1 = __fadd_rn(__int_as_float(c1 + 0x4B400000), -12582912.0f);
                            acc[rt][ct][0] = fmaf(dw[rt][h >> 1], fmaf(f[ct][0].x, s0, -f[ct][0].y), acc[rt][ct][0]);
                            acc[rt][ct][1] = fmaf(dw[rt][h >> 1], fmaf(f[ct][1].x, s1, -f[ct][1].y), acc[rt][ct][1]);
                        }
                    }
                }
            }
            pp = pnext;
        }
    }
    #undef MMA_LOADW
    float (*red)[8 * RT][TT] = (float (*)[8 * RT][TT])smem;   // [warp][row in group][token]
    __syncthreads();
    #pragma unroll
    for (int rt = 0; rt < RT; rt++)
        #pragma unroll
        for (int ct = 0; ct < NCT; ct++) { red[warp][rt * 8 + g][ct * 8 + 2 * t] = acc[rt][ct][0]; red[warp][rt * 8 + g][ct * 8 + 2 * t + 1] = acc[rt][ct][1]; }
    __syncthreads();
    for (int i = threadIdx.x; i < WR * 8 * RT * TT; i += blockDim.x) {
        int c = i % TT, rest = i / TT, rl = rest % (8 * RT), gw = rest / (8 * RT);
        int row = blockIdx.x * GR + gw * 8 * RT + rl;
        if (row < rows && c < nc) {
            float v = 0.f;
            #pragma unroll
            for (int w2 = 0; w2 < KW; w2++) v += red[gw * KW + w2][rl][c];
            if (MODE == 0) y[(size_t)c * rows + row] = v;
            else y[(size_t)c * rows + row] += v;
        }
    }
#else
    __trap();   // sm_6x has no integer mma: never launched there
#endif
}
#define GEMM_Q2_MMA(NAME, MODE, RT) \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_q2_mma<MODE, RT>(qs, d, xq, xf, y, rows, K, nc); }
// wider passes (v7, BONSAI_PREFILL 32 / 64 with BONSAI_PF_MMA): TT tokens per weight read. Each column's result is the
// same as k_q2g16w4's: a warp still takes the 128-weight steps of its parity (kw) in increasing order whatever the
// chunk size (CH / 128 steps per chunk, split over the 2 K-warps), and the per-column arithmetic does not depend on
// the other columns. CH 512 for 64 tokens keeps the static shared memory under 48 KB.
#define GEMM_Q2_MMAW(NAME, MODE, RT, TT, CH) \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_q2_mma<MODE, RT, TT, CH>(qs, d, xq, xf, y, rows, K, nc); }
GEMM_Q2_MMA(k_q2m16_set, 0, 4) GEMM_Q2_MMA(k_q2m16_add, 1, 4)   // 128 rows per CTA
GEMM_Q2_MMA(k_q2m16r2_set, 0, 2) GEMM_Q2_MMA(k_q2m16r2_add, 1, 2)   // 64 rows per CTA (more CTAs for narrow matrices)
GEMM_Q2_MMAW(k_q2m32_set, 0, 2, 32, 1024) GEMM_Q2_MMAW(k_q2m32_add, 1, 2, 32, 1024)   // 64 rows per CTA
GEMM_Q2_MMAW(k_q2m64_set, 0, 2, 64, 512)  GEMM_Q2_MMAW(k_q2m64_add, 1, 2, 64, 512)    // 64 rows per CTA
GEMM_Q2_MMAW(k_q2m32r4_set, 0, 4, 32, 1024) GEMM_Q2_MMAW(k_q2m32r4_add, 1, 4, 32, 1024)   // 128 rows per CTA
