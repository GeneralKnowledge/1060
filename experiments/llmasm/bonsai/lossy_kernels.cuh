// LOSSY, opt-in kernels of the thread "Find quality-preserving non-exact speedups" (2026-12-12,
// /mnt/project-files/lossy-speedups/plan.md). Nothing here is used unless its toggle is set; every older kernel
// is unchanged.
//
// (A) BONSAI_SV_SCALE=64: decode / MTP-verify mat-vecs on per-64 activation scales. The prep is the prefill's
//     k_prep_cols3c64 (per-32 xf layout, both halves of a 64-block share one scale), so the two int dot products of
//     a 64-weight block are added as integers and scaled once: one I2F + FFMA per block and column instead of two.
//     The same rounding as the accepted prefill default (BONSAI_PF_SCALE=64), now on the decode / verify columns,
//     where 2-4 column passes are ALU-bound on Pascal.
// (J) BONSAI_UPSKIP_T=t: quality-only mask for gate-threshold FFN sparsity (CATS-style). Before the swiglu prep,
//     up[j] = 0 where |silu(gate[j])| < t, so h[j] = 0. This does NOT skip any weight reads yet: it measures what the
//     threshold costs in quality and how sparse h gets, before anyone writes the row-skipping kernel. cnt (optional,
//     host-visible): [0] += masked entries, [1] += entries looked at.

// ---- (A) per-64 column mat-vecs
#define GQ2C64_BODY \
        uint4 w[R]; float dw[R]; \
        _Pragma("unroll") \
        for (int r = 0; r < R; r++) { \
            int row = min(row0 + r, rows - 1); \
            w[r] = __ldg(qs + (size_t)row * nb + b); \
            dw[r] = __half2float(__ldg(d + (size_t)row * nb + b)); \
        } \
        _Pragma("unroll") \
        for (int c = 0; c < NC; c++) { \
            const int4 *xq = (const int4 *)(xq8 + (size_t)c * K); \
            const float2 *f = xf + (size_t)c * (K / 32); \
            int4 x0 = xq[b * 4], x1 = xq[b * 4 + 1], x2 = xq[b * 4 + 2], x3 = xq[b * 4 + 3]; \
            float2 f0 = f[b * 2]; float o1 = f[b * 2 + 1].y; \
            float off = f0.y + o1; \
            _Pragma("unroll") \
            for (int r = 0; r < R; r++) { \
                int s = dot16(w[r].w, x3, dot16(w[r].z, x2, dot16(w[r].y, x1, dot16(w[r].x, x0, 0)))); \
                acc[c][r] += dw[r] * (f0.x * (float)s - off); \
            } \
        }
template <int R, int NC, int MODE>
__device__ __forceinline__ void gemv_q2_cols64(const uint4 *qs, const __half *d, const int8_t *xq8, const float2 *xf,
                                               float *y, int rows, int K) {
    int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    int lane = threadIdx.x & 31;
    if (row0 >= rows) return;
    int nb = K / 64;
    float acc[NC][R];
    #pragma unroll
    for (int c = 0; c < NC; c++)
        #pragma unroll
        for (int r = 0; r < R; r++) acc[c][r] = 0.f;
    for (int b = lane; b < nb; b += 32) { GQ2C64_BODY }
    #pragma unroll
    for (int c = 0; c < NC; c++)
        #pragma unroll
        for (int r = 0; r < R; r++) {
            float a = warp_sum(acc[c][r]);
            if (lane == 0 && row0 + r < rows) {
                if (MODE == 0) y[(size_t)c * rows + row0 + r] = a;
                else if (MODE == 1) y[(size_t)c * rows + row0 + r] += a;
                else {
                    uint32_t u = __float_as_uint(a);
                    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                    unsigned long long *bb = MODE == 2 ? ((State *)y)->bestc : ((State *)y)->bestm;
                    atomicMax(&bb[c], ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)(row0 + r)));
                }
            }
        }
}
#define GEMV_Q2C64(NAME, NC, MODE) \
extern "C" __global__ void __launch_bounds__(128, 3) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_q2_cols64<4, NC, MODE>(qs, d, xq, xf, y, rows, K); }
GEMV_Q2C64(k_q2c1_set_c64, 1, 0) GEMV_Q2C64(k_q2c1_add_c64, 1, 1) GEMV_Q2C64(k_q2c1_arg_c64, 1, 2) GEMV_Q2C64(k_q2c1_argm_c64, 1, 3)
GEMV_Q2C64(k_q2c2_set_c64, 2, 0) GEMV_Q2C64(k_q2c2_add_c64, 2, 1) GEMV_Q2C64(k_q2c2_arg_c64, 2, 2) GEMV_Q2C64(k_q2c2_argm_c64, 2, 3)
GEMV_Q2C64(k_q2c3_set_c64, 3, 0) GEMV_Q2C64(k_q2c3_add_c64, 3, 1) GEMV_Q2C64(k_q2c3_arg_c64, 3, 2) GEMV_Q2C64(k_q2c3_argm_c64, 3, 3)
GEMV_Q2C64(k_q2c4_set_c64, 4, 0) GEMV_Q2C64(k_q2c4_add_c64, 4, 1) GEMV_Q2C64(k_q2c4_arg_c64, 4, 2)

// ---- (J) up-row mask: grid (ceil(n / 256), columns), block 256
extern "C" __global__ void __launch_bounds__(256) k_upskip(float *x, int stride, int n, float t, unsigned long long *cnt) {
    int j = blockIdx.x * 256 + threadIdx.x;
    float *col = x + (size_t)blockIdx.y * stride;
    bool skip = false;
    if (j < n) {
        float g = col[j];
        float s = g / (1.f + __expf(-g));
        if (fabsf(s) < t) { col[n + j] = 0.f; skip = true; }
    }
    unsigned b = __ballot_sync(0xffffffffu, skip);
    if (cnt && (threadIdx.x & 31) == 0) {
        int base = j & ~31, valid = n - base; valid = valid < 0 ? 0 : valid > 32 ? 32 : valid;
        atomicAdd(&cnt[0], (unsigned long long)__popc(b));
        atomicAdd(&cnt[1], (unsigned long long)valid);
    }
}
