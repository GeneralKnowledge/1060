// bonsai_kernels.cu - Qwen3.5 / Ternary-Bonsai (Q2_0) decode kernels for Pascal (sm_61), launched
// through the no-CUDA driver path in ../pascal/nvp.h. Step 3 of the llm.asm Pascal port.
//
// Q2_0 (ggml type 42): blocks of 64 weights = fp16 d + 16 bytes of 2-bit codes; element j is in
// byte j/4 at bits 2*(j%4); code c means (c - 1) * d, so values are {-1, 0, +1, +2} * d.
// Repacked per row as qs [rows][K/4] (16-byte aligned, one uint4 per block) + d [rows][K/64] fp16.
//
// Activations are int8 per 32-block, PERMUTED inside each group of 16 so that a 32-bit word of
// codes needs only a shift and a mask per dp4a:
//   (w >> 2s) & 0x03030303 has bytes [e(s), e(4+s), e(8+s), e(12+s)] of that word's 16 elements,
//   so activation slot 4s+p holds element 4p+s.
// Codes are 0..3 (not -1..2), so each 32-block also carries xs = d_x * sum(q_x) to subtract:
//   sum((c-1) x) = d_x * (dp4a(c, q) - sum q).
#ifdef __CUDACC_RTC__
typedef unsigned int uint32_t; typedef signed char int8_t;
#else
#include <stdint.h>
#endif
#include <cuda_fp16.h>

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ int warp_sum_i(int v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// x (n floats) -> xq (permuted int8) + xf (float2 {d, d * sum q} per 32-block). One warp per 32-block.
extern "C" __global__ void __launch_bounds__(256) k_quant_q2act(const float *x, int8_t *xq, float2 *xf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float amax = warp_max(fabsf(v));
    float dq = amax / 127.f;
    float inv = dq > 0.f ? 1.f / dq : 0.f;
    int q = __float2int_rn(v * inv);
    int s = warp_sum_i(q);
    int e = i & 15;
    xq[(i & ~15) + (e & 3) * 4 + (e >> 2)] = (int8_t)q;
    if ((i & 31) == 0) xf[i / 32] = make_float2(dq, dq * (float)s);
}

__device__ __forceinline__ int dot16(uint32_t w, int4 x, int s) {
    s = __dp4a((int)(w & 0x03030303u), x.x, s);
    s = __dp4a((int)((w >> 2) & 0x03030303u), x.y, s);
    s = __dp4a((int)((w >> 4) & 0x03030303u), x.z, s);
    s = __dp4a((int)((w >> 6) & 0x03030303u), x.w, s);
    return s;
}

// y[r] (+)= W[r,:] . x for R rows per warp, 4 warps per CTA; lanes stride over 64-blocks
template <int R, bool ADD>
__device__ __forceinline__ void gemv_q2(const uint4 *qs, const __half *d, const int4 *xq, const float2 *xf,
                                        float *y, int rows, int K) {
    int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    int lane = threadIdx.x & 31;
    if (row0 >= rows) return;
    int nb = K / 64;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int4 x0 = xq[b * 4], x1 = xq[b * 4 + 1], x2 = xq[b * 4 + 2], x3 = xq[b * 4 + 3];
        float2 f0 = xf[b * 2], f1 = xf[b * 2 + 1];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            int row = row0 + r;
            if (R > 1 && row >= rows) break;
            uint4 w = __ldg(qs + (size_t)row * nb + b);
            float dw = __half2float(__ldg(d + (size_t)row * nb + b));
            int s0 = dot16(w.y, x1, dot16(w.x, x0, 0));
            int s1 = dot16(w.w, x3, dot16(w.z, x2, 0));
            acc[r] += dw * (f0.x * (float)s0 - f0.y + f1.x * (float)s1 - f1.y);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        float a = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < rows) { if (ADD) y[row0 + r] += a; else y[row0 + r] = a; }
    }
}
#define GEMV_Q2(R) \
extern "C" __global__ void __launch_bounds__(128) k_q2_r##R(const uint4 *qs, const __half *d, const int4 *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_q2<R, false>(qs, d, xq, xf, y, rows, K); }
GEMV_Q2(1)
GEMV_Q2(2)
GEMV_Q2(4)

// bulk copy (staging -> final weights), 16 bytes per thread
extern "C" __global__ void __launch_bounds__(256) k_copy(const int4 *src, int4 *dst, unsigned long long n16) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (; i < n16; i += stride) dst[i] = src[i];
}
