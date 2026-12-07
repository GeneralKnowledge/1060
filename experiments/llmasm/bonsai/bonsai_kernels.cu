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
typedef unsigned int uint32_t; typedef signed char int8_t; typedef unsigned char uint8_t;
#else
#include <stdint.h>
#endif
#include <cuda_fp16.h>

struct State {   // host mirror in bonsai_pascal.c / bonsai_serve.c: keep identical
    uint32_t token;        // current input token
    uint32_t pos;          // its position
    uint32_t n_prompt;     // prompt length (serve mode: number of known tokens in prompt[])
    uint32_t n_stop;
    unsigned long long best; // argmax key: (orderable logit << 32) | (0xffffffff - idx)
    // multi-token (T-column) path: verify / batched prefill
    unsigned long long bestc[4]; // per-column argmax keys
    uint32_t ring;         // current DeltaNet/conv state slot (of NRING)
    uint32_t vtok[4];      // input tokens of the T columns
    uint32_t nacc;         // tokens accepted by the last T-column pass
    // MTP speculative decoding (BONSAI_MTP)
    unsigned long long bestm[4]; // per-column argmax keys of the MTP head
    uint32_t amax[4];      // trunk argmax per column of the current pass
    uint32_t nxt[4];       // token after each column (prompt token inside the prompt, else amax)
    // token arrays: device memory of max_ctx + 16 entries each, allocated by the host (no compile-time context limit)
    uint32_t *prompt;
    uint32_t *out;         // out[pos] = token chosen after position pos
    uint32_t pend;         // 27B MTP (mtp27_kernels.cuh): the last pass's draft column was accepted, its DeltaNet update is pending
    uint32_t pad_;
};
#define NRING 5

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

// Trimmed output head (BONSAI_HEAD_VOCAB, the *_h argmax kernels): logical rows [0, split) are token ids
// [0, split), rows from split on are ids tail0, tail0+1, ... (the special tokens at the end of the vocab).
// Loads and the reported token id both use the mapped row. Default split = no mapping.
__device__ __forceinline__ int head_row(int r, int split, int tail0) { return r < split ? r : tail0 + (r - split); }

// y[r] (+)= W[r,:] . x for R rows per warp, 4 warps per CTA; lanes stride over 64-blocks
template <int R, int MODE, bool HM = false>   // MODE 0: y = Wx, 1: y += Wx, 2: argmax of Wx into ((State *)y)->best; HM: head_row map
__device__ __forceinline__ void gemv_q2(const uint4 *qs, const __half *d, const int4 *xq, const float2 *xf,
                                        float *y, int rows, int K, int split = 0, int tail0 = 0) {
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
            if (HM) row = head_row(row, split, tail0);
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
        if (lane == 0 && row0 + r < rows) {
            if (MODE == 0) y[row0 + r] = a;
            else if (MODE == 1) y[row0 + r] += a;
            else {
                uint32_t u = __float_as_uint(a);
                u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                atomicMax(&((State *)y)->best, ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)(HM ? head_row(row0 + r, split, tail0) : row0 + r)));
            }
        }
    }
}
#define GEMV_Q2(NAME, R, MODE) \
extern "C" __global__ void __launch_bounds__(128) NAME(const uint4 *qs, const __half *d, const int4 *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_q2<R, MODE>(qs, d, xq, xf, y, rows, K); }
GEMV_Q2(k_q2_r1, 1, 0)
GEMV_Q2(k_q2_r2, 2, 0)
GEMV_Q2(k_q2_r4, 4, 0)
GEMV_Q2(k_q2_add, 4, 1)
GEMV_Q2(k_q2_argmax, 4, 2)
extern "C" __global__ void __launch_bounds__(128) k_q2_argmax_h(const uint4 *qs, const __half *d, const int4 *xq, const float2 *xf, float *y, int rows, int K,
                                                               int split, int tail0)
{ gemv_q2<4, 2, true>(qs, d, xq, xf, y, rows, K, split, tail0); }
GEMV_Q2(k_q2_add_r2, 2, 1)   // hetero audit: the y += Wx projections (rows = D) at 4 rows/warp run in
GEMV_Q2(k_q2_add_r1, 1, 1)   // 1.6 waves of 256 CTAs; fewer rows per warp = more, shorter CTAs

// NC-column version for speculative verify: y[c][r] (+)= W[r,:] . x_c for c < NC, one weight read.
// Column c's activation is at xq + c*K bytes / xf + c*K/32 float2; its output at y + c*rows.
#define GQ2C_BODY \
        uint4 w[R]; float dw[R]; \
        _Pragma("unroll") \
        for (int r = 0; r < R; r++) { \
            int row = min(row0 + r, rows - 1); \
            if (HM) row = head_row(row, split, tail0); \
            w[r] = __ldg(qs + (size_t)row * nb + b); \
            dw[r] = __half2float(__ldg(d + (size_t)row * nb + b)); \
        } \
        _Pragma("unroll") \
        for (int c = 0; c < NC; c++) { \
            const int4 *xq = (const int4 *)(xq8 + (size_t)c * K); \
            const float2 *f = xf + (size_t)c * (K / 32); \
            int4 x0 = xq[b * 4], x1 = xq[b * 4 + 1], x2 = xq[b * 4 + 2], x3 = xq[b * 4 + 3]; \
            float2 f0 = f[b * 2], f1 = f[b * 2 + 1]; \
            _Pragma("unroll") \
            for (int r = 0; r < R; r++) { \
                int s0 = dot16(w[r].y, x1, dot16(w[r].x, x0, 0)); \
                int s1 = dot16(w[r].w, x3, dot16(w[r].z, x2, 0)); \
                acc[c][r] += dw[r] * (f0.x * (float)s0 - f0.y + f1.x * (float)s1 - f1.y); \
            } \
        }
// UNR (tune thread, decode GEMV audit): 0 = the compiler's choice of unrolling for the block loop (the
// default), 1 / 2 = #pragma unroll 1 / 2 there (measured statically: more registers, not fewer; unused).
// WAIT (tune thread, BONSAI_PREP_CHAIN): the launch follows its prep kernel with no WAIT_FOR_IDLE between them.
// Each warp first prefetches its rows' weights into L2, then the CTA waits for the prep CTAs' flags
// (wf[i] == *epoch, i < nw; see k_prep_cols3_sig). The activations are read through L1 as in the plain
// kernel: run 8 read them with ld.global.cg and decode fell to 0.75x (every CTA re-reads x for each row
// group, so L1 hits matter more than the weight stream). L1 cannot hold stale x: the launch invalidates it
// and no CTA of this kernel loads x before the flags are set. Arithmetic unchanged: y bit-identical.
template <int R, int NC, int MODE, bool HM = false, int UNR = 0, bool WAIT = false>
__device__ __forceinline__ void gemv_q2_cols(const uint4 *qs, const __half *d, const int8_t *xq8, const float2 *xf,
                                             float *y, int rows, int K, int split = 0, int tail0 = 0,
                                             const unsigned *epoch = nullptr, const unsigned *wf = nullptr, int nw = 0, int l2pf = 1) {
    int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    int lane = threadIdx.x & 31;
    if (!WAIT && row0 >= rows) return;
    int nb = K / 64;
    if (WAIT) {
        if (l2pf && row0 < rows)
            #pragma unroll
            for (int r = 0; r < R; r++) {
                int row = min(row0 + r, rows - 1);
                for (int b = lane; b < nb; b += 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(qs + (size_t)row * nb + b));
            }
        if ((int)threadIdx.x < nw) {
            unsigned e = *(volatile const unsigned *)epoch;
            long long t0 = clock64();   // safety: give up after ~2 s (wrong output, caught by the checks) rather than hang the GPU
            while (*(volatile const unsigned *)(wf + threadIdx.x) != e && clock64() - t0 < 3000000000ll) { }
        }
        __syncthreads();
        if (row0 >= rows) return;
    }
    float acc[NC][R];
    #pragma unroll
    for (int c = 0; c < NC; c++)
        #pragma unroll
        for (int r = 0; r < R; r++) acc[c][r] = 0.f;
    if (UNR == 1) {
        #pragma unroll 1
        for (int b = lane; b < nb; b += 32) { GQ2C_BODY }
    } else if (UNR == 2) {
        #pragma unroll 2
        for (int b = lane; b < nb; b += 32) { GQ2C_BODY }
    } else {
        for (int b = lane; b < nb; b += 32) { GQ2C_BODY }
    }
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
                    unsigned long long *b = MODE == 2 ? ((State *)y)->bestc : ((State *)y)->bestm;   // 3: MTP head
                    atomicMax(&b[c], ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)(HM ? head_row(row0 + r, split, tail0) : row0 + r)));
                }
            }
        }
}
#define GEMV_Q2C(NAME, R, NC, MODE) \
extern "C" __global__ void __launch_bounds__(128) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_q2_cols<R, NC, MODE>(qs, d, xq, xf, y, rows, K); }
GEMV_Q2C(k_q2c1_r4, 4, 1, 0)
GEMV_Q2C(k_q2c2_r4, 4, 2, 0)
GEMV_Q2C(k_q2c3_r4, 4, 3, 0)
GEMV_Q2C(k_q2c3_r2, 2, 3, 0)
GEMV_Q2C(k_q2c4_r2, 2, 4, 0)
// engine T-column variants: k_q2c{T}_{set,add,arg}
GEMV_Q2C(k_q2c2_set, 4, 2, 0) GEMV_Q2C(k_q2c2_add, 4, 2, 1) GEMV_Q2C(k_q2c2_arg, 4, 2, 2)
GEMV_Q2C(k_q2c3_set, 4, 3, 0) GEMV_Q2C(k_q2c3_add, 4, 3, 1) GEMV_Q2C(k_q2c3_arg, 4, 3, 2)
GEMV_Q2C(k_q2c4_set, 4, 4, 0) GEMV_Q2C(k_q2c4_add, 4, 4, 1) GEMV_Q2C(k_q2c4_arg, 4, 4, 2)
GEMV_Q2C(k_q2c1_set, 4, 1, 0) GEMV_Q2C(k_q2c1_add, 4, 1, 1) GEMV_Q2C(k_q2c1_arg, 4, 1, 2)
// MTP head argmax per column into State.bestm
GEMV_Q2C(k_q2c1_argm, 4, 1, 3) GEMV_Q2C(k_q2c2_argm, 4, 2, 3) GEMV_Q2C(k_q2c3_argm, 4, 3, 3)
// the same argmaxes over a trimmed head (BONSAI_HEAD_VOCAB / BONSAI_DRAFT_VOCAB): two extra parameters, see head_row
#define GEMV_Q2CH(NAME, R, NC, MODE) \
extern "C" __global__ void __launch_bounds__(128) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K, \
                                                      int split, int tail0) \
{ gemv_q2_cols<R, NC, MODE, true>(qs, d, xq, xf, y, rows, K, split, tail0); }
GEMV_Q2CH(k_q2c1_arg_h, 4, 1, 2) GEMV_Q2CH(k_q2c2_arg_h, 4, 2, 2) GEMV_Q2CH(k_q2c3_arg_h, 4, 3, 2) GEMV_Q2CH(k_q2c4_arg_h, 4, 4, 2)
GEMV_Q2CH(k_q2c1_argm_h, 4, 1, 3) GEMV_Q2CH(k_q2c2_argm_h, 4, 2, 3) GEMV_Q2CH(k_q2c3_argm_h, 4, 3, 3)

// ---------------------------------------------------------------------------------------------
// Q8_0 (MTP layer, not Hadamard-folded). Repacked per row: qs [rows][K] int8 (32 bytes = 2 x int4 per
// 32-block), d [rows][K/32] fp16. Activations: plain (unpermuted) int8 per 32-block + float scale.
template <int R, int NC, int MODE>   // MODE 0: y = Wx, 1: y += Wx; column c: xq + c*K, xs + c*K/32, y + c*rows
__device__ __forceinline__ void gemv_q8_cols(const int4 *qs, const __half *d, const int8_t *xq8, const float *xs,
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
        int4 w0[R], w1[R]; float dw[R];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            int row = min(row0 + r, rows - 1);
            w0[r] = __ldg(qs + ((size_t)row * nb + b) * 2);
            w1[r] = __ldg(qs + ((size_t)row * nb + b) * 2 + 1);
            dw[r] = __half2float(__ldg(d + (size_t)row * nb + b));
        }
        #pragma unroll
        for (int c = 0; c < NC; c++) {
            const int4 *xq = (const int4 *)(xq8 + (size_t)c * K);
            int4 x0 = xq[b * 2], x1 = xq[b * 2 + 1];
            float dx = xs[(size_t)c * nb + b];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                int s = __dp4a(w0[r].x, x0.x, 0); s = __dp4a(w0[r].y, x0.y, s); s = __dp4a(w0[r].z, x0.z, s); s = __dp4a(w0[r].w, x0.w, s);
                s = __dp4a(w1[r].x, x1.x, s); s = __dp4a(w1[r].y, x1.y, s); s = __dp4a(w1[r].z, x1.z, s); s = __dp4a(w1[r].w, x1.w, s);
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
#define GEMV_Q8C(NAME, R, NC, MODE) \
extern "C" __global__ void __launch_bounds__(128) NAME(const int4 *qs, const __half *d, const int8_t *xq, const float *xs, float *y, int rows, int K) \
{ gemv_q8_cols<R, NC, MODE>(qs, d, xq, xs, y, rows, K); }
GEMV_Q8C(k_q8c1_set, 2, 1, 0) GEMV_Q8C(k_q8c1_add, 2, 1, 1)
GEMV_Q8C(k_q8c2_set, 2, 2, 0) GEMV_Q8C(k_q8c2_add, 2, 2, 1)
GEMV_Q8C(k_q8c3_set, 2, 3, 0) GEMV_Q8C(k_q8c3_add, 2, 3, 1)
GEMV_Q8C(k_q8c4_set, 2, 4, 0)   // serve-mode prefill: MTP KV for 4 prompt columns

// bulk copy (staging -> final weights), 16 bytes per thread
extern "C" __global__ void __launch_bounds__(256) k_copy(const int4 *src, int4 *dst, unsigned long long n16) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (; i < n16; i += stride) dst[i] = src[i];
}

// ---------------------------------------------------------------------------------------------
// Qwen3.5 decode kernels. Sizes assumed: chunk <= 4096 floats per CTA, head dims 128 (DeltaNet)
// and 256 (attention). All launches are 1-D.

__device__ __forceinline__ float block_sum(float v, float *red) {   // red: >= 32 floats; all threads call
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float t = lane < nw ? red[lane] : 0.f;
    return warp_sum(t);
}

__device__ __forceinline__ void quant_store(float v, int e, int8_t *xq, float2 *xf) {   // one warp = one 32-block
    float amax = warp_max(fabsf(v));
    float dq = amax / 127.f;
    float inv = dq > 0.f ? 1.f / dq : 0.f;
    int q = __float2int_rn(v * inv);
    int s = warp_sum_i(q);
    int i = e & 15;
    xq[(e & ~15) + (i & 3) * 4 + (i >> 2)] = (int8_t)q;
    if ((e & 31) == 0) xf[e / 32] = make_float2(dq, dq * (float)s);
}

// in-place normalized Walsh-Hadamard transform of each B-block of s[0..chunk) (chunk % B == 0)
__device__ __forceinline__ void fwht_shared(float *s, int chunk, int B) {
    for (int h = 1; h < B; h <<= 1) {
        for (int p = threadIdx.x; p < chunk / 2; p += blockDim.x) {
            int j = (p / h) * 2 * h + p % h;
            float a = s[j], b = s[j + h];
            s[j] = a + b; s[j + h] = a - b;
        }
        __syncthreads();
    }
}

// Input prep for a Hadamard-folded Q2_0 matmul: v = x (or silu(x[i]) * x[n + i] when swiglu),
// optionally v = rmsnorm(v) * w (then gridDim must be 1 and chunk == n; hn gets this v),
// then v = H(signs * v) per B-block (B = 0: no transform), then int8-quantize (permuted) into xq/xf.
// grid = n / chunk, block = 1024.
extern "C" __global__ void __launch_bounds__(1024) k_prep(const float *x, const float *w, const float *signs,
        int8_t *xq, float2 *xf, float *hn, int n, int chunk, int B, float eps, int swiglu) {
    __shared__ float s[4096];
    __shared__ float red[32];
    int c0 = blockIdx.x * chunk, t = threadIdx.x;
    float ss = 0.f;
    for (int i = t; i < chunk; i += blockDim.x) {
        float v;
        if (swiglu) { float g = x[c0 + i], u = x[n + c0 + i]; v = g / (1.f + __expf(-g)) * u; }
        else v = x[c0 + i];
        s[i] = v; ss += v * v;
    }
    if (w) {
        float r = rsqrtf(block_sum(ss, red) / n + eps);
        for (int i = t; i < chunk; i += blockDim.x) {
            float v = s[i] * r * w[c0 + i];
            s[i] = v;
            if (hn) hn[c0 + i] = v;
        }
    }
    float scale = 1.f;
    if (B) {
        if (signs) for (int i = t; i < chunk; i += blockDim.x) s[i] *= signs[c0 + i];
        __syncthreads();
        fwht_shared(s, chunk, B);
        scale = rsqrtf((float)B);
    }
    __syncthreads();
    int wi = t >> 5, lane = t & 31;
    for (int blk = wi; blk < chunk / 32; blk += blockDim.x >> 5)
        quant_store(s[blk * 32 + lane] * scale, c0 + blk * 32 + lane, xq, xf);
}

// k_prep2: the same result as k_prep for a Hadamard block that is the whole chunk (B == chunk, a power of
// two from 1024 to 4096), spread over G CTAs per chunk instead of one (hetero GPU audit: k_prep was 12% of
// a 9B token, 129 launches x 16 us on 1-3 CTAs). With B = R x 64 and index k = k1 * 64 + k0,
// H_B = H_R (x) H_64, so every CTA does the 64-point transforms of all R rows (cheap, warp shuffles, no
// block syncs), then only its R/G output rows k1 as direct R-term sums, and quantizes those outputs.
// Each CTA also recomputes the RMSNorm sum (n == chunk when w != 0) and writes its share of hn.
// grid = (n / chunk) * G, block = 1024, needs R % G == 0. Sums are in a different order from k_prep,
// so results agree to float rounding, not bit for bit.
__device__ __forceinline__ void prep2_body(const float *x, const float *w, const float *signs,
        int8_t *xq, float2 *xf, float *hn, int n, int chunk, int B, float eps, int swiglu, int G, float *s, float *red) {
    int ci = blockIdx.x / G, g = blockIdx.x % G;
    int c0 = ci * chunk, t = threadIdx.x;
    float ss = 0.f;
    for (int i = t; i < chunk; i += blockDim.x) {
        float v;
        if (swiglu) { float gt = x[c0 + i], u = x[n + c0 + i]; v = gt / (1.f + __expf(-gt)) * u; }
        else v = x[c0 + i];
        s[i] = v; ss += v * v;
    }
    float r = 1.f;
    if (w) r = rsqrtf(block_sum(ss, red) / n + eps);   // block_sum syncs
    int per = chunk / G;
    for (int i = t; i < chunk; i += blockDim.x) {
        float v = s[i];
        if (w) { v = v * r * w[c0 + i]; if (hn && i / per == g) hn[c0 + i] = v; }
        if (signs) v *= signs[c0 + i];
        s[i] = v;
    }
    __syncthreads();
    int R = B / 64, lane = t & 31, nw = blockDim.x >> 5;
    for (int row = t >> 5; row < R; row += nw) {     // 64-point FWHT of each row, two values per lane
        float a = s[row * 64 + lane], b = s[row * 64 + 32 + lane];
        float a2 = a + b, b2 = a - b; a = a2; b = b2;
        #pragma unroll
        for (int h = 16; h > 0; h >>= 1) {
            float pa = __shfl_xor_sync(0xffffffffu, a, h), pb = __shfl_xor_sync(0xffffffffu, b, h);
            a = (lane & h) ? pa - a : a + pa;
            b = (lane & h) ? pb - b : b + pb;
        }
        s[row * 64 + lane] = a; s[row * 64 + 32 + lane] = b;
    }
    __syncthreads();
    float scale = rsqrtf((float)B);
    int k1_0 = g * (R / G);
    for (int o = t; o < per; o += blockDim.x) {       // per % 32 == 0: whole warps stay together
        int k1 = k1_0 + o / 64, k0 = o % 64;
        float acc = 0.f;
        for (int j1 = 0; j1 < R; j1++) {
            float v = s[j1 * 64 + k0];
            acc += (__popc(k1 & j1) & 1) ? -v : v;
        }
        quant_store(acc * scale, c0 + k1 * 64 + k0, xq, xf);
    }
}
extern "C" __global__ void __launch_bounds__(1024) k_prep2(const float *x, const float *w, const float *signs,
        int8_t *xq, float2 *xf, float *hn, int n, int chunk, int B, float eps, int swiglu, int G) {
    __shared__ float s[4096];
    __shared__ float red[32];
    prep2_body(x, w, signs, xq, xf, hn, n, chunk, B, eps, swiglu, G, s, red);
}
// column version (drop-in for k_prep_cols plus G): grid = ((n / chunk) * G, columns), block 1024
extern "C" __global__ void __launch_bounds__(1024) k_prep_cols2(const float *x, int in_stride, const float *w, const float *signs,
        int8_t *xq, float2 *xf, float *hn, int n, int chunk, int B, float eps, int swiglu, int G) {
    __shared__ float s[4096];
    __shared__ float red[32];
    int c = blockIdx.y;
    x += (size_t)c * in_stride; xq += (size_t)c * n; xf += (size_t)c * (n / 32); if (hn) hn += (size_t)c * n;
    prep2_body(x, w, signs, xq, xf, hn, n, chunk, B, eps, swiglu, G, s, red);
}

// x = embedding row of st->token (Q2_0 repacked), then for a Hadamard-latent table x = signs * H(x).
// grid 1, block 1024; n <= 4096
extern "C" __global__ void __launch_bounds__(1024) k_embed_q2(const State *st, const uint8_t *qs, const __half *d,
        const float *signs, float *x, int n, int B) {
    __shared__ float s[8192];   // n <= 8192 (27B: D 5120)
    uint32_t tok = st->token;
    const uint8_t *row = qs + (size_t)tok * (n / 4);
    const __half *rd = d + (size_t)tok * (n / 64);
    for (int e = threadIdx.x; e < n; e += blockDim.x) {
        int b = e / 64, j = e % 64;
        int c = (row[b * 16 + j / 4] >> (2 * (j % 4))) & 3;
        s[e] = (float)(c - 1) * __half2float(rd[b]);
    }
    __syncthreads();
    float scale = 1.f;
    if (B) { fwht_shared(s, n, B); scale = rsqrtf((float)B); }
    for (int e = threadIdx.x; e < n; e += blockDim.x) x[e] = s[e] * scale * (B && signs ? signs[e] : 1.f);
}

// causal depthwise conv, kernel 4: out = silu(st0*w0 + st1*w1 + st2*w2 + in*w3), state shifts.
// st is [3][C] (oldest first), cw is [C][4]. grid C/256, block 256
extern "C" __global__ void __launch_bounds__(256) k_conv(const float *in, float *st, const float *cw, float *out, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float4 w = ((const float4 *)cw)[c];
    float s0 = st[c], s1 = st[C + c], s2 = st[2 * C + c], v = in[c];
    float a = s0 * w.x + s1 * w.y + s2 * w.z + v * w.w;
    out[c] = a / (1.f + __expf(-a));
    st[c] = s1; st[C + c] = s2; st[2 * C + c] = v;
}

// Gated DeltaNet step for one value head per CTA (grid = n_vh, block 512; head dims 128).
// conv = [q (nk*128) | k (nk*128) | v (nvh*128)] after conv+silu; hn = normed layer input (beta/alpha
// are F32 projections of it); S = [nvh][128 i][128 j]; z = output gate (nvh*128).
// out (grouped head order if grouped) = rmsnorm(q^T S / sqrt(128), nw) * silu(z)
extern "C" __global__ void __launch_bounds__(512) k_delta(const float *conv, const float *hn, const float *wb, const float *wa,
        const float *dt_bias, const float *ssm_a, float *S, const float *z, const float *nw, float *out,
        int D, int nk, int grouped, float eps) {
    __shared__ float sq[128], sk[128], red[4][128], r32[32], sb[2];
    const int HK = 128;
    int h = blockIdx.x, t = threadIdx.x, nvh = gridDim.x;
    int kh = h % nk;
    // beta / alpha projections
    float pb = 0.f, pa = 0.f;
    for (int i = t; i < D; i += blockDim.x) { float v = hn[i]; pb += v * wb[(size_t)h * D + i]; pa += v * wa[(size_t)h * D + i]; }
    pb = block_sum(pb, r32);
    pa = block_sum(pa, r32);
    if (t == 0) {
        float beta = 1.f / (1.f + __expf(-pb));
        float a = pa + dt_bias[h];
        float sp = a > 20.f ? a : log1pf(__expf(a));
        sb[0] = beta; sb[1] = __expf(sp * ssm_a[h]);
    }
    // q, k of key head kh, L2-normalized
    float qv = 0.f, kv = 0.f;
    if (t < HK) { qv = conv[kh * HK + t]; kv = conv[nk * HK + kh * HK + t]; }
    float qs2 = block_sum(qv * qv, r32);
    float ks2 = block_sum(kv * kv, r32);
    if (t < HK) { sq[t] = qv * rsqrtf(qs2 + eps) * rsqrtf((float)HK); sk[t] = kv * rsqrtf(ks2 + eps); }
    __syncthreads();
    float beta = sb[0], eg = sb[1];
    int j = t & 127, g = t >> 7;
    float *Sh = S + (size_t)h * HK * HK;
    float sr[32];
    float part = 0.f;
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) { int i = g * 32 + ii; float v = Sh[i * HK + j] * eg; sr[ii] = v; part += sk[i] * v; }
    red[g][j] = part;
    __syncthreads();
    float vj = conv[2 * nk * HK + h * HK + j];
    float delta = (vj - (red[0][j] + red[1][j] + red[2][j] + red[3][j])) * beta;
    __syncthreads();
    part = 0.f;
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) { int i = g * 32 + ii; float v = sr[ii] + sk[i] * delta; Sh[i * HK + j] = v; part += sq[i] * v; }
    red[g][j] = part;
    __syncthreads();
    float o = (t < HK) ? red[0][j] + red[1][j] + red[2][j] + red[3][j] : 0.f;
    float os2 = block_sum(o * o, r32);
    if (t < HK) {
        float zz = z[h * HK + j];
        float r = o * rsqrtf(os2 / HK + eps) * nw[j] * (zz / (1.f + __expf(-zz)));
        int dst = h;
        if (grouped) { int rep = nvh / nk; dst = kh * rep + h / nk; }
        out[dst * HK + j] = r;
    }
}

// gated attention prep: per-head RMSNorm of q and k, NeoX RoPE on the first n_rot dims, k/v into the
// cache at pos. qkv = [H x (q 256 | gate 256)] [KV x k 256] [KV x v 256]. grid H + KV, block 256
extern "C" __global__ void __launch_bounds__(256) k_qk_rope256(const State *st, const float *qkv, const float *qn, const float *kn,
        float *q, float *kc, float *vc, int H, int KV, int n_rot, float eps, float theta) {
    __shared__ float buf[256], r32[32];
    const int HD = 256;
    int h = blockIdx.x, t = threadIdx.x;
    uint32_t pos = st->pos;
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
        float ang = (float)pos * powf(theta, -2.f * i / n_rot), c, s;
        sincosf(ang, &s, &c);
        o = t < half ? buf[t] * c - buf[t + half] * s : buf[t] * c + buf[t - half] * s;
    }
    if (isq) q[h * HD + t] = o;
    else {
        size_t base = ((size_t)pos * KV + kh) * HD;
        kc[base + t] = o;
        vc[base + t] = qkv[H * 2 * HD + KV * HD + kh * HD + t];
    }
}

// attention for one query head per CTA (block 256 = head dim), positions 0..pos, output * sigmoid(gate)
extern "C" __global__ void __launch_bounds__(256) k_attn256(const State *st, const float *q, const float *qkv, const float *kc,
        const float *vc, float *out, int H, int KV) {
    extern __shared__ float sc[];
    __shared__ float r32[32];
    const int HD = 256;
    int h = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    int kh = h / (H / KV);
    int n = st->pos + 1;
    const float4 *qh = (const float4 *)(q + h * HD);
    float4 q0 = qh[lane], q1 = qh[lane + 32];
    const float scale = rsqrtf((float)HD);
    for (int j = w; j < n; j += nw) {
        const float4 *kp = (const float4 *)(kc + ((size_t)j * KV + kh) * HD);
        float4 k0 = kp[lane], k1 = kp[lane + 32];
        float s = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w + q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w;
        s = warp_sum(s);
        if (lane == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float m = -1e30f;
    for (int j = t; j < n; j += blockDim.x) m = fmaxf(m, sc[j]);
    m = warp_max(m);
    if (lane == 0) r32[w] = m;
    __syncthreads();
    m = -1e30f;
    for (int i = 0; i < nw; i++) m = fmaxf(m, r32[i]);
    float sum = 0.f;
    for (int j = t; j < n; j += blockDim.x) { float e = __expf(sc[j] - m); sc[j] = e; sum += e; }
    sum = block_sum(sum, r32);   // syncs, so sc is complete
    float acc = 0.f;
    for (int j = 0; j < n; j++) acc += sc[j] * vc[((size_t)j * KV + kh) * HD + t];
    float gt = qkv[h * 2 * HD + HD + t];
    out[h * HD + t] = acc / sum / (1.f + __expf(-gt));
}

// pick the next token (forced from the prompt during prefill), advance pos, reset argmax
extern "C" __global__ void k_finalize(State *st, uint32_t *host_out) {
    if (threadIdx.x != 0) return;
    uint32_t pos = st->pos;
    uint32_t idx = 0xffffffffu - (uint32_t)(st->best & 0xffffffffu);
    st->out[pos] = idx;
    host_out[pos] = idx;
    uint32_t next = (pos + 1 < st->n_prompt) ? st->prompt[pos + 1] : idx;
    st->token = next;
    st->pos = pos + 1;
    st->best = 0;
}

// ---------------------------------------------------------------------------------------------
// T-column (multi-token) path: column c = blockIdx.y works on token st->vtok[c] at position
// st->pos + c. DeltaNet and conv state live in NRING slots: a pass reads slot st->ring and writes
// the state after its column t into slot (ring + 1 + t) % NRING, so accepting k tokens is just
// ring = (ring + k) % NRING (k_accept) with no copying, and rejected columns are never read.

// toks: the column tokens (State.vtok for the trunk, State.nxt / vtok+1 for the MTP layer)
extern "C" __global__ void __launch_bounds__(1024) k_embed_cols(const uint32_t *toks, const uint8_t *qs, const __half *d,
        const float *signs, float *x, int n, int B) {
    __shared__ float s[4096];
    int c = blockIdx.y;
    uint32_t tok = toks[c];
    const uint8_t *row = qs + (size_t)tok * (n / 4);
    const __half *rd = d + (size_t)tok * (n / 64);
    for (int e = threadIdx.x; e < n; e += blockDim.x) {
        int b = e / 64, j = e % 64;
        int q = (row[b * 16 + j / 4] >> (2 * (j % 4))) & 3;
        s[e] = (float)(q - 1) * __half2float(rd[b]);
    }
    __syncthreads();
    float scale = 1.f;
    if (B) { fwht_shared(s, n, B); scale = rsqrtf((float)B); }
    for (int e = threadIdx.x; e < n; e += blockDim.x) x[(size_t)c * n + e] = s[e] * scale * (B && signs ? signs[e] : 1.f);
}

// k_prep for column blockIdx.y: input at x + c*in_stride (swiglu: gate there, up at +n),
// outputs at xq + c*n, xf + c*n/32, hn + c*n
extern "C" __global__ void __launch_bounds__(1024) k_prep_cols(const float *x, int in_stride, const float *w, const float *signs,
        int8_t *xq, float2 *xf, float *hn, int n, int chunk, int B, float eps, int swiglu) {
    __shared__ float s[4096];
    __shared__ float red[32];
    int c = blockIdx.y;
    x += (size_t)c * in_stride; xq += (size_t)c * n; xf += (size_t)c * (n / 32); if (hn) hn += (size_t)c * n;
    int c0 = blockIdx.x * chunk, t = threadIdx.x;
    float ss = 0.f;
    for (int i = t; i < chunk; i += blockDim.x) {
        float v;
        if (swiglu) { float g = x[c0 + i], u = x[n + c0 + i]; v = g / (1.f + __expf(-g)) * u; }
        else v = x[c0 + i];
        s[i] = v; ss += v * v;
    }
    if (w) {
        float r = rsqrtf(block_sum(ss, red) / n + eps);
        for (int i = t; i < chunk; i += blockDim.x) {
            float v = s[i] * r * w[c0 + i];
            s[i] = v;
            if (hn) hn[c0 + i] = v;
        }
    }
    float scale = 1.f;
    if (B) {
        if (signs) for (int i = t; i < chunk; i += blockDim.x) s[i] *= signs[c0 + i];
        __syncthreads();
        fwht_shared(s, chunk, B);
        scale = rsqrtf((float)B);
    }
    __syncthreads();
    int wi = t >> 5, lane = t & 31;
    for (int blk = wi; blk < chunk / 32; blk += blockDim.x >> 5)
        quant_store(s[blk * 32 + lane] * scale, c0 + blk * 32 + lane, xq, xf);
}

// conv over T tokens: in column t at in + t*in_stride; state slots [NRING][3][C]; out [T][C]
extern "C" __global__ void __launch_bounds__(256) k_conv_cols(const State *st, const float *in, int in_stride, float *slots,
        const float *cw, float *out, int C, int T) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    uint32_t cur = st->ring;
    const float *sp = slots + (size_t)cur * 3 * C;
    float4 w = ((const float4 *)cw)[ch];
    float s0 = sp[ch], s1 = sp[C + ch], s2 = sp[2 * C + ch];
    for (int t = 0; t < T; t++) {
        float v = in[(size_t)t * in_stride + ch];
        float a = s0 * w.x + s1 * w.y + s2 * w.z + v * w.w;
        out[(size_t)t * C + ch] = a / (1.f + __expf(-a));
        s0 = s1; s1 = s2; s2 = v;
        float *dp = slots + (size_t)((cur + 1 + t) % NRING) * 3 * C;
        dp[ch] = s0; dp[C + ch] = s1; dp[2 * C + ch] = s2;
    }
}

// Gated DeltaNet over T tokens for one value head per CTA (grid nvh, block 512). Column t inputs:
// conv + t*CC, hn + t*D, z = zbase + t*z_stride; output out + t*DIN (grouped order if grouped).
// S slots: [NRING][nvh][128][128]; the state after column t goes to slot (ring+1+t) % NRING.
extern "C" __global__ void __launch_bounds__(512) k_delta_cols(const State *st, const float *conv, int CC, const float *hn,
        const float *wb, const float *wa, const float *dt_bias, const float *ssm_a, float *Sslots, const float *zbase,
        int z_stride, const float *nw, float *out, int D, int nk, int grouped, float eps, int T) {
    __shared__ float sq[128], sk[128], red[4][128], r32[32], sb[2];
    const int HK = 128;
    int h = blockIdx.x, t = threadIdx.x, nvh = gridDim.x;
    int kh = h % nk, j = t & 127, g = t >> 7;
    int DIN = nvh * HK;
    uint32_t cur = st->ring;
    size_t slot_sz = (size_t)nvh * HK * HK;
    const float *S0 = Sslots + cur * slot_sz + (size_t)h * HK * HK;
    float sr[32];
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) sr[ii] = S0[(g * 32 + ii) * HK + j];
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

// gated attention prep for column blockIdx.y at position st->pos + c; qkv column stride qkv_stride
// KV cache element: float, or __half (server, BONSAI_KV=16: half the memory and the attention reads)
__device__ __forceinline__ void kv_put(float *p, float v) { *p = v; }
__device__ __forceinline__ void kv_put(__half *p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ float kv_get(const float *p) { return *p; }
__device__ __forceinline__ float kv_get(const __half *p) { return __half2float(*p); }
__device__ __forceinline__ float4 kv_get4(const float *p) { return *(const float4 *)p; }
__device__ __forceinline__ float4 kv_get4(const __half *p) {
    uint2 u = *(const uint2 *)p; float2 a = __half22float2(*(const __half2 *)&u.x), b = __half22float2(*(const __half2 *)&u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
template <typename KT>
__device__ __forceinline__ void qk_rope_cols(const State *st, const float *qkv, int qkv_stride, const float *qn,
        const float *kn, float *q, KT *kc, KT *vc, int H, int KV, int n_rot, float eps, float theta, int c,   // c: column (blockIdx.y)
        const uint32_t *bt = nullptr, size_t blk = 0) {   // bt != 0: paged K/V (32-position blocks, blk rows per block)
    __shared__ float buf[256], r32[32];
    const int HD = 256;
    int h = blockIdx.x, t = threadIdx.x;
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
    if (isq) q[(size_t)c * H * HD + h * HD + t] = o;
    else {
        size_t base = bt ? ((size_t)bt[pos >> 5] * blk + (size_t)((pos & 31) * KV + kh)) * HD : ((size_t)pos * KV + kh) * HD;
        kv_put(kc + base + t, o);
        kv_put(vc + base + t, qkv[H * 2 * HD + KV * HD + kh * HD + t]);
    }
}
extern "C" __global__ void __launch_bounds__(256) k_qk_rope_cols(const State *st, const float *qkv, int qkv_stride, const float *qn,
        const float *kn, float *q, float *kc, float *vc, int H, int KV, int n_rot, float eps, float theta)
{ qk_rope_cols<float>(st, qkv, qkv_stride, qn, kn, q, kc, vc, H, KV, n_rot, eps, theta, blockIdx.y); }
extern "C" __global__ void __launch_bounds__(256) k_qk_rope_cols_h(const State *st, const float *qkv, int qkv_stride, const float *qn,
        const float *kn, float *q, __half *kc, __half *vc, int H, int KV, int n_rot, float eps, float theta)
{ qk_rope_cols<__half>(st, qkv, qkv_stride, qn, kn, q, kc, vc, H, KV, n_rot, eps, theta, blockIdx.y); }
extern "C" __global__ void __launch_bounds__(256) k_qk_rope_cols_hp(const State *st, const float *qkv, int qkv_stride, const float *qn,
        const float *kn, float *q, __half *kc, __half *vc, int H, int KV, int n_rot, float eps, float theta, const uint32_t *bt, size_t blk)
{ qk_rope_cols<__half>(st, qkv, qkv_stride, qn, kn, q, kc, vc, H, KV, n_rot, eps, theta, blockIdx.y, bt, blk); }

// attention for query head blockIdx.x of column blockIdx.y over positions 0..pos+c, times sigmoid(gate)
extern "C" __global__ void __launch_bounds__(256) k_attn_cols(const State *st, const float *q, const float *qkv, int qkv_stride,
        const float *kc, const float *vc, float *out, int H, int KV) {
    extern __shared__ float sc[];
    __shared__ float r32[32];
    const int HD = 256;
    int h = blockIdx.x, c = blockIdx.y, t = threadIdx.x, w = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    int kh = h / (H / KV);
    int n = st->pos + c + 1;
    const float4 *qh = (const float4 *)(q + (size_t)c * H * HD + h * HD);
    float4 q0 = qh[lane], q1 = qh[lane + 32];
    const float scale = rsqrtf((float)HD);
    for (int j = w; j < n; j += nw) {
        const float4 *kp = (const float4 *)(kc + ((size_t)j * KV + kh) * HD);
        float4 k0 = kp[lane], k1 = kp[lane + 32];
        float s = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w + q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w;
        s = warp_sum(s);
        if (lane == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float m = -1e30f;
    for (int j = t; j < n; j += blockDim.x) m = fmaxf(m, sc[j]);
    m = warp_max(m);
    if (lane == 0) r32[w] = m;
    __syncthreads();
    m = -1e30f;
    for (int i = 0; i < nw; i++) m = fmaxf(m, r32[i]);
    float sum = 0.f;
    for (int j = t; j < n; j += blockDim.x) { float e = __expf(sc[j] - m); sc[j] = e; sum += e; }
    sum = block_sum(sum, r32);
    float acc = 0.f;
    for (int j = 0; j < n; j++) acc += sc[j] * vc[((size_t)j * KV + kh) * HD + t];
    float gt = qkv[(size_t)c * qkv_stride + h * 2 * HD + HD + t];
    out[(size_t)c * H * HD + h * HD + t] = acc / sum / (1.f + __expf(-gt));
}

// After a T-column pass. mode 0 (prefill / teacher-forced): accept all T columns. mode 1 (verify):
// column 0 is the last accepted token, columns 1..T-1 are drafts; accept while draft c == argmax of
// column c-1. Writes the argmax of accepted columns to out/host_out, advances pos and ring, and sets
// vtok[0] for the next pass (the next prompt token while inside the prompt).
extern "C" __global__ void k_accept(State *st, uint32_t *host_out, int T, int mode) {
    if (threadIdx.x != 0) return;
    // no local array here: a per-thread local frame faults (Xid 13 Out Of Range Address) with the
    // driver path's local-memory setup, so the argmaxes go through State.amax
    for (int c = 0; c < T; c++) { st->amax[c] = 0xffffffffu - (uint32_t)(st->bestc[c] & 0xffffffffu); st->bestc[c] = 0; }
    int k = T;
    if (mode == 1) { k = 1; while (k < T && st->vtok[k] == st->amax[k - 1]) k++; }
    uint32_t pos = st->pos;
    for (int c = 0; c < k; c++) { st->out[pos + c] = st->amax[c]; host_out[pos + c] = st->amax[c]; }
    pos += k;
    st->pos = pos; st->nacc = k;
    st->ring = (st->ring + k) % NRING;
    for (int c = 0; c < 4; c++) {
        uint32_t p = pos + c;
        st->vtok[c] = p < st->n_prompt ? st->prompt[p] : (c == 0 ? st->amax[k - 1] : 0);
    }
    st->token = st->vtok[0];
}


// ---------------------------------------------------------------------------------------------
// MTP speculative decoding (BONSAI_MTP). Per pass: trunk over T = 1 + drafts columns -> k_spec_amax
// -> MTP layer over the T columns (pairs (h_c, token after column c), its own KV cache at pos + c)
// -> k_spec_accept (accept, advance, first draft from the MTP head of the last accepted column)
// -> optionally a chained MTP step on (MTP hidden of that column, draft 1) -> k_spec_draft2.

// Q8 activation prep, no Hadamard: v = x (or silu(x[i]) * x[n+i]), optionally rmsnorm(v) * w (then
// gridDim.x must be 1), int8 per 32-block (not permuted) into xq + c*n, scale into xs + c*n/32.
// grid (n/1024 or 1, T), block 1024
extern "C" __global__ void __launch_bounds__(1024) k_q8prep_cols(const float *x, int in_stride, const float *w,
        int8_t *xq, float *xs, int n, float eps, int swiglu) {
    __shared__ float red[32];
    int c = blockIdx.y, t = threadIdx.x;
    x += (size_t)c * in_stride; xq += (size_t)c * n; xs += (size_t)c * (n / 32);
    float r = 1.f;
    if (w) {
        float ss = 0.f;
        for (int i = t; i < n; i += blockDim.x) {
            float v;
            if (swiglu) { float g = x[i], u = x[n + i]; v = g / (1.f + __expf(-g)) * u; } else v = x[i];
            ss += v * v;
        }
        r = rsqrtf(block_sum(ss, red) / n + eps);
    }
    int wi = t >> 5, lane = t & 31;
    for (int blk = blockIdx.x * 32 + wi; blk < n / 32; blk += gridDim.x * 32) {
        int e = blk * 32 + lane;
        float v;
        if (swiglu) { float g = x[e], u = x[n + e]; v = g / (1.f + __expf(-g)) * u; } else v = x[e];
        v *= r * (w ? w[e] : 1.f);
        float amax = warp_max(fabsf(v));
        float dq = amax / 127.f;
        float inv = dq > 0.f ? 1.f / dq : 0.f;
        xq[e] = (int8_t)__float2int_rn(v * inv);
        if (lane == 0) xs[blk] = dq;
    }
}

// cat[c] = [rmsnorm(e[c]) * enorm, rmsnorm(h[c]) * hnorm] (2n floats). grid T, block 1024
extern "C" __global__ void __launch_bounds__(1024) k_mtp_cat(const float *e, const float *h, const float *enorm,
        const float *hnorm, float *cat, int n, float eps) {
    __shared__ float red[32];
    int c = blockIdx.x, t = threadIdx.x;
    e += (size_t)c * n; h += (size_t)c * n; cat += (size_t)c * 2 * n;
    float se = 0.f, sh = 0.f;
    for (int i = t; i < n; i += blockDim.x) { se += e[i] * e[i]; sh += h[i] * h[i]; }
    float re = rsqrtf(block_sum(se, red) / n + eps);
    float rh = rsqrtf(block_sum(sh, red) / n + eps);
    for (int i = t; i < n; i += blockDim.x) { cat[i] = e[i] * re * enorm[i]; cat[n + i] = h[i] * rh * hnorm[i]; }
}

__device__ __forceinline__ uint32_t key_idx(unsigned long long k) { return 0xffffffffu - (uint32_t)(k & 0xffffffffu); }

// trunk argmax per column -> amax; the token that follows each column -> nxt
extern "C" __global__ void k_spec_amax(State *st, int T) {
    if (threadIdx.x != 0) return;
    uint32_t pos = st->pos;
    for (int c = 0; c < T; c++) {
        uint32_t a = key_idx(st->bestc[c]); st->bestc[c] = 0;
        st->amax[c] = a;
        st->nxt[c] = pos + c + 1 < st->n_prompt ? st->prompt[pos + c + 1] : a;
    }
}

// Accept: column c >= 1 holds the right token if it is a prompt token or equals the argmax of column
// c-1. Writes the accepted argmaxes, advances pos and ring, picks the next columns' tokens (prompt or
// draft 1 = MTP head of the last accepted column). host_out[8192] = pos; host_out[8200 + k] counts
// decode passes that accepted k tokens.
extern "C" __global__ void k_spec_accept(State *st, uint32_t *host_out, int T) {
    if (threadIdx.x != 0) return;
    uint32_t pos = st->pos, np = st->n_prompt;
    int k = 1;
    while (k < T && (pos + k < np || st->vtok[k] == st->amax[k - 1])) k++;
    for (int c = 0; c < k; c++) { st->out[pos + c] = st->amax[c]; host_out[pos + c] = st->amax[c]; }
    uint32_t d1 = key_idx(st->bestm[k - 1]);
    for (int c = 0; c < 4; c++) st->bestm[c] = 0;
    if (pos + 1 >= np) host_out[8200 + k]++;
    pos += k;
    st->pos = pos; st->nacc = k;
    st->ring = (st->ring + k) % NRING;
    for (int c = 0; c < 4; c++)
        st->vtok[c] = pos + c < np ? st->prompt[pos + c] : (c == 0 ? st->amax[k - 1] : c == 1 ? d1 : 0);
    st->token = st->vtok[0];
    __threadfence_system();
    host_out[8192] = pos;
}

// dst = row (nacc - 1) of src [T][n] (the MTP hidden of the last accepted column). grid 1, block 1024
extern "C" __global__ void __launch_bounds__(1024) k_pick(const State *st, const float *src, float *dst, int n) {
    const float *row = src + (size_t)(st->nacc - 1) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = row[i];
}

// chained draft: vtok[2] = MTP head argmax of the chain step (unless inside the prompt)
extern "C" __global__ void k_spec_draft2(State *st) {
    if (threadIdx.x != 0) return;
    uint32_t d2 = key_idx(st->bestm[0]);
    for (int c = 0; c < 4; c++) st->bestm[c] = 0;
    if (st->pos + 2 >= st->n_prompt) st->vtok[2] = d2;
}

// ---------------------------------------------------------------------------------------------
// Serve mode (bonsai_serve.c): long contexts, host-side sampling, checkpoints.

// Split ("flash-decoding") attention for long contexts. One CTA per (KV head, chunk of ATT_S positions)
// handles all T columns and the H/KV query heads of that KV head, so K and V are read once per pass.
// Column c attends to positions 0..pos+c. Partials: pml[(c*H + h)*NS + s] = {max, sum},
// pacc[((c*H + h)*NS + s)*256 + d]. k_attn_combine merges them. grid (KV, NS), block 256.
#define ATT_S 256
#define ATT_MAXCG 16
template <typename KT>
__device__ __forceinline__ void attn_split(const State *st, const float *q, const KT *kc,
        const KT *vc, float2 *pml, float *pacc, int H, int KV, int T, int NS) {
    __shared__ float qs[ATT_MAXCG * 256];
    __shared__ float sc[ATT_MAXCG * ATT_S];
    const int HD = 256;
    // blockIdx.y = z * NS + s: chunk s of column group z (columns z*CPG .. +CPG, CPG = ATT_MAXCG / G), so
    // batched prefill passes of up to 16 columns fit the shared buffers; decode passes have one group
    int kvh = blockIdx.x, s = blockIdx.y % NS, t = threadIdx.x, w = t >> 5, lane = t & 31;
    int G = H / KV, cpg = ATT_MAXCG / G, cb = (blockIdx.y / NS) * cpg;
    if (cb >= T) return;
    int ncg = min(cpg, T - cb) * G;
    int pos = st->pos + cb, j0 = s * ATT_S;    // local column c is global column cb + c, at position pos + c
    int nmax = pos + ncg / G;                  // positions 0 .. nmax-1 are needed by this group
    if (j0 >= nmax) return;
    int len = min(ATT_S, nmax - j0);
    const float scale = rsqrtf((float)HD);
    q += (size_t)cb * H * HD; pml += (size_t)cb * H * NS; pacc += (size_t)cb * H * NS * HD;
    for (int i = t; i < ncg * HD; i += blockDim.x) {
        int cg = i / HD, d = i % HD, c = cg / G, g = cg % G;
        qs[i] = q[((size_t)c * H + kvh * G + g) * HD + d] * scale;
    }
    __syncthreads();
    for (int jj = w; jj < len; jj += 8) {
        int j = j0 + jj;
        const KT *kp = kc + ((size_t)j * KV + kvh) * HD;
        float4 k0 = kv_get4(kp + 4 * lane), k1 = kv_get4(kp + 128 + 4 * lane);
        #pragma unroll
        for (int cg = 0; cg < ATT_MAXCG; cg++) {
            if (cg < ncg) {
                const float4 *qh = (const float4 *)(qs + cg * HD);
                float4 a = qh[lane], b = qh[lane + 32];
                float v = a.x * k0.x + a.y * k0.y + a.z * k0.z + a.w * k0.w + b.x * k1.x + b.y * k1.y + b.z * k1.z + b.w * k1.w;
                v = warp_sum(v);
                if (lane == 0) sc[cg * ATT_S + jj] = (j <= pos + cg / G) ? v : -1e30f;
            }
        }
    }
    __syncthreads();
    // per (column, head) softmax pieces over this chunk: one warp per cg
    for (int cg = w; cg < ncg; cg += 8) {
        float m = -1e30f;
        for (int jj = lane; jj < len; jj += 32) m = fmaxf(m, sc[cg * ATT_S + jj]);
        m = warp_max(m);
        float l = 0.f;
        for (int jj = lane; jj < len; jj += 32) { float e = sc[cg * ATT_S + jj] > -1e29f ? __expf(sc[cg * ATT_S + jj] - m) : 0.f; sc[cg * ATT_S + jj] = e; l += e; }
        l = warp_sum(l);
        if (lane == 0) { int c = cg / G, h = kvh * G + cg % G; pml[((size_t)c * H + h) * NS + s] = make_float2(m, l); }
    }
    __syncthreads();
    float acc[ATT_MAXCG];
    #pragma unroll
    for (int cg = 0; cg < ATT_MAXCG; cg++) acc[cg] = 0.f;
    for (int jj = 0; jj < len; jj++) {
        float v = kv_get(vc + ((size_t)(j0 + jj) * KV + kvh) * HD + t);
        #pragma unroll
        for (int cg = 0; cg < ATT_MAXCG; cg++) if (cg < ncg) acc[cg] += sc[cg * ATT_S + jj] * v;
    }
    #pragma unroll
    for (int cg = 0; cg < ATT_MAXCG; cg++)
        if (cg < ncg) { int c = cg / G, h = kvh * G + cg % G; pacc[(((size_t)c * H + h) * NS + s) * HD + t] = acc[cg]; }
}
extern "C" __global__ void __launch_bounds__(256) k_attn_split(const State *st, const float *q, const float *kc,
        const float *vc, float2 *pml, float *pacc, int H, int KV, int T, int NS)
{ attn_split<float>(st, q, kc, vc, pml, pacc, H, KV, T, NS); }
extern "C" __global__ void __launch_bounds__(256) k_attn_split_h(const State *st, const float *q, const __half *kc,
        const __half *vc, float2 *pml, float *pacc, int H, int KV, int T, int NS)
{ attn_split<__half>(st, q, kc, vc, pml, pacc, H, KV, T, NS); }

// merge the split partials of column blockIdx.y, head blockIdx.x; out = attention * sigmoid(gate). block 256
extern "C" __global__ void __launch_bounds__(256) k_attn_combine(const State *st, const float2 *pml, const float *pacc,
        const float *qkv, int qkv_stride, float *out, int H, int NS) {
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
    float gt = qkv[(size_t)c * qkv_stride + h * 2 * HD + HD + t];
    out[(size_t)c * H * HD + h * HD + t] = acc / L / (1.f + __expf(-gt));
}

// top-K candidates of each 4096-row chunk of the logits, for host-side sampling / constrained decoding.
// logits [T][V]; cand[((c * NB) + b) * K + i] = {logit, idx as float bits}. grid (NB = ceil(V/4096), T), block 1024
extern "C" __global__ void __launch_bounds__(1024) k_topk_partial(const float *logits, int V, int K, float2 *cand) {
    __shared__ float v[4096];
    __shared__ float rv[32]; __shared__ int ri[32];
    int b = blockIdx.x, c = blockIdx.y, t = threadIdx.x, NB = gridDim.x;
    int r0 = b * 4096, n = min(4096, V - r0);
    for (int i = t; i < 4096; i += blockDim.x) v[i] = i < n ? logits[(size_t)c * V + r0 + i] : -3e38f;
    __syncthreads();
    for (int k = 0; k < K; k++) {
        float best = -3e38f; int bi = 0;
        for (int i = t; i < 4096; i += blockDim.x) if (v[i] > best) { best = v[i]; bi = i; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ob = __shfl_xor_sync(0xffffffffu, best, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        if ((t & 31) == 0) { rv[t >> 5] = best; ri[t >> 5] = bi; }
        __syncthreads();
        if (t < 32) {
            best = rv[t]; bi = ri[t];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ob = __shfl_xor_sync(0xffffffffu, best, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
            }
            if (t == 0) {
                cand[((size_t)c * NB + b) * K + k] = make_float2(best, __int_as_float(r0 + bi));
                v[bi] = -3e38f;
            }
        }
        __syncthreads();
    }
}

// serve mode, host-sampled pass: the host's chosen token per column (hostin[c]) replaces the GPU argmax.
// hostin[4] = number of columns the host decided on: columns from there on get an impossible input
// token in vtok, so k_sv_accept rejects them even if the host's last pick equals the next draft.
extern "C" __global__ void k_sv_take(State *st, const uint32_t *hostin, int T) {
    if (threadIdx.x != 0) return;
    uint32_t pos = st->pos, lim = hostin[4];
    for (int c = 0; c < T; c++) {
        uint32_t a = hostin[c]; st->bestc[c] = 0;
        st->amax[c] = a;
        st->nxt[c] = pos + c + 1 < st->n_prompt ? st->prompt[pos + c + 1] : a;
        if (c > 0 && (uint32_t)c >= lim && pos + c >= st->n_prompt) st->vtok[c] = 0xfffffffeu;
    }
}

// serve mode accept (k_spec_accept without host_out): info[0] = pos before, [1] = k accepted, [2] = new pos,
// [3] = ring before, [4..4+T) = amax of the columns, [8..12) = vtok of the next pass, [12] = sequence number
extern "C" __global__ void k_sv_accept(State *st, uint32_t *info, int T, int nd) {
    if (threadIdx.x != 0) return;
    uint32_t pos = st->pos, np = st->n_prompt;
    int k = 1;
    while (k < T && (pos + k < np || st->vtok[k] == st->amax[k - 1])) k++;
    uint32_t d1 = nd ? key_idx(st->bestm[nd == 2 ? 0 : k - 1]) : 0;   // nd 2: draft head ran on the picked column only (k_pick_q)
    for (int c = 0; c < 4; c++) st->bestm[c] = 0;
    info[0] = pos; info[1] = k; info[3] = st->ring;
    for (int c = 0; c < T; c++) { info[4 + c] = st->amax[c]; st->out[pos + c] = st->amax[c]; }
    pos += k;
    st->pos = pos; st->nacc = k;
    st->ring = (st->ring + k) % NRING;
    for (int c = 0; c < 4; c++)
        st->vtok[c] = pos + c < np ? st->prompt[pos + c] : (c == 0 ? st->amax[k - 1] : c == 1 ? d1 : 0);
    st->token = st->vtok[0];
    info[2] = pos;
    for (int c = 0; c < 4; c++) info[8 + c] = st->vtok[c];
    __threadfence_system();
    info[12]++;
}

// serve mode, after a batched prefill pass (prefill_build.h, state updated in place in ring slot st->ring):
// pos += n, next pass inputs from the prompt; ring unchanged. report: info as k_sv_accept ([0] pos before,
// [1] n, [2] new pos, [3] ring, [8..12) vtok) and info[12]++
extern "C" __global__ void k_sv_pf_adv(State *st, uint32_t *info, int n, int report) {
    if (threadIdx.x != 0) return;
    uint32_t p0 = st->pos, pos = p0 + n, np = st->n_prompt;
    st->pos = pos; st->nacc = n; st->best = 0;
    for (int c = 0; c < 4; c++) { st->vtok[c] = pos + c < np ? st->prompt[pos + c] : 0; st->bestc[c] = 0; st->bestm[c] = 0; }
    st->token = st->vtok[0];
    if (!report) return;
    info[0] = pos - (uint32_t)report; info[1] = report; info[2] = pos; info[3] = st->ring;
    for (int c = 0; c < 4; c++) info[8 + c] = st->vtok[c];
    __threadfence_system();
    info[12]++;
}

// serve mode, one-slot recurrent state (bonsai_serve BONSAI_SV_RING=1, the 27B without MTP): the conv state at
// position p lives in slot p & 1 (k_cdelta_ip), so a batched prefill pass, which updates slot st->ring in
// place, must start with ring = pos & 1 (passes are an even number of tokens, so it still holds after them)
extern "C" __global__ void k_sv_ring_par(State *st) { if (threadIdx.x == 0) st->ring = st->pos & 1u; }

// serve mode chained draft (k_spec_draft2 that also updates info[10] = vtok[2] for the host)
extern "C" __global__ void k_sv_draft2(State *st, uint32_t *info) {
    if (threadIdx.x != 0) return;
    uint32_t d2 = key_idx(st->bestm[0]);
    for (int c = 0; c < 4; c++) st->bestm[c] = 0;
    if (st->pos + 2 >= st->n_prompt) st->vtok[2] = d2;
    info[10] = st->vtok[2];
    __threadfence_system();
}
// PTQ1_0 mat-vec (27B fully on the GPU, hetero thread)
#include "ptq1_kernels.cuh"
#include "prefill_kernels.cuh"
// model-specific tuning (thread "Tune the engine for Bonsai's architecture"): fused conv + DeltaNet,
// tiled long-context attention
#include "tune_kernels.cuh"
// several agents decoded in lockstep over one weight read (thread "Run several 9B agents on one GPU")
#include "multi_kernels.cuh"
// 27B (PTQ1_0) with MTP in one DeltaNet slot: deferred update of the draft column (thread "Make the 27B practical")
#include "mtp27_kernels.cuh"
