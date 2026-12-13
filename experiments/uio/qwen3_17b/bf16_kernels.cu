// bf16_kernels.cu - Qwen3 dense decode kernels for Pascal (sm_61) with UNQUANTISED weights: BF16 weights (the official
// checkpoint, bit for bit), fp32 activations, fp32 K/V cache. Launched by qwen3_bf16.c through the no-CUDA driver path.
// UIO full-weight benchmark, stage 1 (experiments/uio/qwen3_17b/PLAN.md).
//
// Pascal runs FP16 arithmetic at 1/64 rate and has no BF16 unit, so a BF16 weight is widened to fp32 in registers
// (a 16-bit shift: exact) and every product and sum is fp32.
//
// CANONICAL REDUCTION ORDER (FP16-R rule: every later weight layout must reproduce it, so outputs stay bit-identical):
// output row r is one warp; lane l owns the 8-element chunks c = l, l + 32, l + 64, ... (elements 8c .. 8c+7) and
// accumulates them in that order, element by element, into one fp32 (fmaf); then the 32 lane sums are combined by the
// xor-butterfly warp_sum (offsets 16, 8, 4, 2, 1). K must be a multiple of 256.
// k_qk_rope / k_attn / k_finalize / k_copy are qwen3_kernels.cu's (fp32 K/V), unchanged.
#ifdef __CUDACC_RTC__
typedef unsigned int uint32_t; typedef unsigned short uint16_t; typedef signed char int8_t;
#else
#include <stdint.h>
#endif
#include <cuda_fp16.h>

struct State {
    uint32_t token;        // current input token
    uint32_t pos;          // its position
    uint32_t n_prompt;     // prompt length
    uint32_t n_stop;       // stop after this many positions
    unsigned long long best; // argmax key: (orderable logit << 32) | (0xffffffff - idx)
    uint32_t prompt[4096];
    uint32_t out[4096];    // out[pos] = token chosen after position pos
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// x = embedding row of st->token (BF16 -> fp32, exact)
extern "C" __global__ void __launch_bounds__(256) k_embed_bf16(const State *st, const uint16_t *emb, float *x, int dim) {
    const uint16_t *row = emb + (size_t)st->token * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) x[i] = __uint_as_float((uint32_t)row[i] << 16);
}

// h = rmsnorm(x) * w, fp32; one block of 1024 threads
extern "C" __global__ void __launch_bounds__(1024) k_rmsnorm(const float *x, const float *w, float *h, int n, float eps) {
    __shared__ float red[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 1024) { float v = x[i]; ss += v * v; }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) { float v = red[threadIdx.x]; v = warp_sum(v); if (threadIdx.x == 0) red[0] = v; }
    __syncthreads();
    float scale = rsqrtf(red[0] / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) h[i] = x[i] * scale * w[i];
}

// one row's dot product in the canonical order (see the top of the file)
__device__ __forceinline__ float dot_bf16(const uint16_t *wr, const float *x, int K, int lane) {
    float acc = 0.f;
    for (int c = lane; c < K / 8; c += 32) {
        uint4 w = __ldg((const uint4 *)(wr + c * 8));
        float4 x0 = __ldg((const float4 *)(x + c * 8)), x1 = __ldg((const float4 *)(x + c * 8 + 4));
        acc = fmaf(bf_lo(w.x), x0.x, acc); acc = fmaf(bf_hi(w.x), x0.y, acc);
        acc = fmaf(bf_lo(w.y), x0.z, acc); acc = fmaf(bf_hi(w.y), x0.w, acc);
        acc = fmaf(bf_lo(w.z), x1.x, acc); acc = fmaf(bf_hi(w.z), x1.y, acc);
        acc = fmaf(bf_lo(w.w), x1.z, acc); acc = fmaf(bf_hi(w.w), x1.w, acc);
    }
    return warp_sum(acc);
}
// y[r] (+)= W[r, :] . x for rows [0, rows); one warp per row, 4 rows per block of 128
template <bool ADD>
__device__ __forceinline__ void gemv_bf16(const uint16_t *W, const float *x, float *y, int rows, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    float acc = dot_bf16(W + (size_t)row * K, x, K, lane);
    if (lane == 0) { if (ADD) y[row] += acc; else y[row] = acc; }
}
extern "C" __global__ void __launch_bounds__(128) k_gemv_bf16(const uint16_t *W, const float *x, float *y, int rows, int K) { gemv_bf16<false>(W, x, y, rows, K); }
extern "C" __global__ void __launch_bounds__(128) k_gemv_bf16_add(const uint16_t *W, const float *x, float *y, int rows, int K) { gemv_bf16<true>(W, x, y, rows, K); }

// LM head + argmax: logit per row, atomicMax of an orderable key (ties -> lowest index); logits optionally kept
extern "C" __global__ void __launch_bounds__(128) k_lmhead_argmax_bf16(const uint16_t *W, const float *x, State *st, float *logits, int rows, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    float acc = dot_bf16(W + (size_t)row * K, x, K, lane);
    if (lane == 0) {
        if (logits) logits[row] = acc;
        uint32_t u = __float_as_uint(acc);
        u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        unsigned long long key = ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)row);
        atomicMax(&st->best, key);
    }
}

// ---- FP16-R step 2: kernel-native tiles (QWEN3_PACK=R, QWEN3_UNROLL=U) ----
// Packed layout for R rows: tile t = rows [tR, tR+R); for chunk c (8 values) the R rows' chunks are adjacent:
//   element (row r, k) at ((t * NC + c) * R + r % R) * 8 + k % 8, NC = K / 8.  R = 1 is the plain row-major layout.
// One warp per tile; lane l still takes chunks c = l, l + 32, ... of every row in ascending order, one fmaf chain per
// row in the same element order, then the same xor butterfly: the canonical reduction order of dot_bf16, so the
// result is bit-identical to k_gemv_bf16 for every row. U = chunks whose loads are issued before the FMAs (more
// bytes in flight per lane); it changes only when loads happen, not the order of the arithmetic.
template <int R, int U>
__device__ __forceinline__ void dot_tile(const uint16_t *Wt, const float *x, int NC, int lane, float acc[R]) {
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int c0 = lane; c0 < NC; c0 += 32 * U) {
        uint4 w[U][R]; float4 xa[U], xb[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            int c = c0 + 32 * u;
            if (c < NC) {
#pragma unroll
                for (int r = 0; r < R; r++) w[u][r] = __ldg((const uint4 *)(Wt + ((size_t)c * R + r) * 8));
                xa[u] = __ldg((const float4 *)(x + c * 8)); xb[u] = __ldg((const float4 *)(x + c * 8 + 4));
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            if (c0 + 32 * u < NC) {
#pragma unroll
                for (int r = 0; r < R; r++) {
                    float a = acc[r]; uint4 v = w[u][r];
                    a = fmaf(bf_lo(v.x), xa[u].x, a); a = fmaf(bf_hi(v.x), xa[u].y, a);
                    a = fmaf(bf_lo(v.y), xa[u].z, a); a = fmaf(bf_hi(v.y), xa[u].w, a);
                    a = fmaf(bf_lo(v.z), xb[u].x, a); a = fmaf(bf_hi(v.z), xb[u].y, a);
                    a = fmaf(bf_lo(v.w), xb[u].z, a); a = fmaf(bf_hi(v.w), xb[u].w, a);
                    acc[r] = a;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = warp_sum(acc[r]);
}
// y[row] (+)= W[row, :] . x; 4 warps per block, one tile of R rows per warp (rows % R == 0)
template <int R, int U, int MODE>   // MODE 0 store, 1 add, 2 LM head + argmax
__device__ __forceinline__ void gemv_tile(const uint16_t *W, const float *x, float *y, State *st, int rows, int K) {
    int t = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, NC = K / 8;
    if (t * R >= rows) return;
    float acc[R];
    dot_tile<R, U>(W + (size_t)t * R * K, x, NC, lane, acc);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            int row = t * R + r;
            if (MODE == 0) y[row] = acc[r];
            else if (MODE == 1) y[row] += acc[r];
            else {
                if (y) y[row] = acc[r];
                uint32_t u = __float_as_uint(acc[r]);
                u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                unsigned long long key = ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)row);
                atomicMax(&st->best, key);
            }
        }
    }
}
#define GEMV_TILE(R, U) \
extern "C" __global__ void __launch_bounds__(128) k_gemv_r##R##u##U(const uint16_t *W, const float *x, float *y, int rows, int K) { gemv_tile<R, U, 0>(W, x, y, 0, rows, K); } \
extern "C" __global__ void __launch_bounds__(128) k_gemv_add_r##R##u##U(const uint16_t *W, const float *x, float *y, int rows, int K) { gemv_tile<R, U, 1>(W, x, y, 0, rows, K); } \
extern "C" __global__ void __launch_bounds__(128) k_lmhead_r##R##u##U(const uint16_t *W, const float *x, State *st, float *logits, int rows, int K) { gemv_tile<R, U, 2>(W, x, logits, st, rows, K); }
GEMV_TILE(1, 1) GEMV_TILE(1, 4) GEMV_TILE(2, 1) GEMV_TILE(2, 4) GEMV_TILE(4, 1) GEMV_TILE(4, 4)
// embedding row of st->token from an R-packed table (the tied LM head's packed copy is the only copy)
extern "C" __global__ void __launch_bounds__(256) k_embed_pk(const State *st, const uint16_t *emb, float *x, int dim, int R) {
    size_t r = st->token, t = r / R, rr = r % R, NC = dim / 8;
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        x[i] = __uint_as_float((uint32_t)emb[((t * NC + i / 8) * R + rr) * 8 + i % 8] << 16);
}

// act = silu(gate) * up, fp32 (gu = [gate F | up F])
extern "C" __global__ void __launch_bounds__(256) k_swiglu(const float *gu, float *act, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gu[i], u = gu[n + i];
    act[i] = g / (1.f + __expf(-g)) * u;
}

// pick the next token (forced from the prompt during prefill), advance pos, reset argmax
extern "C" __global__ void k_finalize(State *st, uint32_t *host_out) {
    if (threadIdx.x != 0) return;
    uint32_t pos = st->pos;
    uint32_t idx = 0xffffffffu - (uint32_t)(st->best & 0xffffffffu);
    st->out[pos] = idx;
    host_out[pos] = idx;            // sysmem copy the CPU reads (State itself stays in VRAM)
    uint32_t next = (pos + 1 < st->n_prompt) ? st->prompt[pos + 1] : idx;
    st->token = next;
    st->pos = pos + 1;
    st->best = 0;
}

// per-head RMSNorm of q and k, NeoX RoPE, write k and v into the cache at pos.
// grid = n_head + n_kv (q heads then k heads), block = head_dim (128)
extern "C" __global__ void __launch_bounds__(128) k_qk_rope(const State *st, const float *qkv, const float *qn, const float *kn,
        float *q, float *kc, float *vc, int n_head, int n_kv, float eps, float theta) {
    __shared__ float red[4];
    __shared__ float buf[128];
    int h = blockIdx.x, t = threadIdx.x;
    const int hd = 128;
    uint32_t pos = st->pos;
    bool isq = h < n_head;
    int kh = h - n_head;
    const float *src = isq ? qkv + h * hd : qkv + n_head * hd + kh * hd;
    float v = src[t];
    float ss = warp_sum(v * v);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    float tot = red[0] + red[1] + red[2] + red[3];
    v = v * rsqrtf(tot / hd + eps) * (isq ? qn[t] : kn[t]);
    buf[t] = v;
    __syncthreads();
    int i = t & 63;
    float freq = powf(theta, -2.f * i / hd);
    float ang = pos * freq, c, s;
    sincosf(ang, &s, &c);
    float o = (t < 64) ? buf[t] * c - buf[t + 64] * s : buf[t] * c + buf[t - 64] * s;
    if (isq) q[h * hd + t] = o;
    else {
        size_t base = ((size_t)pos * n_kv + kh) * hd;
        kc[base + t] = o;
        vc[base + t] = qkv[n_head * hd + n_kv * hd + kh * hd + t];
    }
}

// attention for one query head per block (128 threads, 4 warps), positions 0..pos
extern "C" __global__ void __launch_bounds__(128) k_attn(const State *st, const float *q, const float *kc, const float *vc, float *out,
        int n_head, int n_kv, int max_ctx) {
    extern __shared__ float sc[];   // [max_ctx] scores
    __shared__ float red[8];
    const int hd = 128;
    int h = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    int kh = h / (n_head / n_kv);
    int n = st->pos + 1;
    const float *qh = q + h * hd;
    float4 qv = ((const float4 *)qh)[lane];
    const float scale = rsqrtf((float)hd);
    for (int j = w; j < n; j += 4) {
        float4 kv = ((const float4 *)(kc + ((size_t)j * n_kv + kh) * hd))[lane];
        float s = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        s = warp_sum(s);
        if (lane == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float m = -1e30f;
    for (int j = t; j < n; j += 128) m = fmaxf(m, sc[j]);
    m = warp_max(m);
    if (lane == 0) red[w] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float sum = 0.f;
    for (int j = t; j < n; j += 128) { float e = __expf(sc[j] - m); sc[j] = e; sum += e; }
    sum = warp_sum(sum);
    if (lane == 0) red[4 + w] = sum;
    __syncthreads();
    sum = red[4] + red[5] + red[6] + red[7];
    float acc = 0.f;
    for (int j = 0; j < n; j++) acc += sc[j] * vc[((size_t)j * n_kv + kh) * hd + t];
    out[h * hd + t] = acc / sum;
}

// ---- Batched prefill (QWEN3_PF=chunk): T prompt tokens per pass, positions st->pos .. st->pos + T - 1 ----
// Every value equals the token-by-token path's bit for bit: each kernel below is the per-token kernel with the token
// index moved to a grid dimension, and the GEMM keeps the canonical reduction order of dot_bf16 for every (row, token).
// Activations are [T][n] row-major (token j at j * n).
extern "C" __global__ void __launch_bounds__(256) k_embed_b(const State *st, const uint16_t *emb, float *x, int dim) {
    int j = blockIdx.x;
    const uint16_t *row = emb + (size_t)st->prompt[st->pos + j] * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) x[(size_t)j * dim + i] = __uint_as_float((uint32_t)row[i] << 16);
}
extern "C" __global__ void __launch_bounds__(1024) k_rmsnorm_b(const float *x, const float *w, float *h, int n, float eps) {
    __shared__ float red[32];
    x += (size_t)blockIdx.x * n; h += (size_t)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 1024) { float v = x[i]; ss += v * v; }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) { float v = red[threadIdx.x]; v = warp_sum(v); if (threadIdx.x == 0) red[0] = v; }
    __syncthreads();
    float scale = rsqrtf(red[0] / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) h[i] = x[i] * scale * w[i];
}
// Y[j][row] (+)= W[row, :] . X[j, :] for j < T. Block = 4 warps x 4 rows (16 rows), 16 tokens (blockIdx.y).
// K is walked in slices of 256 (= one chunk per lane), staged in shared memory as [token][half][lane * 4]: lane l
// gets chunk s * 32 + l, exactly the chunk order of dot_bf16, and its 8 products go into one fmaf chain per
// (row, token) in the same element order; the 32 lane sums are combined by the same warp_sum. Bit-identical.
template <bool ADD>
__device__ __forceinline__ void gemm_bf16(const uint16_t *W, const float *X, float *Y, int rows, int K, int T) {
    __shared__ float4 xs[16][2][32];
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31, r0 = (blockIdx.x * 4 + w) * 4, j0 = blockIdx.y * 16;
    bool live = r0 < rows;
    float acc[4][16];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int j = 0; j < 16; j++) acc[r][j] = 0.f;
    for (int s = 0; s < K / 256; s++) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {   // 16 tokens x 64 float4 of the slice
            int idx = threadIdx.x + 128 * i, j = idx >> 6, f = idx & 63;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j0 + j < T) v = __ldg((const float4 *)(X + (size_t)(j0 + j) * K + s * 256 + f * 4));
            xs[j][f & 1][f >> 1] = v;
        }
        __syncthreads();
        if (live) {
            int c = s * 32 + lane;
            uint4 wv[4];
#pragma unroll
            for (int r = 0; r < 4; r++) wv[r] = __ldg((const uint4 *)(W + (size_t)(r0 + r) * K + c * 8));
#pragma unroll
            for (int j = 0; j < 16; j++) {
                float4 xa = xs[j][0][lane], xb = xs[j][1][lane];
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    float a = acc[r][j]; uint4 v = wv[r];
                    a = fmaf(bf_lo(v.x), xa.x, a); a = fmaf(bf_hi(v.x), xa.y, a);
                    a = fmaf(bf_lo(v.y), xa.z, a); a = fmaf(bf_hi(v.y), xa.w, a);
                    a = fmaf(bf_lo(v.z), xb.x, a); a = fmaf(bf_hi(v.z), xb.y, a);
                    a = fmaf(bf_lo(v.w), xb.z, a); a = fmaf(bf_hi(v.w), xb.w, a);
                    acc[r][j] = a;
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int j = 0; j < 16; j++) {
            float v = warp_sum(acc[r][j]);
            if (lane == 0 && j0 + j < T) { float *y = Y + (size_t)(j0 + j) * rows + r0 + r; if (ADD) *y += v; else *y = v; }
        }
}
extern "C" __global__ void __launch_bounds__(128) k_gemm_bf16(const uint16_t *W, const float *X, float *Y, int rows, int K, int T) { gemm_bf16<false>(W, X, Y, rows, K, T); }
extern "C" __global__ void __launch_bounds__(128) k_gemm_bf16_add(const uint16_t *W, const float *X, float *Y, int rows, int K, int T) { gemm_bf16<true>(W, X, Y, rows, K, T); }
// Prefill GEMM variants (QWEN3_PFK=1..4), same tile per warp (4 rows x 16 tokens) and the same per-(row, token)
// reduction order as k_gemm_bf16 (bit-identical); they differ only in how loads are scheduled:
//   WARPS  warps per block sharing one staged X slice (4: 16 rows, 8: 32 rows per block)
//   PF     double-buffered X slice + next slice's weights and X fetched into registers while this slice computes
//          (one __syncthreads per slice instead of two)
template <bool ADD, int WARPS, bool PF>
__device__ __forceinline__ void gemm2_bf16(const uint16_t *W, const float *X, float *Y, int rows, int K, int T) {
    __shared__ float4 xs[PF ? 2 : 1][16][2][32];
    const int NT = WARPS * 32, PER = 1024 / NT;   // float4 of one slice per thread
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31, r0 = (blockIdx.x * WARPS + w) * 4, j0 = blockIdx.y * 16;
    bool live = r0 < rows;
    int NS = K / 256;
    float acc[4][16];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int j = 0; j < 16; j++) acc[r][j] = 0.f;
    float4 xr[PER];
    uint4 wr[4], wn[4];
#define G2_LOADX(s_) do { _Pragma("unroll") for (int i = 0; i < PER; i++) { int idx = threadIdx.x + NT * i, j = idx >> 6, f = idx & 63; \
        xr[i] = (j0 + j < T) ? __ldg((const float4 *)(X + (size_t)(j0 + j) * K + (s_) * 256 + f * 4)) : make_float4(0.f, 0.f, 0.f, 0.f); } } while (0)
#define G2_STOREX(b_) do { _Pragma("unroll") for (int i = 0; i < PER; i++) { int idx = threadIdx.x + NT * i, j = idx >> 6, f = idx & 63; \
        xs[b_][j][f & 1][f >> 1] = xr[i]; } } while (0)
#define G2_LOADW(dst, s_) do { if (live) { _Pragma("unroll") for (int r = 0; r < 4; r++) dst[r] = __ldg((const uint4 *)(W + (size_t)(r0 + r) * K + ((s_) * 32 + lane) * 8)); } } while (0)
    G2_LOADX(0); G2_STOREX(0); G2_LOADW(wr, 0);
    __syncthreads();
    for (int s = 0; s < NS; s++) {
        int b = PF ? (s & 1) : 0;
        if (PF && s + 1 < NS) { G2_LOADX(s + 1); G2_LOADW(wn, s + 1); }
        if (live) {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                float4 xa = xs[b][j][0][lane], xb = xs[b][j][1][lane];
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    float a = acc[r][j]; uint4 v = wr[r];
                    a = fmaf(bf_lo(v.x), xa.x, a); a = fmaf(bf_hi(v.x), xa.y, a);
                    a = fmaf(bf_lo(v.y), xa.z, a); a = fmaf(bf_hi(v.y), xa.w, a);
                    a = fmaf(bf_lo(v.z), xb.x, a); a = fmaf(bf_hi(v.z), xb.y, a);
                    a = fmaf(bf_lo(v.w), xb.z, a); a = fmaf(bf_hi(v.w), xb.w, a);
                    acc[r][j] = a;
                }
            }
        }
        if (PF) {
            if (s + 1 < NS) {
                G2_STOREX(b ^ 1);
#pragma unroll
                for (int r = 0; r < 4; r++) wr[r] = wn[r];
            }
            __syncthreads();
        } else {
            __syncthreads();
            if (s + 1 < NS) { G2_LOADX(s + 1); G2_STOREX(0); G2_LOADW(wr, s + 1); }
            __syncthreads();
        }
    }
#undef G2_LOADX
#undef G2_STOREX
#undef G2_LOADW
    if (!live) return;
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int j = 0; j < 16; j++) {
            float v = warp_sum(acc[r][j]);
            if (lane == 0 && j0 + j < T) { float *y = Y + (size_t)(j0 + j) * rows + r0 + r; if (ADD) *y += v; else *y = v; }
        }
}
#define GEMM2(name, WARPS, PF) \
extern "C" __global__ void __launch_bounds__(WARPS * 32) k_gemm_##name(const uint16_t *W, const float *X, float *Y, int rows, int K, int T) { gemm2_bf16<false, WARPS, PF>(W, X, Y, rows, K, T); } \
extern "C" __global__ void __launch_bounds__(WARPS * 32) k_gemm_add_##name(const uint16_t *W, const float *X, float *Y, int rows, int K, int T) { gemm2_bf16<true, WARPS, PF>(W, X, Y, rows, K, T); }
GEMM2(w4, 4, false) GEMM2(w4pf, 4, true) GEMM2(w8, 8, false) GEMM2(w8pf, 8, true)

// ---- NOT bit-identical to decode: QWEN3_PFK=5, a conventional SIMT SGEMM tile (cuBLAS-style) ----
// Each output is one thread's fmaf chain over k = 0, 1, ..., K-1 in order (a different rounding order from
// dot_bf16's 32 lane-strided partial sums + butterfly), so prompt K/V differ from token-by-token in the last bits.
// Deterministic (no atomics, fixed order), but a separate operating point: compare ids against the fp32 reference.
// Block 128 rows x 64 tokens, BK 16, 256 threads, 8 rows x 4 tokens per thread; next tile prefetched into registers.
template <bool ADD>
__device__ __forceinline__ void gemm_simt(const uint16_t *W, const float *X, float *Y, int rows, int K, int T) {
    __shared__ float Ws[2][16][128 + 4];
    __shared__ float Xs[2][16][64 + 4];
    int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    int m0 = blockIdx.x * 128, n0 = blockIdx.y * 64;
    int wr = t >> 1, wk = (t & 1) * 8;          // W loader: row m0 + wr, k .. k + 7
    int xn = t >> 2, xk = (t & 3) * 4;          // X loader: token n0 + xn, k .. k + 3
    bool wl = m0 + wr < rows, xl = n0 + xn < T;
    const uint16_t *wp = W + (size_t)(m0 + wr) * K + wk;
    const float *xp = X + (size_t)(n0 + xn) * K + xk;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    uint4 wv = wl ? __ldg((const uint4 *)wp) : make_uint4(0, 0, 0, 0);
    float4 xv = xl ? __ldg((const float4 *)xp) : make_float4(0.f, 0.f, 0.f, 0.f);
    int nk = K / 16;
    for (int kt = 0; kt < nk; kt++) {
        int b = kt & 1;
        Ws[b][wk + 0][wr] = bf_lo(wv.x); Ws[b][wk + 1][wr] = bf_hi(wv.x); Ws[b][wk + 2][wr] = bf_lo(wv.y); Ws[b][wk + 3][wr] = bf_hi(wv.y);
        Ws[b][wk + 4][wr] = bf_lo(wv.z); Ws[b][wk + 5][wr] = bf_hi(wv.z); Ws[b][wk + 6][wr] = bf_lo(wv.w); Ws[b][wk + 7][wr] = bf_hi(wv.w);
        Xs[b][xk + 0][xn] = xv.x; Xs[b][xk + 1][xn] = xv.y; Xs[b][xk + 2][xn] = xv.z; Xs[b][xk + 3][xn] = xv.w;
        __syncthreads();
        if (kt + 1 < nk) {
            wv = wl ? __ldg((const uint4 *)(wp + (kt + 1) * 16)) : make_uint4(0, 0, 0, 0);
            xv = xl ? __ldg((const float4 *)(xp + (kt + 1) * 16)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int k = 0; k < 16; k++) {
            float4 a0 = *(const float4 *)&Ws[b][k][ty * 8], a1 = *(const float4 *)&Ws[b][k][ty * 8 + 4];
            float4 bb = *(const float4 *)&Xs[b][k][tx * 4];
            float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, bv[4] = {bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int n = n0 + tx * 4 + j;
        if (n >= T) continue;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int m = m0 + ty * 8 + i;
            if (m < rows) { float *y = Y + (size_t)n * rows + m; if (ADD) *y += acc[i][j]; else *y = acc[i][j]; }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) k_gemm_simt(const uint16_t *W, const float *X, float *Y, int rows, int K, int T) { gemm_simt<false>(W, X, Y, rows, K, T); }
extern "C" __global__ void __launch_bounds__(256) k_gemm_add_simt(const uint16_t *W, const float *X, float *Y, int rows, int K, int T) { gemm_simt<true>(W, X, Y, rows, K, T); }

// k_qk_rope for token blockIdx.y at position st->pos + blockIdx.y (qkv row stride qkv_n, q row stride n_head * 128)
extern "C" __global__ void __launch_bounds__(128) k_qk_rope_b(const State *st, const float *qkv, const float *qn, const float *kn,
        float *q, float *kc, float *vc, int n_head, int n_kv, float eps, float theta) {
    __shared__ float red[4];
    __shared__ float buf[128];
    int h = blockIdx.x, t = threadIdx.x;
    const int hd = 128;
    int qkv_n = (n_head + 2 * n_kv) * hd;
    qkv += (size_t)blockIdx.y * qkv_n; q += (size_t)blockIdx.y * n_head * hd;
    uint32_t pos = st->pos + blockIdx.y;
    bool isq = h < n_head;
    int kh = h - n_head;
    const float *src = isq ? qkv + h * hd : qkv + n_head * hd + kh * hd;
    float v = src[t];
    float ss = warp_sum(v * v);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    float tot = red[0] + red[1] + red[2] + red[3];
    v = v * rsqrtf(tot / hd + eps) * (isq ? qn[t] : kn[t]);
    buf[t] = v;
    __syncthreads();
    int i = t & 63;
    float freq = powf(theta, -2.f * i / hd);
    float ang = pos * freq, c, s;
    sincosf(ang, &s, &c);
    float o = (t < 64) ? buf[t] * c - buf[t + 64] * s : buf[t] * c + buf[t - 64] * s;
    if (isq) q[h * hd + t] = o;
    else {
        size_t base = ((size_t)pos * n_kv + kh) * hd;
        kc[base + t] = o;
        vc[base + t] = qkv[n_head * hd + n_kv * hd + kh * hd + t];
    }
}
// k_attn for token blockIdx.y (query at position st->pos + blockIdx.y, causal: positions 0 .. that position)
extern "C" __global__ void __launch_bounds__(128) k_attn_b(const State *st, const float *q, const float *kc, const float *vc, float *out,
        int n_head, int n_kv, int max_ctx) {
    extern __shared__ float sc[];
    __shared__ float red[8];
    const int hd = 128;
    int h = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    int kh = h / (n_head / n_kv);
    int n = st->pos + blockIdx.y + 1;
    q += (size_t)blockIdx.y * n_head * hd; out += (size_t)blockIdx.y * n_head * hd;
    const float *qh = q + h * hd;
    float4 qv = ((const float4 *)qh)[lane];
    const float scale = rsqrtf((float)hd);
    for (int j = w; j < n; j += 4) {
        float4 kv = ((const float4 *)(kc + ((size_t)j * n_kv + kh) * hd))[lane];
        float s = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        s = warp_sum(s);
        if (lane == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float m = -1e30f;
    for (int j = t; j < n; j += 128) m = fmaxf(m, sc[j]);
    m = warp_max(m);
    if (lane == 0) red[w] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float sum = 0.f;
    for (int j = t; j < n; j += 128) { float e = __expf(sc[j] - m); sc[j] = e; sum += e; }
    sum = warp_sum(sum);
    if (lane == 0) red[4 + w] = sum;
    __syncthreads();
    sum = red[4] + red[5] + red[6] + red[7];
    float acc = 0.f;
    for (int j = 0; j < n; j++) acc += sc[j] * vc[((size_t)j * n_kv + kh) * hd + t];
    out[h * hd + t] = acc / sum;
}
// act[j][i] = silu(gate) * up for gu = [T][gate F | up F]
extern "C" __global__ void __launch_bounds__(256) k_swiglu_b(const float *gu, float *act, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (i >= n) return;
    float g = gu[(size_t)j * 2 * n + i], u = gu[(size_t)j * 2 * n + n + i];
    act[(size_t)j * n + i] = g / (1.f + __expf(-g)) * u;
}
// after a prefill pass of T tokens: advance to the next prompt token (no logits were computed for these positions)
extern "C" __global__ void k_advance(State *st, int T) {
    if (threadIdx.x != 0) return;
    uint32_t pos = st->pos + T;
    st->pos = pos; st->token = st->prompt[pos]; st->best = 0;
}

// ---- Reuse of repeated maths and intermediate traffic (user's static review, 2026-12-13); all bit-identical ----
// RoPE (QWEN3_ROPE=1): the cos/sin of a (position, pair) do not depend on the head, and k_qk_rope computes each pair
// twice per block (t and t + 64). Variant 1: 64 threads compute the 64 unique pairs into shared memory (same
// expressions, so the same values). Variant 2 (QWEN3_ROPE=2): k_rope_tab computes them once per position per pass /
// token into a table that every head of all 28 layers reads. Eliminates: maths (trig, powf).
#define ROPE_TRIG(pos_, i_, c_, s_) do { float freq = powf(theta, -2.f * (i_) / hd); float ang = (pos_) * freq; sincosf(ang, &(s_), &(c_)); } while (0)
template <int MODE>   // 1: shared trig in the block, 2: table
__device__ __forceinline__ void qk_rope_r(const State *st, const float *qkv, const float *qn, const float *kn, float *q, float *kc, float *vc,
        int n_head, int n_kv, float eps, float theta, const float *tab, int j) {
    __shared__ float red[4];
    __shared__ float buf[128];
    __shared__ float cs[64], sn[64];
    int h = blockIdx.x, t = threadIdx.x;
    const int hd = 128;
    uint32_t pos = st->pos + j;
    bool isq = h < n_head;
    int kh = h - n_head;
    const float *src = isq ? qkv + h * hd : qkv + n_head * hd + kh * hd;
    float v = src[t];
    float ss = warp_sum(v * v);
    if ((t & 31) == 0) red[t >> 5] = ss;
    if (t < 64) {
        float c, s;
        if (MODE == 1) ROPE_TRIG(pos, t, c, s);
        else { c = tab[(size_t)j * 128 + t]; s = tab[(size_t)j * 128 + 64 + t]; }
        cs[t] = c; sn[t] = s;
    }
    __syncthreads();
    float tot = red[0] + red[1] + red[2] + red[3];
    v = v * rsqrtf(tot / hd + eps) * (isq ? qn[t] : kn[t]);
    buf[t] = v;
    __syncthreads();
    int i = t & 63;
    float c = cs[i], s = sn[i];
    float o = (t < 64) ? buf[t] * c - buf[t + 64] * s : buf[t] * c + buf[t - 64] * s;
    if (isq) q[h * hd + t] = o;
    else {
        size_t base = ((size_t)pos * n_kv + kh) * hd;
        kc[base + t] = o;
        vc[base + t] = qkv[n_head * hd + n_kv * hd + kh * hd + t];
    }
}
// decode (one token at st->pos)
extern "C" __global__ void __launch_bounds__(128) k_qk_rope_r1(const State *st, const float *qkv, const float *qn, const float *kn,
        float *q, float *kc, float *vc, int n_head, int n_kv, float eps, float theta) { qk_rope_r<1>(st, qkv, qn, kn, q, kc, vc, n_head, n_kv, eps, theta, 0, 0); }
extern "C" __global__ void __launch_bounds__(128) k_qk_rope_r2(const State *st, const float *qkv, const float *qn, const float *kn,
        float *q, float *kc, float *vc, int n_head, int n_kv, float eps, float theta, const float *tab) { qk_rope_r<2>(st, qkv, qn, kn, q, kc, vc, n_head, n_kv, eps, theta, tab, 0); }
// prefill pass: token blockIdx.y (row strides as k_qk_rope_b)
extern "C" __global__ void __launch_bounds__(128) k_qk_rope_r1_b(const State *st, const float *qkv, const float *qn, const float *kn,
        float *q, float *kc, float *vc, int n_head, int n_kv, float eps, float theta) {
    int j = blockIdx.y, qkv_n = (n_head + 2 * n_kv) * 128;
    qk_rope_r<1>(st, qkv + (size_t)j * qkv_n, qn, kn, q + (size_t)j * n_head * 128, kc, vc, n_head, n_kv, eps, theta, 0, j);
}
extern "C" __global__ void __launch_bounds__(128) k_qk_rope_r2_b(const State *st, const float *qkv, const float *qn, const float *kn,
        float *q, float *kc, float *vc, int n_head, int n_kv, float eps, float theta, const float *tab) {
    int j = blockIdx.y, qkv_n = (n_head + 2 * n_kv) * 128;
    qk_rope_r<2>(st, qkv + (size_t)j * qkv_n, qn, kn, q + (size_t)j * n_head * 128, kc, vc, n_head, n_kv, eps, theta, tab, j);
}
// the table for positions st->pos .. st->pos + gridDim.x - 1: [token][cos 64 | sin 64]
extern "C" __global__ void __launch_bounds__(64) k_rope_tab(const State *st, float *tab, float theta) {
    const int hd = 128;
    int j = blockIdx.x, t = threadIdx.x;
    float c, s;
    ROPE_TRIG(st->pos + j, t, c, s);
    tab[(size_t)j * 128 + t] = c; tab[(size_t)j * 128 + 64 + t] = s;
}

// Gate/up GEMM with the SwiGLU epilogue (QWEN3_GUFUSE=1): writes act = silu(gate) * up directly, so the
// [gate | up] intermediate is never written or read and k_swiglu(_b) is not launched. Eliminates: memory traffic
// (2F floats written + read per token) and one launch per layer. Each gate and up value is the same dot product in
// the same canonical order; the epilogue is k_swiglu's expression.
// Decode: one warp per FFN row r computes gate row r then up row F + r (two dot_bf16 calls).
extern "C" __global__ void __launch_bounds__(128) k_gemv_gu_bf16(const uint16_t *W, const float *x, float *act, int F, int K) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= F) return;
    float g = dot_bf16(W + (size_t)r * K, x, K, lane);
    float u = dot_bf16(W + (size_t)(F + r) * K, x, K, lane);
    if (lane == 0) act[r] = g / (1.f + __expf(-g)) * u;
}
// Prefill: k_gemm_bf16's tile (4 rows x 16 tokens per warp) with rows {g, g+1, F+g, F+g+1}; act is [T][F].
extern "C" __global__ void __launch_bounds__(128) k_gemm_gu_bf16(const uint16_t *W, const float *X, float *act, int F, int K, int T) {
    __shared__ float4 xs[16][2][32];
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g0 = (blockIdx.x * 4 + w) * 2, j0 = blockIdx.y * 16;
    bool live = g0 < F;
    int rw[4] = {g0, g0 + 1, F + g0, F + g0 + 1};
    float acc[4][16];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int j = 0; j < 16; j++) acc[r][j] = 0.f;
    for (int s = 0; s < K / 256; s++) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int idx = threadIdx.x + 128 * i, j = idx >> 6, f = idx & 63;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j0 + j < T) v = __ldg((const float4 *)(X + (size_t)(j0 + j) * K + s * 256 + f * 4));
            xs[j][f & 1][f >> 1] = v;
        }
        __syncthreads();
        if (live) {
            int c = s * 32 + lane;
            uint4 wv[4];
#pragma unroll
            for (int r = 0; r < 4; r++) wv[r] = __ldg((const uint4 *)(W + (size_t)rw[r] * K + c * 8));
#pragma unroll
            for (int j = 0; j < 16; j++) {
                float4 xa = xs[j][0][lane], xb = xs[j][1][lane];
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    float a = acc[r][j]; uint4 v = wv[r];
                    a = fmaf(bf_lo(v.x), xa.x, a); a = fmaf(bf_hi(v.x), xa.y, a);
                    a = fmaf(bf_lo(v.y), xa.z, a); a = fmaf(bf_hi(v.y), xa.w, a);
                    a = fmaf(bf_lo(v.z), xb.x, a); a = fmaf(bf_hi(v.z), xb.y, a);
                    a = fmaf(bf_lo(v.w), xb.z, a); a = fmaf(bf_hi(v.w), xb.w, a);
                    acc[r][j] = a;
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        float g[2], u[2];
#pragma unroll
        for (int r = 0; r < 2; r++) { g[r] = warp_sum(acc[r][j]); u[r] = warp_sum(acc[2 + r][j]); }
        if (lane == 0 && j0 + j < T)
#pragma unroll
            for (int r = 0; r < 2; r++) act[(size_t)(j0 + j) * F + g0 + r] = g[r] / (1.f + __expf(-g[r])) * u[r];
    }
}
// same kernel with 8 tokens per block (k_gemm_gu_bf16 spills 5 LDL/STL at 128 registers, which this driver path
// refuses): per (row, token) the identical canonical order, only fewer tokens share a weight load.
extern "C" __global__ void __launch_bounds__(128) k_gemm_gu8_bf16(const uint16_t *W, const float *X, float *act, int F, int K, int T) {
    __shared__ float4 xs[8][2][32];
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g0 = (blockIdx.x * 4 + w) * 2, j0 = blockIdx.y * 8;
    bool live = g0 < F;
    int rw[4] = {g0, g0 + 1, F + g0, F + g0 + 1};
    float acc[4][8];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[r][j] = 0.f;
    for (int s = 0; s < K / 256; s++) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int idx = threadIdx.x + 128 * i, j = idx >> 6, f = idx & 63;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j0 + j < T) v = __ldg((const float4 *)(X + (size_t)(j0 + j) * K + s * 256 + f * 4));
            xs[j][f & 1][f >> 1] = v;
        }
        __syncthreads();
        if (live) {
            int c = s * 32 + lane;
            uint4 wv[4];
#pragma unroll
            for (int r = 0; r < 4; r++) wv[r] = __ldg((const uint4 *)(W + (size_t)rw[r] * K + c * 8));
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float4 xa = xs[j][0][lane], xb = xs[j][1][lane];
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    float a = acc[r][j]; uint4 v = wv[r];
                    a = fmaf(bf_lo(v.x), xa.x, a); a = fmaf(bf_hi(v.x), xa.y, a);
                    a = fmaf(bf_lo(v.y), xa.z, a); a = fmaf(bf_hi(v.y), xa.w, a);
                    a = fmaf(bf_lo(v.z), xb.x, a); a = fmaf(bf_hi(v.z), xb.y, a);
                    a = fmaf(bf_lo(v.w), xb.z, a); a = fmaf(bf_hi(v.w), xb.w, a);
                    acc[r][j] = a;
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        float g[2], u[2];
#pragma unroll
        for (int r = 0; r < 2; r++) { g[r] = warp_sum(acc[r][j]); u[r] = warp_sum(acc[2 + r][j]); }
        if (lane == 0 && j0 + j < T)
#pragma unroll
            for (int r = 0; r < 2; r++) act[(size_t)(j0 + j) * F + g0 + r] = g[r] / (1.f + __expf(-g[r])) * u[r];
    }
}


// ---- Multi-sequence decode (QWEN3_NSEQ, register item A: one weight read serves N sequences) ----
// N independent sequences in lockstep, sequence = blockIdx.y for the per-sequence kernels below: each is the per-token
// kernel above with its pointers moved to sequence y (State at st + y * sts bytes, activations at y * the per-token
// size, K/V region at y * cs floats); the body is copied verbatim, so every value is the solo run's bit for bit.
// The weight GEMV k_gemv_ms<N, R>: one warp per R rows; lane l takes chunks c = l, l + 32, ... of each row once and
// applies it to all N sequences' x, each (row, sequence) accumulator in exactly dot_bf16's element order, then the
// same xor butterfly: per sequence identical to k_gemv_bf16 / k_lmhead_argmax_bf16. R changes only which rows share
// a warp (x chunk reuse across rows), never the order of any row's arithmetic.
extern "C" __global__ void __launch_bounds__(256) k_embed_bf16_s(const State *st, const uint16_t *emb, float *x, int dim, int sts) {
    st = (const State *)((const char *)st + (size_t)blockIdx.y * sts); x += (size_t)blockIdx.y * dim;
    const uint16_t *row = emb + (size_t)st->token * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) x[i] = __uint_as_float((uint32_t)row[i] << 16);
}
extern "C" __global__ void __launch_bounds__(1024) k_rmsnorm_s(const float *x, const float *w, float *h, int n, float eps) {
    x += (size_t)blockIdx.y * n; h += (size_t)blockIdx.y * n;
    __shared__ float red[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 1024) { float v = x[i]; ss += v * v; }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) { float v = red[threadIdx.x]; v = warp_sum(v); if (threadIdx.x == 0) red[0] = v; }
    __syncthreads();
    float scale = rsqrtf(red[0] / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) h[i] = x[i] * scale * w[i];
}
extern "C" __global__ void __launch_bounds__(256) k_swiglu_s(const float *gu, float *act, int n) {
    gu += (size_t)blockIdx.y * 2 * n; act += (size_t)blockIdx.y * n;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gu[i], u = gu[n + i];
    act[i] = g / (1.f + __expf(-g)) * u;
}
extern "C" __global__ void k_finalize_s(State *st, uint32_t *host_out, int sts, int hs) {
    st = (State *)((char *)st + (size_t)blockIdx.y * sts); host_out += (size_t)blockIdx.y * hs;
    if (threadIdx.x != 0) return;
    uint32_t pos = st->pos;
    uint32_t idx = 0xffffffffu - (uint32_t)(st->best & 0xffffffffu);
    st->out[pos] = idx;
    host_out[pos] = idx;            // sysmem copy the CPU reads (State itself stays in VRAM)
    uint32_t next = (pos + 1 < st->n_prompt) ? st->prompt[pos + 1] : idx;
    st->token = next;
    st->pos = pos + 1;
    st->best = 0;
}
extern "C" __global__ void __launch_bounds__(128) k_qk_rope_s(const State *st, const float *qkv, const float *qn, const float *kn,
        float *q, float *kc, float *vc, int n_head, int n_kv, float eps, float theta, int sts, unsigned long long cs) {
    st = (const State *)((const char *)st + (size_t)blockIdx.y * sts); qkv += (size_t)blockIdx.y * (n_head + 2 * n_kv) * 128;
    q += (size_t)blockIdx.y * n_head * 128; kc += (size_t)blockIdx.y * cs; vc += (size_t)blockIdx.y * cs;
    __shared__ float red[4];
    __shared__ float buf[128];
    int h = blockIdx.x, t = threadIdx.x;
    const int hd = 128;
    uint32_t pos = st->pos;
    bool isq = h < n_head;
    int kh = h - n_head;
    const float *src = isq ? qkv + h * hd : qkv + n_head * hd + kh * hd;
    float v = src[t];
    float ss = warp_sum(v * v);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    float tot = red[0] + red[1] + red[2] + red[3];
    v = v * rsqrtf(tot / hd + eps) * (isq ? qn[t] : kn[t]);
    buf[t] = v;
    __syncthreads();
    int i = t & 63;
    float freq = powf(theta, -2.f * i / hd);
    float ang = pos * freq, c, s;
    sincosf(ang, &s, &c);
    float o = (t < 64) ? buf[t] * c - buf[t + 64] * s : buf[t] * c + buf[t - 64] * s;
    if (isq) q[h * hd + t] = o;
    else {
        size_t base = ((size_t)pos * n_kv + kh) * hd;
        kc[base + t] = o;
        vc[base + t] = qkv[n_head * hd + n_kv * hd + kh * hd + t];
    }
}
extern "C" __global__ void __launch_bounds__(128) k_attn_s(const State *st, const float *q, const float *kc, const float *vc, float *out,
        int n_head, int n_kv, int max_ctx, int sts, unsigned long long cs) {
    st = (const State *)((const char *)st + (size_t)blockIdx.y * sts); q += (size_t)blockIdx.y * n_head * 128;
    out += (size_t)blockIdx.y * n_head * 128; kc += (size_t)blockIdx.y * cs; vc += (size_t)blockIdx.y * cs;
    extern __shared__ float sc[];   // [max_ctx] scores
    __shared__ float red[8];
    const int hd = 128;
    int h = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    int kh = h / (n_head / n_kv);
    int n = st->pos + 1;
    const float *qh = q + h * hd;
    float4 qv = ((const float4 *)qh)[lane];
    const float scale = rsqrtf((float)hd);
    for (int j = w; j < n; j += 4) {
        float4 kv = ((const float4 *)(kc + ((size_t)j * n_kv + kh) * hd))[lane];
        float s = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        s = warp_sum(s);
        if (lane == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float m = -1e30f;
    for (int j = t; j < n; j += 128) m = fmaxf(m, sc[j]);
    m = warp_max(m);
    if (lane == 0) red[w] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float sum = 0.f;
    for (int j = t; j < n; j += 128) { float e = __expf(sc[j] - m); sc[j] = e; sum += e; }
    sum = warp_sum(sum);
    if (lane == 0) red[4 + w] = sum;
    __syncthreads();
    sum = red[4] + red[5] + red[6] + red[7];
    float acc = 0.f;
    for (int j = 0; j < n; j++) acc += sc[j] * vc[((size_t)j * n_kv + kh) * hd + t];
    out[h * hd + t] = acc / sum;
}
template <int N, int R, int MODE>   // MODE 0 store, 1 add, 2 LM head + argmax (per-sequence State, logits optional)
__device__ __forceinline__ void gemv_ms(const uint16_t *W, const float *x, float *y, State *st, int sts, int rows, int K, int ys) {
    int t = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t * R >= rows) return;
    const uint16_t *wr = W + (size_t)t * R * K;
    float acc[N][R];
#pragma unroll
    for (int s = 0; s < N; s++)
#pragma unroll
        for (int r = 0; r < R; r++) acc[s][r] = 0.f;
    for (int c = lane; c < K / 8; c += 32) {
        uint4 w[R];
#pragma unroll
        for (int r = 0; r < R; r++) w[r] = __ldg((const uint4 *)(wr + (size_t)r * K + c * 8));
#pragma unroll
        for (int s = 0; s < N; s++) {
            const float *xs = x + (size_t)s * K;
            float4 x0 = __ldg((const float4 *)(xs + c * 8)), x1 = __ldg((const float4 *)(xs + c * 8 + 4));
#pragma unroll
            for (int r = 0; r < R; r++) {
                float a = acc[s][r]; uint4 v = w[r];
                a = fmaf(bf_lo(v.x), x0.x, a); a = fmaf(bf_hi(v.x), x0.y, a);
                a = fmaf(bf_lo(v.y), x0.z, a); a = fmaf(bf_hi(v.y), x0.w, a);
                a = fmaf(bf_lo(v.z), x1.x, a); a = fmaf(bf_hi(v.z), x1.y, a);
                a = fmaf(bf_lo(v.w), x1.z, a); a = fmaf(bf_hi(v.w), x1.w, a);
                acc[s][r] = a;
            }
        }
    }
#pragma unroll
    for (int s = 0; s < N; s++)
#pragma unroll
        for (int r = 0; r < R; r++) acc[s][r] = warp_sum(acc[s][r]);
    if (lane == 0) {
#pragma unroll
        for (int s = 0; s < N; s++)
#pragma unroll
            for (int r = 0; r < R; r++) {
                int row = t * R + r;
                float *ys_ = y ? y + (size_t)s * ys : 0;
                if (MODE == 0) ys_[row] = acc[s][r];
                else if (MODE == 1) ys_[row] += acc[s][r];
                else {
                    if (ys_) ys_[row] = acc[s][r];
                    uint32_t u = __float_as_uint(acc[s][r]);
                    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                    unsigned long long key = ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)row);
                    atomicMax(&((State *)((char *)st + (size_t)s * sts))->best, key);
                }
            }
    }
}
// x: N sequences x K (stride K); y: N x rows (stride rows); LM head: logits stride ys (0 pointer = not kept)
#define GEMV_MS(N, R) \
extern "C" __global__ void __launch_bounds__(128) k_gemv_ms##N##r##R(const uint16_t *W, const float *x, float *y, int rows, int K) { gemv_ms<N, R, 0>(W, x, y, 0, 0, rows, K, rows); } \
extern "C" __global__ void __launch_bounds__(128) k_gemv_add_ms##N##r##R(const uint16_t *W, const float *x, float *y, int rows, int K) { gemv_ms<N, R, 1>(W, x, y, 0, 0, rows, K, rows); } \
extern "C" __global__ void __launch_bounds__(128) k_lmhead_ms##N##r##R(const uint16_t *W, const float *x, State *st, float *logits, int rows, int K, int sts, int ys) { gemv_ms<N, R, 2>(W, x, logits, st, sts, rows, K, ys); }
GEMV_MS(1, 1) GEMV_MS(2, 1) GEMV_MS(4, 1) GEMV_MS(8, 1)
GEMV_MS(1, 2) GEMV_MS(2, 2) GEMV_MS(4, 2) GEMV_MS(8, 2)
GEMV_MS(1, 4) GEMV_MS(2, 4) GEMV_MS(4, 4)


// bulk copy (staging -> final weights), 16 bytes per thread
// ---- Query-tiled GQA prefill attention (register items 4 + B; ATTN_DESIGN.md), QWEN3_ATTQ=Q ----
// One CTA (128 threads) = one KV head x its 2 query heads x Q query tokens of the pass: 2Q (head, query) pairs share
// every K and V tile (32 positions x 128, fp32, copied to shared memory unchanged). Per pair the arithmetic is
// k_attn_b's, statement for statement: score = the same 4-term float4 dot by lane + warp_sum + * scale, computed by
// warp j % 4 as before (any warp gives the same value); max and exp/sum with thread t striding j = t, t + 128, ...,
// the same warp_max / warp_sum and fixed 4-warp combines; output acc += sc[j] * v[j][t] in ascending j, then / sum.
// Scores: shared memory (S, 2Q x max_ctx floats) when it fits, else a global scratch [T][n_head][max_ctx] (G).
// Requires n_head == 2 * n_kv (Qwen3-1.7B).
template <int Q, bool G>
__device__ __forceinline__ void attn_qt(const State *st, const float *q, const float *kc, const float *vc, float *out,
        int n_head, int n_kv, int max_ctx, int T, float *scr) {
    constexpr int P = 2 * Q;
    extern __shared__ float scs[];
    __shared__ float4 kt[32][32];
    __shared__ float red[8];
    const int hd = 128;
    int kh = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31, y0 = blockIdx.y * Q;
    float4 qv[P]; int np_[P]; float *S[P];
    int nmax = 0;
#pragma unroll
    for (int p = 0; p < P; p++) {
        int y = y0 + p / 2, h = kh * 2 + (p & 1);
        np_[p] = y < T ? (int)st->pos + y + 1 : 0;
        if (np_[p] > nmax) nmax = np_[p];
        qv[p] = y < T ? ((const float4 *)(q + ((size_t)y * n_head + h) * hd))[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        S[p] = G ? scr + ((size_t)(y < T ? y : 0) * n_head + h) * max_ctx : scs + p * max_ctx;
    }
    const float scale = rsqrtf((float)hd);
    for (int j0 = 0; j0 < nmax; j0 += 32) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int idx = t + 128 * i, jj = idx >> 5, l = idx & 31;
            if (j0 + jj < nmax) kt[jj][l] = ((const float4 *)(kc + ((size_t)(j0 + jj) * n_kv + kh) * hd))[l];
        }
        __syncthreads();
        for (int jj = w; jj < 32; jj += 4) {
            int j = j0 + jj;
            float4 kv = kt[jj][lane];
#pragma unroll
            for (int p = 0; p < P; p++) if (j < np_[p]) {
                float s = qv[p].x * kv.x + qv[p].y * kv.y + qv[p].z * kv.z + qv[p].w * kv.w;
                s = warp_sum(s);
                if (lane == 0) S[p][j] = s * scale;
            }
        }
    }
    __syncthreads();
    float sums[P];
#pragma unroll
    for (int p = 0; p < P; p++) {
        sums[p] = 1.f;
        int n = np_[p];
        if (!n) continue;
        float *sc = S[p];
        float m = -1e30f;
        for (int j = t; j < n; j += 128) m = fmaxf(m, sc[j]);
        m = warp_max(m);
        if (lane == 0) red[w] = m;
        __syncthreads();
        m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        __syncthreads();
        float sum = 0.f;
        for (int j = t; j < n; j += 128) { float e = __expf(sc[j] - m); sc[j] = e; sum += e; }
        sum = warp_sum(sum);
        if (lane == 0) red[4 + w] = sum;
        __syncthreads();
        sum = red[4] + red[5] + red[6] + red[7];
        sums[p] = sum;
        __syncthreads();
    }
    float acc[P];
#pragma unroll
    for (int p = 0; p < P; p++) acc[p] = 0.f;
    for (int j0 = 0; j0 < nmax; j0 += 32) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int idx = t + 128 * i, jj = idx >> 5, l = idx & 31;
            if (j0 + jj < nmax) kt[jj][l] = ((const float4 *)(vc + ((size_t)(j0 + jj) * n_kv + kh) * hd))[l];
        }
        __syncthreads();
        int jn = nmax - j0 < 32 ? nmax - j0 : 32;
        for (int jj = 0; jj < jn; jj++) {
            int j = j0 + jj;
            float v = ((const float *)&kt[jj][0])[t];
#pragma unroll
            for (int p = 0; p < P; p++) if (j < np_[p]) acc[p] += S[p][j] * v;
        }
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
        int y = y0 + p / 2, h = kh * 2 + (p & 1);
        if (y < T) out[((size_t)y * n_head + h) * hd + t] = acc[p] / sums[p];
    }
}
#define ATTN_QT(Q) \
extern "C" __global__ void __launch_bounds__(128) k_attn_qt##Q##_s(const State *st, const float *q, const float *kc, const float *vc, float *out, \
        int n_head, int n_kv, int max_ctx, int T, float *scr) { attn_qt<Q, false>(st, q, kc, vc, out, n_head, n_kv, max_ctx, T, scr); } \
extern "C" __global__ void __launch_bounds__(128) k_attn_qt##Q##_g(const State *st, const float *q, const float *kc, const float *vc, float *out, \
        int n_head, int n_kv, int max_ctx, int T, float *scr) { attn_qt<Q, true>(st, q, kc, vc, out, n_head, n_kv, max_ctx, T, scr); }
ATTN_QT(1) ATTN_QT(2) ATTN_QT(4) ATTN_QT(8)

extern "C" __global__ void __launch_bounds__(256) k_copy(const int4 *src, int4 *dst, unsigned long long n16) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (; i < n16; i += stride) dst[i] = src[i];
}
