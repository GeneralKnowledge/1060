// qwen3_kernels.cu - Qwen3 dense decode kernels for Pascal (sm_61), launched by
// qwen3_pascal.c through the no-CUDA driver path (raw QMDs, no libcuda).
// Weights are Q8_0 repacked per row as [K int8] + [K/32 fp16 scales] (llm.asm's
// .asmbin layout); activations are quantized to int8 per 32-block for dp4a.
// One token = one static pushbuffer; dynamic values (token, pos) live in State.
#ifdef __CUDACC_RTC__
typedef unsigned int uint32_t; typedef signed char int8_t;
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

// x = dequant(embedding row of st->token)
extern "C" __global__ void __launch_bounds__(256) k_embed(const State *st, const int8_t *qs, const __half *d, float *x, int dim) {
    uint32_t tok = st->token;
    const int8_t *row = qs + (size_t)tok * dim;
    const __half *rd = d + (size_t)tok * (dim / 32);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) x[i] = (float)row[i] * __half2float(rd[i / 32]);
}

// xq/xd = quantize(rmsnorm(x) * w); one block of 1024 threads
extern "C" __global__ void __launch_bounds__(1024) k_rmsnorm_q(const float *x, const float *w, int8_t *xq, float *xd, int n, float eps) {
    __shared__ float red[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 1024) { float v = x[i]; ss += v * v; }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) { float v = red[threadIdx.x]; v = warp_sum(v); if (threadIdx.x == 0) red[0] = v; }
    __syncthreads();
    float scale = rsqrtf(red[0] / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) {   // a warp covers 32 consecutive elements = one Q8 block
        float v = x[i] * scale * w[i];
        float amax = warp_max(fabsf(v));
        float dq = amax / 127.f;
        float inv = dq > 0.f ? 1.f / dq : 0.f;
        xq[i] = (int8_t)__float2int_rn(v * inv);
        if ((i & 31) == 0) xd[i / 32] = dq;
    }
}

// y[r] (+)= sum_k W[r,k] * x[k]; one warp per row, 4 rows per block, dp4a
template <bool ADD>
__device__ __forceinline__ void gemv_q8(const int8_t *qs, const __half *d, const int8_t *xq, const float *xd, float *y, int rows, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int8_t *wr = qs + (size_t)row * K;
    const __half *dr = d + (size_t)row * (K / 32);
    float acc = 0.f;
    for (int b = lane; b < K / 32; b += 32) {
        const int4 *wp = (const int4 *)(wr + b * 32);
        const int4 *xp = (const int4 *)(xq + b * 32);
        int4 w0 = __ldg(wp), w1 = __ldg(wp + 1);
        int4 x0 = xp[0], x1 = xp[1];
        int s = 0;
        s = __dp4a(w0.x, x0.x, s); s = __dp4a(w0.y, x0.y, s); s = __dp4a(w0.z, x0.z, s); s = __dp4a(w0.w, x0.w, s);
        s = __dp4a(w1.x, x1.x, s); s = __dp4a(w1.y, x1.y, s); s = __dp4a(w1.z, x1.z, s); s = __dp4a(w1.w, x1.w, s);
        acc += (float)s * __half2float(__ldg(dr + b)) * xd[b];
    }
    acc = warp_sum(acc);
    if (lane == 0) { if (ADD) y[row] += acc; else y[row] = acc; }
}
extern "C" __global__ void __launch_bounds__(128) k_gemv(const int8_t *qs, const __half *d, const int8_t *xq, const float *xd, float *y, int rows, int K) {
    gemv_q8<false>(qs, d, xq, xd, y, rows, K);
}
extern "C" __global__ void __launch_bounds__(128) k_gemv_add(const int8_t *qs, const __half *d, const int8_t *xq, const float *xd, float *y, int rows, int K) {
    gemv_q8<true>(qs, d, xq, xd, y, rows, K);
}

// lm_head + argmax: logit per row, atomicMax of an orderable key (ties -> lowest index)
extern "C" __global__ void __launch_bounds__(128) k_lmhead_argmax(const int8_t *qs, const __half *d, const int8_t *xq, const float *xd, State *st, int rows, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int8_t *wr = qs + (size_t)row * K;
    const __half *dr = d + (size_t)row * (K / 32);
    float acc = 0.f;
    for (int b = lane; b < K / 32; b += 32) {
        const int4 *wp = (const int4 *)(wr + b * 32);
        const int4 *xp = (const int4 *)(xq + b * 32);
        int4 w0 = __ldg(wp), w1 = __ldg(wp + 1);
        int4 x0 = xp[0], x1 = xp[1];
        int s = 0;
        s = __dp4a(w0.x, x0.x, s); s = __dp4a(w0.y, x0.y, s); s = __dp4a(w0.z, x0.z, s); s = __dp4a(w0.w, x0.w, s);
        s = __dp4a(w1.x, x1.x, s); s = __dp4a(w1.y, x1.y, s); s = __dp4a(w1.z, x1.z, s); s = __dp4a(w1.w, x1.w, s);
        acc += (float)s * __half2float(__ldg(dr + b)) * xd[b];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        uint32_t u = __float_as_uint(acc);
        u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        unsigned long long key = ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)row);
        atomicMax(&st->best, key);
    }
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

// h = silu(gate) * up, quantized to int8 blocks for the down projection
extern "C" __global__ void __launch_bounds__(256) k_swiglu_q(const float *gu, int8_t *xq, float *xd, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // n is a multiple of 256
    float g = gu[i], u = gu[n + i];
    float v = g / (1.f + __expf(-g)) * u;
    float amax = warp_max(fabsf(v));
    float dq = amax / 127.f;
    float inv = dq > 0.f ? 1.f / dq : 0.f;
    xq[i] = (int8_t)__float2int_rn(v * inv);
    if ((i & 31) == 0) xd[i / 32] = dq;
}

// quantize a float vector (attention output) to int8 blocks
extern "C" __global__ void __launch_bounds__(256) k_quant(const float *x, int8_t *xq, float *xd, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float amax = warp_max(fabsf(v));
    float dq = amax / 127.f;
    float inv = dq > 0.f ? 1.f / dq : 0.f;
    xq[i] = (int8_t)__float2int_rn(v * inv);
    if ((i & 31) == 0) xd[i / 32] = dq;
}

// bulk copy (staging -> final weights), 16 bytes per thread
extern "C" __global__ void __launch_bounds__(256) k_copy(const int4 *src, int4 *dst, unsigned long long n16) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (; i < n16; i += stride) dst[i] = src[i];
}
