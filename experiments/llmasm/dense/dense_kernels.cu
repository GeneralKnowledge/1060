// dense_kernels.cu - dense GQA transformer decode kernels for Pascal (sm_61): Qwen3 and Llama-family
// GGUFs (first target MiniCPM5-2B Q4_K_M), launched by dense_pascal.c through the no-CUDA driver path.
// Started as a copy of ../pascal/qwen3_kernels.cu (Q8_0 path unchanged) plus:
//   - Q4_K mat-vec / lm-head (GGUF blocks used as stored: 144 bytes per 256 weights, rows contiguous)
//   - Q6_K mat-vec / lm-head (repacked at load into ql / qh / scales / d planes, 4-byte aligned)
//   - Q4_K embedding lookup
//   - k_qk_rope with switches: QK-norm on/off, NeoX (half split) or adjacent-pair (GGUF llama) RoPE
// Activations stay int8 per 32 values + fp32 scale (as llama.cpp's q8_1 for mmvq), dp4a everywhere.
#ifdef __CUDACC_RTC__
typedef unsigned int uint32_t; typedef signed char int8_t; typedef unsigned char uint8_t;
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


// ---------------------------------------------------------------- K-quants
// Q4_K: d (fp16), dmin (fp16), scales[12] (6-bit scale + 6-bit min for 8 sub-blocks of 32), qs[128]
// (sub-blocks 2j and 2j+1 share qs[32j..32j+32]: low nibbles, then high nibbles). w = d*sc*q - dmin*m.
// scales[12] read as three little-endian words a (bytes 0-3), b (4-7), c (8-11); no arrays (no local memory)
__device__ __forceinline__ void q4k_scale_min(int j, uint32_t a, uint32_t b, uint32_t c, int &sc, int &m) {
    int k = 8 * (j & 3);
    if (j < 4) { sc = (a >> k) & 63; m = (b >> k) & 63; }
    else { sc = ((c >> k) & 0xF) | (((a >> k) >> 6 & 3) << 4); m = ((c >> k) >> 4 & 0xF) | (((b >> k) >> 6 & 3) << 4); }
}
// dot of one 64-weight pair (sub-blocks 2jj, 2jj+1 of super-block b) with the int8 activations
__device__ __forceinline__ float q4k_pair(const uint8_t *blk, int jj, const int8_t *xq, const float *xd, int x0) {
    __half2 dm = *(const __half2 *)blk;
    const uint32_t *sp = (const uint32_t *)(blk + 4);
    uint32_t a = __ldg(sp), b = __ldg(sp + 1), c = __ldg(sp + 2);
    int sc0, m0, sc1, m1;
    q4k_scale_min(2 * jj, a, b, c, sc0, m0); q4k_scale_min(2 * jj + 1, a, b, c, sc1, m1);
    const int4 *qp = (const int4 *)(blk + 16 + 32 * jj);
    int4 w0 = __ldg(qp), w1 = __ldg(qp + 1);
    const int4 *xl = (const int4 *)(xq + x0), *xh = (const int4 *)(xq + x0 + 32);
    int4 a0 = xl[0], a1 = xl[1], b0 = xh[0], b1 = xh[1];
    int wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    int bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    int d0 = 0, d1 = 0, s0 = 0, s1 = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        d0 = __dp4a(wv[i] & 0x0F0F0F0F, av[i], d0);
        d1 = __dp4a((wv[i] >> 4) & 0x0F0F0F0F, bv[i], d1);
        s0 = __dp4a(0x01010101, av[i], s0);
        s1 = __dp4a(0x01010101, bv[i], s1);
    }
    float d = __low2float(dm), dmin = __high2float(dm);
    return xd[x0 / 32] * (d * sc0 * (float)d0 - dmin * m0 * (float)s0)
         + xd[x0 / 32 + 1] * (d * sc1 * (float)d1 - dmin * m1 * (float)s1);
}
__device__ __forceinline__ float q4k_row(const uint8_t *W, int row, int K, const int8_t *xq, const float *xd, int lane) {
    const uint8_t *wr = W + (size_t)row * (K / 256) * 144;
    float acc = 0.f;
    for (int p = lane; p < K / 64; p += 32) acc += q4k_pair(wr + (p >> 2) * 144, p & 3, xq, xd, p * 64);
    return warp_sum(acc);
}
// Q6_K planes per row: ql [K/2], qh [K/4], sc int8 [K/16], d fp16 [K/256]. For a 128-half n of super-block b,
// l in 0..31: w[l] = d*sc[l/16]*(q1-32), w[l+32] = ..sc[l/16+2], w[l+64] = ..sc[+4], w[l+96] = ..sc[+6] with
// q1 = ql[l]&15 | (qh[l]&3)<<4, q2 = ql[l+32]&15 | ((qh[l]>>2)&3)<<4, q3 = ql[l]>>4 | ((qh[l]>>4)&3)<<4,
// q4 = ql[l+32]>>4 | ((qh[l]>>6)&3)<<4. One lane unit = 8 consecutive l of one half = 32 weights.
struct Q6 { const uint8_t *ql, *qh; const int8_t *sc; const __half *d; };
__device__ __forceinline__ float q6k_unit(const Q6 &w, int row, int K, int u, const int8_t *xq, const float *xd) {
    int b = u >> 3, n = (u >> 2) & 1, t = u & 3;
    const uint8_t *ql = w.ql + (size_t)row * (K / 2) + b * 128 + n * 64 + 8 * t;
    const uint8_t *qh = w.qh + (size_t)row * (K / 4) + b * 64 + n * 32 + 8 * t;
    const int8_t *sc = w.sc + (size_t)row * (K / 16) + b * 16 + n * 8 + (t >> 1);
    float d = __half2float(__ldg(w.d + (size_t)row * (K / 256) + b));
    uint2 A = __ldg((const uint2 *)ql), B = __ldg((const uint2 *)(ql + 32)), H = __ldg((const uint2 *)qh);
    int base = b * 256 + n * 128 + 8 * t;
    float acc = 0.f;
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        const int2 xv = *(const int2 *)(xq + base + 32 * g);
        int dot = 0, sum = 0;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            uint32_t a = h ? A.y : A.x, bb = h ? B.y : B.x, hh = h ? H.y : H.x;
            uint32_t q = g == 0 ? ((a & 0x0F0F0F0Fu) | ((hh << 4) & 0x30303030u))
                       : g == 1 ? ((bb & 0x0F0F0F0Fu) | ((hh << 2) & 0x30303030u))
                       : g == 2 ? (((a >> 4) & 0x0F0F0F0Fu) | (hh & 0x30303030u))
                       :          (((bb >> 4) & 0x0F0F0F0Fu) | ((hh >> 2) & 0x30303030u));
            int x = h ? xv.y : xv.x;
            dot = __dp4a((int)q, x, dot);
            sum = __dp4a(0x01010101, x, sum);
        }
        acc += xd[(base + 32 * g) / 32] * d * (float)__ldg(sc + 2 * g) * (float)(dot - 32 * sum);
    }
    return acc;
}
__device__ __forceinline__ float q6k_row(const Q6 &w, int row, int K, const int8_t *xq, const float *xd, int lane) {
    float acc = 0.f;
    for (int u = lane; u < K / 32; u += 32) acc += q6k_unit(w, row, K, u, xq, xd);
    return warp_sum(acc);
}
__device__ __forceinline__ void argmax_put(State *st, float v, int row) {
    uint32_t u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    atomicMax(&st->best, ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)row));
}
// y[r] (+)= W[r,:] . x ; one warp per row, 4 rows per 128-thread block
extern "C" __global__ void __launch_bounds__(128) k_gemv_q4k(const uint8_t *W, const int8_t *xq, const float *xd, float *y, int rows, int K, int add) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    float v = q4k_row(W, row, K, xq, xd, lane);
    if (lane == 0) y[row] = add ? y[row] + v : v;
}
extern "C" __global__ void __launch_bounds__(128) k_lmhead_argmax_q4k(const uint8_t *W, const int8_t *xq, const float *xd, State *st, int rows, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    float v = q4k_row(W, row, K, xq, xd, lane);
    if (lane == 0) argmax_put(st, v, row);
}
extern "C" __global__ void __launch_bounds__(128) k_gemv_q6k(const uint8_t *ql, const uint8_t *qh, const int8_t *sc, const __half *d,
        const int8_t *xq, const float *xd, float *y, int rows, int K, int add) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    Q6 w = {ql, qh, sc, d};
    float v = q6k_row(w, row, K, xq, xd, lane);
    if (lane == 0) y[row] = add ? y[row] + v : v;
}
extern "C" __global__ void __launch_bounds__(128) k_lmhead_argmax_q6k(const uint8_t *ql, const uint8_t *qh, const int8_t *sc, const __half *d,
        const int8_t *xq, const float *xd, State *st, int rows, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    Q6 w = {ql, qh, sc, d};
    float v = q6k_row(w, row, K, xq, xd, lane);
    if (lane == 0) argmax_put(st, v, row);
}
// x = dequant(Q4_K embedding row of st->token)
extern "C" __global__ void __launch_bounds__(256) k_embed_q4k(const State *st, const uint8_t *E, float *x, int dim) {
    const uint8_t *row = E + (size_t)st->token * (dim / 256) * 144;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const uint8_t *blk = row + (i >> 8) * 144;
        int r = i & 255, jj = r >> 6, hi = (r >> 5) & 1, k = r & 31;
        const uint32_t *sp = (const uint32_t *)(blk + 4);
        int sc, m; q4k_scale_min(2 * jj + hi, sp[0], sp[1], sp[2], sc, m);
        int q = (blk[16 + 32 * jj + k] >> (4 * hi)) & 15;
        __half2 dm = *(const __half2 *)blk;
        x[i] = __low2float(dm) * sc * q - __high2float(dm) * m;
    }
}

// per-head optional RMSNorm of q and k (Qwen3), RoPE, write k and v into the cache at pos.
// rope_pairs = 0: NeoX (pairs i, i+64; Qwen3, K2-Horizon); 1: adjacent pairs (2i, 2i+1; GGUF llama/granite,
// whose converter permuted Q/K for llama.cpp's NORM rope). grid = n_head + n_kv, block = head_dim (128)
extern "C" __global__ void __launch_bounds__(128) k_qk_rope(const State *st, const float *qkv, const float *qn, const float *kn,
        float *q, float *kc, float *vc, int n_head, int n_kv, float eps, float theta, int qk_norm, int rope_pairs) {
    __shared__ float red[4];
    __shared__ float buf[128];
    int h = blockIdx.x, t = threadIdx.x;
    const int hd = 128;
    uint32_t pos = st->pos;
    bool isq = h < n_head;
    int kh = h - n_head;
    const float *src = isq ? qkv + h * hd : qkv + n_head * hd + kh * hd;
    float v = src[t];
    if (qk_norm) {
        float ss = warp_sum(v * v);
        if ((t & 31) == 0) red[t >> 5] = ss;
        __syncthreads();
        float tot = red[0] + red[1] + red[2] + red[3];
        v = v * rsqrtf(tot / hd + eps) * (isq ? qn[t] : kn[t]);
    }
    buf[t] = v;
    __syncthreads();
    int i = rope_pairs ? (t >> 1) : (t & 63);
    float freq = powf(theta, -2.f * i / hd);
    float ang = pos * freq, c, s;
    sincosf(ang, &s, &c);
    float o;
    if (rope_pairs) o = (t & 1) ? buf[t] * c + buf[t - 1] * s : buf[t] * c - buf[t + 1] * s;
    else o = (t < 64) ? buf[t] * c - buf[t + 64] * s : buf[t] * c + buf[t - 64] * s;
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
