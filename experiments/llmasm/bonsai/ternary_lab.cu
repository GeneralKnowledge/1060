// ternary_lab.cu - "precomputed ternary execution" lab (thread "Cut GPU work per token for ternary Bonsai").
// Standalone sm_61 module (own cubin, not part of the engine): five ways to compute y = W x for a ternary
// Bonsai matrix on Pascal, every one BIT-IDENTICAL to the engine's PTQ1_0 decode mat-vec (k_ptq1d_r8).
//
// Why bit-identical is possible: the engine quantises the activation to int8 per 32-block (xq, permuted slots,
// see bonsai_kernels.cu) with a float pair xf = {d_x, d_x * sum q}. Per 32-weight sub-block k the engine computes
// the INTEGER s_k = sum code_i * q_i (code = trit + 1 in {0,1,2}), then the float tail
//     acc += d_x * (float)s_k - d_x*sum q,   block value = d_w * acc,   acc[row] += block value (fixed order),
// then a fixed warp butterfly. Every variant here computes the same integer s_k a different way (integer adds are
// order-free) and keeps the float tail, the lane -> (row, block) assignment and the reductions unchanged.
//
//   A  k_tl_a_r*    control: the engine's PTQ1_0 base-3 decode (mul3 shift-add) + dp4a, 28 B / 128 weights
//   B  k_tl_b_r*    two planes P (w = +1) and N (w = -1), 16 + 16 B: masks select activations, dp4a adds them:
//                   s = sum(selected by P) - sum(selected by N) + sum q
//   C  k_tl_c_r*    4-weight subset LUT: per 4 activations the 16 subset sums L[e] (int16) are built in shared
//                   memory by each CTA; s = sum L[P nibble] - L[N nibble] + sum q; same 32 B of P/N nibbles
//   D  k_tl_d_r*    tiled LUT: the subset tables are built ONCE per activation by k_tl_build (global memory,
//                   reusable by every matrix with that input, e.g. ffn_gate + ffn_up) and copied per CTA
//   E  k_tl_e_r*    planes kept in dp4a shape: 2-bit codes pre-positioned so ONE AND feeds each dp4a
//                   (code planes scaled by 4^s, per-plane accumulators shifted back exactly), 32 B
// B/C/D/E store the fp16 weight scale in a separate array (2 B per block): 34 B per 128 weights vs A's 28 B.
// C and D need K/128 to be a multiple of 32 (the 9B FFN: K = 4096 and 12288). No local memory anywhere.
#ifdef __CUDACC_RTC__
typedef unsigned int uint32_t; typedef signed char int8_t; typedef unsigned char uint8_t; typedef unsigned short uint16_t;
#else
#include <stdint.h>
#endif
#include <cuda_fp16.h>

#define TL_NW 8
#define TL_CW(nb) ((nb) * 41 + (((nb) + 31) >> 5) * 16 + 1)   // = PTQ1C2_CW (engine staging layout)

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ uint32_t mul3(uint32_t x) {
    uint32_t r; asm("{ .reg .u32 t; shl.b32 t, %1, 1; add.u32 %0, t, %1; }" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ int dp4a_us(uint32_t a, uint32_t b, int c) {   // unsigned weight bytes x signed activations
    int d; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ float tl_h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// ---- staging (A/B/E): the engine's ptq1n_stage for one column, plus (B) the integer sum q per sub-block after it
__device__ __forceinline__ void tl_stage(uint32_t *sh, const int8_t *xq, const float2 *xf, int nb, int cw, bool sumq) {
    const uint32_t *xw = (const uint32_t *)xq;
    for (int i = threadIdx.x; i < nb * 32; i += blockDim.x) {
        int b = i >> 5, j = i & 31;
        sh[b * 41 + (b >> 5) * 16 + j] = __ldg(xw + i);
    }
    for (int i = threadIdx.x; i < nb * 4; i += blockDim.x) {
        int b = i >> 2, k = i & 3;
        float2 f = __ldg(xf + i);
        uint32_t *o = sh + b * 41 + (b >> 5) * 16;
        o[32 + k] = __float_as_uint(f.x);
        o[36 + k] = __float_as_uint(f.y);
        if (sumq) {
            int s = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s = __dp4a((int)__ldg(xw + i * 8 + w), 0x01010101, s);
            sh[cw + i] = (uint32_t)s;
        }
    }
    __syncthreads();
}

// the engine's float tail, written exactly as in ptq1_blockn (same expression shape -> same FFMA/FADD sequence)
__device__ __forceinline__ float tl_tail(const uint32_t *y0, const int (&s)[4], float dw) {
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) acc += __uint_as_float(y0[32 + k]) * (float)s[k] - __uint_as_float(y0[36 + k]);
    return dw * acc;
}

// ---- A: engine block decode (ptq1_blockn<1> verbatim)
__device__ __forceinline__ float tl_block_a(const uint32_t *wp, const uint16_t *, int, const uint32_t *y0, const uint32_t *) {
    uint32_t w[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) w[j] = __ldg(wp + j);
    int s[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t lo = __byte_perm(w[g], 0, 0x4140), hi = __byte_perm(w[g], 0, 0x4342);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t a = mul3(lo), b = mul3(hi);
            lo = a & 0x00ff00ffu; hi = b & 0x00ff00ffu;
            int q = (int)__byte_perm(a, b, 0x7531);
            const int e = t * 16 + 4 * g;
            s[e >> 5] = __dp4a(q, (int)y0[e >> 2], s[e >> 5]);
        }
    }
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t lo = __byte_perm(w[4 + g], 0, 0x4140), hi = __byte_perm(w[4 + g], 0, 0x4342);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t a = mul3(lo), b = mul3(hi);
            lo = a & 0x00ff00ffu; hi = b & 0x00ff00ffu;
            int q = (int)__byte_perm(a, b, 0x7531);
            const int e = 80 + t * 8 + 4 * g;
            s[e >> 5] = __dp4a(q, (int)y0[e >> 2], s[e >> 5]);
        }
    }
    {
        uint32_t v = (w[6] & 0xffu) | (((w[6] >> 8) & 0xffu) << 16);
        #pragma unroll
        for (int t = 0; t < 4; t += 2) {
            uint32_t a = mul3(v); v = a & 0x00ff00ffu;
            uint32_t b = mul3(v); v = b & 0x00ff00ffu;
            int q = (int)__byte_perm(a, b, 0x7531);
            s[3] = __dp4a(q, (int)y0[30 + t / 2], s[3]);
        }
    }
    return tl_tail(y0, s, tl_h2f((uint16_t)(w[6] >> 16)));
}

// ---- B: two planes. Words P0..P3, N0..N3 (word m = sub-block m); byte b, bit t of word m = staged word 8m+t, byte b.
// (plane >> t) & 0x01010101 selects the 4 weights of word 8m+t as 0/1 bytes -> dp4a sums the selected activations:
// s = dp4a-sum(P) - dp4a-sum(N) + sum q (per 4 weights: 2 x (shift, AND) + 2 dp4a; no base-3 decode).
__device__ __forceinline__ float tl_block_b(const uint32_t *wp, const uint16_t *wd, int bi, const uint32_t *y0, const uint32_t *sq) {
    uint4 p = __ldg((const uint4 *)wp), n = __ldg((const uint4 *)wp + 1);
    const uint32_t P[4] = {p.x, p.y, p.z, p.w}, N[4] = {n.x, n.y, n.z, n.w};
    int s[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int sp = 0, sn = 0;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t x = y0[8 * m + t];
            sp = dp4a_us((P[m] >> t) & 0x01010101u, x, sp);
            sn = dp4a_us((N[m] >> t) & 0x01010101u, x, sn);
        }
        s[m] = sp - sn + (int)sq[m];
    }
    return tl_tail(y0, s, tl_h2f(__ldg(wd + bi)));
}

// ---- E: 2-bit codes in dp4a shape. Code word m (0..7) byte b bits 2t..2t+1 = code of staged word 4m+t, byte b.
// (c & 0x03030303 << 2t) = code * 4^t per byte -> per-t accumulators, s = a0 + a1/4 + a2/16 + a3/64 (exact).
__device__ __forceinline__ float tl_block_e(const uint32_t *wp, const uint16_t *wd, int bi, const uint32_t *y0, const uint32_t *) {
    uint4 c0 = __ldg((const uint4 *)wp), c1 = __ldg((const uint4 *)wp + 1);
    const uint32_t C[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    int s[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int a[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 2 * k + h;
            #pragma unroll
            for (int t = 0; t < 4; ++t) a[t] = dp4a_us(C[m] & (0x03030303u << (2 * t)), y0[4 * m + t], a[t]);
        }
        s[k] = a[0] + (a[1] >> 2) + (a[2] >> 4) + (a[3] >> 6);
    }
    return tl_tail(y0, s, tl_h2f(__ldg(wd + bi)));
}

// lane-per-block mat-vec skeleton = the engine's gemv_ptq1n<1, R, 0> (same row / block / lane order and reductions).
// WPB = 32-bit words per block in w (A: 7, B/E: 8).
template <int V, int R>
__device__ __forceinline__ void tl_gemv(const uint32_t *W, const uint16_t *WD, const int8_t *xq, const float2 *xf, float *y, int rows, int K) {
    extern __shared__ uint32_t dsh[];
    const int WPB = V == 0 ? 7 : 8;
    const int nb = K >> 7, cw = TL_CW(nb);
    tl_stage(dsh, xq, xf, nb, cw, V == 1);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * TL_NW + warp) * R;
    if (row0 >= rows) return;
    const int nr = rows - row0 < R ? rows - row0 : R;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    const uint32_t *wp = W + (size_t)row0 * nb * WPB + lane * WPB;
    int bi = row0 * nb + lane;
    int b = lane, r = 0;
    while (b >= nb) { b -= nb; ++r; }
    int so = b * 41 + (b >> 5) * 16;
    for (int i = lane; i < nr * nb; i += 32) {
        float v;
        if (V == 0) v = tl_block_a(wp, WD, bi, dsh + so, 0);
        else if (V == 1) v = tl_block_b(wp, WD, bi, dsh + so, dsh + cw + b * 4);
        else v = tl_block_e(wp, WD, bi, dsh + so, 0);
        #pragma unroll
        for (int rr = 0; rr < R; ++rr) if (rr == r) acc[rr] += v;
        wp += 32 * WPB; bi += 32;
        b += 32;
        if (b >= nb) { do { b -= nb; ++r; } while (b >= nb); so = b * 41 + (b >> 5) * 16; }
        else so += 32 * 41 + 16;
    }
    #pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        float a = warp_sum(acc[rr]);
        if (lane == 0 && rr < nr) y[row0 + rr] = a;
    }
}
// grid ceil(rows / (8 R)), block 256, dynamic shared 4 * (TL_CW(K/128) + K/32) bytes
#define TL_K(NAME, V, R) \
extern "C" __global__ void __launch_bounds__(TL_NW * 32) NAME(const uint32_t *w, const uint16_t *wd, const int8_t *xq, const float2 *xf, \
    const uint32_t *tab, float *y, int rows, int K) { tl_gemv<V, R>(w, wd, xq, xf, y, rows, K); }
TL_K(k_tl_a_r4, 0, 4) TL_K(k_tl_a_r8, 0, 8)
TL_K(k_tl_b_r4, 1, 4) TL_K(k_tl_b_r8, 1, 8)
TL_K(k_tl_e_r4, 2, 4) TL_K(k_tl_e_r8, 2, 8)

// ------------------------------------------------------------------------------------------------
// C / D: 4-weight subset lookup tables. For staged activation word j of block b (4 int8 x0..x3, byte order),
// L_j[e] = sum over set bits i of e of x_i (16 entries, |L| <= 508 -> int16). Chunk = 32 consecutive blocks
// (4096 activations): table word ((j >> 1) * 16 + e) * 32 + l holds L[e] of word j of block (chunk * 32 + l),
// low half for even j, high half for odd j -> 8192 words = 32 KB. Lane l only ever reads column l -> every lookup
// is bank-conflict-free whatever the indices. Weights: P0..P3, N0..N3 per block, nibble t of word m = staged word
// 8m+t (bit i = byte i). s_m = sum_t L[P nibble] - L[N nibble] + sum q of sub-block m.
#define TL_TW 8192
__device__ __forceinline__ void tl_build_task(uint32_t *T, const uint32_t *xw, int t) {   // t < 512: lane l, word pair pr
    const int l = t & 31, pr = t >> 5;
    const uint32_t w0 = __ldg(xw + l * 32 + 2 * pr), w1 = __ldg(xw + l * 32 + 2 * pr + 1);
    int a[4], c[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { a[i] = (int)(int8_t)(w0 >> (8 * i)); c[i] = (int)(int8_t)(w1 >> (8 * i)); }
    // 16 subset sums per word, all indices compile-time (a runtime-indexed array would go to local memory)
    int L0[16], L1[16];
    L0[0] = 0; L0[1] = a[0]; L0[2] = a[1]; L0[3] = a[0] + a[1];
    L1[0] = 0; L1[1] = c[0]; L1[2] = c[1]; L1[3] = c[0] + c[1];
    #pragma unroll
    for (int e = 0; e < 4; ++e) { L0[4 + e] = L0[e] + a[2]; L1[4 + e] = L1[e] + c[2]; }
    #pragma unroll
    for (int e = 0; e < 8; ++e) { L0[8 + e] = L0[e] + a[3]; L1[8 + e] = L1[e] + c[3]; }
    #pragma unroll
    for (int e = 0; e < 16; ++e) T[(pr * 16 + e) * 32 + l] = __byte_perm((uint32_t)L0[e], (uint32_t)L1[e], 0x5410);
}
__device__ __forceinline__ float tl_block_lut(const uint32_t *wp, float dw, const uint32_t *T, const float *Fd, const float *Fs, const int *Sq, int lane) {
    uint4 p = __ldg((const uint4 *)wp), n = __ldg((const uint4 *)wp + 1);
    const uint32_t P[4] = {p.x, p.y, p.z, p.w}, N[4] = {n.x, n.y, n.z, n.w};
    const short *Th = (const short *)T + lane * 2;
    int s[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int sp = 0, sn = 0;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int j = 8 * m + t;
            const uint32_t ep = (P[m] >> (4 * t)) & 15u, en = (N[m] >> (4 * t)) & 15u;
            const short *tj = Th + (j >> 1) * 16 * 64 + (j & 1);
            sp += tj[ep * 64]; sn += tj[en * 64];
        }
        s[m] = sp - sn + Sq[m * 32 + lane];
    }
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) acc += Fd[k * 32 + lane] * (float)s[k] - Fs[k * 32 + lane];
    return dw * acc;
}
// GLOBAL = false: C (each CTA builds its chunk table), true: D (copies k_tl_build's table). Chunk-outer loop: row r's
// blocks are still added in the engine's order (chunk 0, 1, 2 = lane's block l, l + 32, l + 64), so bit-identical.
template <int R, bool GLOBAL>
__device__ __forceinline__ void tl_gemv_lut(const uint32_t *W, const uint16_t *WD, const int8_t *xq, const float2 *xf, const uint32_t *tab,
                                            float *y, int rows, int K) {
    __shared__ __align__(16) uint32_t T[TL_TW];
    __shared__ float Fd[128], Fs[128];
    __shared__ int Sq[128];
    const int nb = K >> 7, nch = nb >> 5;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * TL_NW + warp) * R;
    const int nr = row0 >= rows ? 0 : rows - row0 < R ? rows - row0 : R;
    const uint32_t *xw = (const uint32_t *)xq;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int ch = 0; ch < nch; ++ch) {
        if (ch) __syncthreads();
        if (GLOBAL) {
            const uint4 *src = (const uint4 *)(tab + (size_t)ch * (TL_TW + 128));
            for (int i = threadIdx.x; i < TL_TW / 4; i += blockDim.x) ((uint4 *)T)[i] = __ldg(src + i);
            if (threadIdx.x < 128) Sq[threadIdx.x] = (int)__ldg(tab + (size_t)ch * (TL_TW + 128) + TL_TW + threadIdx.x);
        } else {
            for (int t = threadIdx.x; t < 512; t += blockDim.x) tl_build_task(T, xw + (size_t)ch * 32 * 32, t);
            if (threadIdx.x < 128) {
                const int l = threadIdx.x & 31, k = threadIdx.x >> 5;
                int s = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) s = __dp4a((int)__ldg(xw + ((size_t)(ch * 32 + l) * 4 + k) * 8 + w), 0x01010101, s);
                Sq[k * 32 + l] = s;
            }
        }
        if (threadIdx.x < 128) {
            const int l = threadIdx.x & 31, k = threadIdx.x >> 5;
            float2 f = __ldg(xf + (size_t)(ch * 32 + l) * 4 + k);
            Fd[k * 32 + l] = f.x; Fs[k * 32 + l] = f.y;
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < R; ++rr) if (rr < nr) {
            const int bi = (row0 + rr) * nb + ch * 32 + lane;
            acc[rr] += tl_block_lut(W + (size_t)bi * 8, tl_h2f(__ldg(WD + bi)), T, Fd, Fs, Sq, lane);
        }
    }
    #pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        float a = warp_sum(acc[rr]);
        if (lane == 0 && rr < nr) y[row0 + rr] = a;
    }
}
#define TL_LUT(NAME, R, G) \
extern "C" __global__ void __launch_bounds__(TL_NW * 32) NAME(const uint32_t *w, const uint16_t *wd, const int8_t *xq, const float2 *xf, \
    const uint32_t *tab, float *y, int rows, int K) { tl_gemv_lut<R, G>(w, wd, xq, xf, tab, y, rows, K); }
// amortisation sweep: rows per CTA (= rows sharing one table build/copy) = 8 R
TL_LUT(k_tl_c_r1, 1, false) TL_LUT(k_tl_c_r2, 2, false) TL_LUT(k_tl_c_r4, 4, false) TL_LUT(k_tl_c_r8, 8, false) TL_LUT(k_tl_c_r16, 16, false)
TL_LUT(k_tl_d_r1, 1, true) TL_LUT(k_tl_d_r2, 2, true) TL_LUT(k_tl_d_r4, 4, true) TL_LUT(k_tl_d_r8, 8, true) TL_LUT(k_tl_d_r16, 16, true)

// D's table builder: once per activation (per token), K/4096 chunks of 8192 table words + 128 sum-q words.
// grid nch * 2, block 256 (each CTA builds half a chunk: 256 of its 512 tasks) + the sums.
extern "C" __global__ void __launch_bounds__(256) k_tl_build(const int8_t *xq, uint32_t *tab, int K) {
    const int ch = blockIdx.x >> 1, half = blockIdx.x & 1;
    const uint32_t *xw = (const uint32_t *)xq + (size_t)ch * 32 * 32;
    uint32_t *T = tab + (size_t)ch * (TL_TW + 128);
    tl_build_task(T, xw, half * 256 + threadIdx.x);
    if (!half && threadIdx.x < 128) {
        const int l = threadIdx.x & 31, k = threadIdx.x >> 5;
        int s = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s = __dp4a((int)__ldg(xw + (l * 4 + k) * 8 + w), 0x01010101, s);
        T[TL_TW + k * 32 + l] = (uint32_t)s;
    }
}

// activation quantiser and copy, identical to the engine's (bonsai_kernels.cu), so the lab needs only this module
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ int warp_sum_i(int v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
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
extern "C" __global__ void __launch_bounds__(256) k_copy(const int4 *src, int4 *dst, unsigned long long n16) {
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * blockDim.x)
        dst[i] = src[i];
}

// ------------------------------------------------------------------------------------------------
// Multi-column A vs E (2026-12-08, second run): NC activation columns share every weight read (agents, MTP drafts,
// small prefill tiles). The weights of a block are decoded ONCE (A: base-3 decode; E: one AND per code word and plane)
// and feed one dp4a per column. Per column the integer sums, the float tail and the per-row order are A's, so column c
// is bit-identical to k_tl_a_r* on activation c alone. Activations are staged per chunk of 32 blocks (NC columns x
// 32 blocks x 40 words, stride 41: lane l reads its block's words conflict-free), so K/128 must be a multiple of 32.
// Output y[c * rows + row]. V 0 = A, 2 = E (masked planes), 3 = F (E's bytes, shift + mask shared by the columns).
#define TL_MCW (32 * 41 + 1)
template <int V, int NC>
__device__ __forceinline__ void tl_block_mc(const uint32_t *wp, const uint16_t *wd, int bi, const uint32_t *y0, float *o) {
    int s[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c) { s[c][0] = 0; s[c][1] = 0; s[c][2] = 0; s[c][3] = 0; }
    float dw;
    if (V == 0) {
        uint32_t w[7];
        #pragma unroll
        for (int j = 0; j < 7; ++j) w[j] = __ldg(wp + j);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t lo = __byte_perm(w[g], 0, 0x4140), hi = __byte_perm(w[g], 0, 0x4342);
            #pragma unroll
            for (int t = 0; t < 5; ++t) {
                uint32_t a = mul3(lo), b = mul3(hi);
                lo = a & 0x00ff00ffu; hi = b & 0x00ff00ffu;
                int q = (int)__byte_perm(a, b, 0x7531);
                const int e = t * 16 + 4 * g;
                #pragma unroll
                for (int c = 0; c < NC; ++c) s[c][e >> 5] = __dp4a(q, (int)y0[c * TL_MCW + (e >> 2)], s[c][e >> 5]);
            }
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t lo = __byte_perm(w[4 + g], 0, 0x4140), hi = __byte_perm(w[4 + g], 0, 0x4342);
            #pragma unroll
            for (int t = 0; t < 5; ++t) {
                uint32_t a = mul3(lo), b = mul3(hi);
                lo = a & 0x00ff00ffu; hi = b & 0x00ff00ffu;
                int q = (int)__byte_perm(a, b, 0x7531);
                const int e = 80 + t * 8 + 4 * g;
                #pragma unroll
                for (int c = 0; c < NC; ++c) s[c][e >> 5] = __dp4a(q, (int)y0[c * TL_MCW + (e >> 2)], s[c][e >> 5]);
            }
        }
        {
            uint32_t v = (w[6] & 0xffu) | (((w[6] >> 8) & 0xffu) << 16);
            #pragma unroll
            for (int t = 0; t < 4; t += 2) {
                uint32_t a = mul3(v); v = a & 0x00ff00ffu;
                uint32_t b = mul3(v); v = b & 0x00ff00ffu;
                int q = (int)__byte_perm(a, b, 0x7531);
                #pragma unroll
                for (int c = 0; c < NC; ++c) s[c][3] = __dp4a(q, (int)y0[c * TL_MCW + 30 + t / 2], s[c][3]);
            }
        }
        dw = tl_h2f((uint16_t)(w[6] >> 16));
    } else if (V == 3) {   // F: E's layout read Q2_0-style, (c >> 2t) & 0x03030303 (shared by all columns), one accumulator per column
        uint4 c0 = __ldg((const uint4 *)wp), c1 = __ldg((const uint4 *)wp + 1);
        const uint32_t C[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        #pragma unroll
        for (int m = 0; m < 8; ++m)
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t q = (C[m] >> (2 * t)) & 0x03030303u;
                #pragma unroll
                for (int c = 0; c < NC; ++c) s[c][m >> 1] = __dp4a((int)q, (int)y0[c * TL_MCW + 4 * m + t], s[c][m >> 1]);
            }
        dw = tl_h2f(__ldg(wd + bi));
    } else {
        uint4 c0 = __ldg((const uint4 *)wp), c1 = __ldg((const uint4 *)wp + 1);
        const uint32_t C[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int a[NC][4];
            #pragma unroll
            for (int c = 0; c < NC; ++c) { a[c][0] = 0; a[c][1] = 0; a[c][2] = 0; a[c][3] = 0; }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = 2 * k + h;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t q = C[m] & (0x03030303u << (2 * t));
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) a[c][t] = dp4a_us(q, y0[c * TL_MCW + 4 * m + t], a[c][t]);
                }
            }
            #pragma unroll
            for (int c = 0; c < NC; ++c) s[c][k] = a[c][0] + (a[c][1] >> 2) + (a[c][2] >> 4) + (a[c][3] >> 6);
        }
        dw = tl_h2f(__ldg(wd + bi));
    }
    #pragma unroll
    for (int c = 0; c < NC; ++c) o[c] = tl_tail(y0 + c * TL_MCW, s[c], dw);
}
template <int V, int NC, int R>
__device__ __forceinline__ void tl_gemv_mc(const uint32_t *W, const uint16_t *WD, const int8_t *xq, const float2 *xf, float *y, int rows, int K) {
    __shared__ uint32_t S[NC * TL_MCW];
    const int WPB = V == 0 ? 7 : 8;
    const int nb = K >> 7, nch = nb >> 5;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * TL_NW + warp) * R;
    const int nr = row0 >= rows ? 0 : rows - row0 < R ? rows - row0 : R;
    const uint32_t *xw = (const uint32_t *)xq;
    float acc[NC][R];
    #pragma unroll
    for (int c = 0; c < NC; ++c)
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.f;
    for (int ch = 0; ch < nch; ++ch) {
        if (ch) __syncthreads();
        for (int i = threadIdx.x; i < NC * 32 * 32; i += blockDim.x) {   // column c, block l, word j
            const int c = i >> 10, l = (i >> 5) & 31, j = i & 31;
            S[c * TL_MCW + l * 41 + j] = __ldg(xw + (size_t)c * nb * 32 + (size_t)(ch * 32 + l) * 32 + j);
        }
        for (int i = threadIdx.x; i < NC * 32 * 4; i += blockDim.x) {
            const int c = i >> 7, l = (i >> 2) & 31, k = i & 3;
            float2 f = __ldg(xf + (size_t)c * nb * 4 + (size_t)(ch * 32 + l) * 4 + k);
            S[c * TL_MCW + l * 41 + 32 + k] = __float_as_uint(f.x);
            S[c * TL_MCW + l * 41 + 36 + k] = __float_as_uint(f.y);
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < R; ++rr) if (rr < nr) {
            const int bi = (row0 + rr) * nb + ch * 32 + lane;
            float v[NC];
            tl_block_mc<V, NC>(W + (size_t)bi * WPB, WD, bi, S + lane * 41, v);
            #pragma unroll
            for (int c = 0; c < NC; ++c) acc[c][rr] += v[c];
        }
    }
    #pragma unroll
    for (int rr = 0; rr < R; ++rr)
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = warp_sum(acc[c][rr]);
            if (lane == 0 && rr < nr) y[(size_t)c * rows + row0 + rr] = a;
        }
}
#define TL_MC(NAME, V, NC, R) \
extern "C" __global__ void __launch_bounds__(TL_NW * 32) NAME(const uint32_t *w, const uint16_t *wd, const int8_t *xq, const float2 *xf, \
    const uint32_t *tab, float *y, int rows, int K) { tl_gemv_mc<V, NC, R>(w, wd, xq, xf, y, rows, K); }
TL_MC(k_tl_am1_r4, 0, 1, 4) TL_MC(k_tl_am2_r4, 0, 2, 4) TL_MC(k_tl_am4_r2, 0, 4, 2) TL_MC(k_tl_am4_r4, 0, 4, 4) TL_MC(k_tl_am8_r1, 0, 8, 1) TL_MC(k_tl_am8_r2, 0, 8, 2)
TL_MC(k_tl_em1_r4, 2, 1, 4) TL_MC(k_tl_em2_r4, 2, 2, 4) TL_MC(k_tl_em4_r2, 2, 4, 2) TL_MC(k_tl_em4_r4, 2, 4, 4) TL_MC(k_tl_em8_r1, 2, 8, 1) TL_MC(k_tl_em8_r2, 2, 8, 2)
TL_MC(k_tl_fm1_r4, 3, 1, 4) TL_MC(k_tl_fm2_r4, 3, 2, 4) TL_MC(k_tl_fm4_r2, 3, 4, 2) TL_MC(k_tl_fm4_r4, 3, 4, 4) TL_MC(k_tl_fm8_r1, 3, 8, 1) TL_MC(k_tl_fm8_r2, 3, 8, 2)
