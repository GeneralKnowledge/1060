// ptq1_kernels.cuh - PTQ1_0 (PrismML type 143, 1.75 bpw ternary) mat-vec for the no-CUDA Pascal engine.
// Included at the end of bonsai_kernels.cu (one module). Written for the 27B-on-GPU work
// (hetero thread); the decode and launch geometry are the low-bit thread's fork kernel
// (experiments/lowbit/k1/fork-patch/mmvq-ptq1-pascal.cuh: 104-131 GB/s on the 1060).
//
// Block = 128 weights in 28 bytes (7 u32): words 0-3 hold 5 trits per byte (byte k of word g, step t
// -> position t*16 + 4g + k), words 4-5 likewise (position 80 + t*8 + 4g + k), the low two bytes of
// word 6 hold 4 trits each (byte 0 step t -> 120 + 2t, byte 1 -> 121 + 2t), its high half is fp16 d.
// A trit is read as v *= 3; trit = v >> 8; v &= 0xff. Weight = (trit - 1) * d.
//
// "Position" here is the engine's PERMUTED activation slot (slot 4s+p of each 16-group holds element
// 4p+s, see k_quant_q2act): the host repacks every block (ptq1_repack.h) so that the trit at slot
// position is the weight of that slot's element. The kernel is then the fork decode unchanged, fed
// from the engine's xq/xf (int8 per 32 + {d, d*sum q}).
//
// The activation column is staged in shared memory once per CTA (the lever that took the fork from
// 66-88 to 117-131 GB/s): per group of 32 blocks, 40 rows (32 code words, 4 d, 4 d*sum) of 33 words
// (padded: conflict-free both when staging and when lane b reads its block's word j).
// 8 warps x R rows per CTA, one lane per 128-block over the warp's R*nb consecutive blocks.
// K <= PTQ1_MAXK. No local memory (checked with ptxas -v; nvp_launch refuses it anyway).

#define PTQ1_NW 8
#define PTQ1_MAXG 5                    // groups of 32 blocks -> K <= 5 * 32 * 128 = 20480
#define PTQ1_MAXK (PTQ1_MAXG * 32 * 128)
#define PTQ1_GW (40 * 33)              // shared words per group

// x * 3 as shift + add (ISCADD): the compiler emits "x * 3" on sm_61 as two XMADs (16-bit multiplies), which made
// up ~140 of the ~720 SASS instructions of k_ptq1d_r8 per block (cost run 2026-12-08, Q2_0 kernels have none)
__device__ __forceinline__ uint32_t mul3(uint32_t x) {
    uint32_t r; asm("{ .reg .u32 t; shl.b32 t, %1, 1; add.u32 %0, t, %1; }" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ void ptq1_stage(uint32_t *sh, const int8_t *xq, const float2 *xf, int nb) {
    const uint32_t *xw = (const uint32_t *)xq;
    for (int i = threadIdx.x; i < nb * 32; i += blockDim.x) {
        int b = i >> 5, j = i & 31;
        sh[(b >> 5) * PTQ1_GW + j * 33 + (b & 31)] = __ldg(xw + i);
    }
    for (int i = threadIdx.x; i < nb * 4; i += blockDim.x) {
        int b = i >> 2, k = i & 3;
        float2 f = __ldg(xf + i);
        sh[(b >> 5) * PTQ1_GW + (32 + k) * 33 + (b & 31)] = __float_as_uint(f.x);
        sh[(b >> 5) * PTQ1_GW + (36 + k) * 33 + (b & 31)] = __float_as_uint(f.y);
    }
    __syncthreads();
}

// one 128-block against its staged activation (yw = &sh[group base + lane]); returns d_w * sum
__device__ __forceinline__ float ptq1_block(const uint32_t *wp, const uint32_t *yw) {
    uint32_t w[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) w[j] = __ldg(wp + j);
    int s[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t lo = __byte_perm(w[g], 0, 0x4140), hi = __byte_perm(w[g], 0, 0x4342);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t a = lo * 3, b = hi * 3;
            lo = a & 0x00ff00ffu; hi = b & 0x00ff00ffu;
            int q = (int)__byte_perm(a, b, 0x7531);
            const int e = t * 16 + 4 * g;
            s[e >> 5] = __dp4a(q, (int)yw[(e >> 2) * 33], s[e >> 5]);
        }
    }
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t lo = __byte_perm(w[4 + g], 0, 0x4140), hi = __byte_perm(w[4 + g], 0, 0x4342);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t a = lo * 3, b = hi * 3;
            lo = a & 0x00ff00ffu; hi = b & 0x00ff00ffu;
            int q = (int)__byte_perm(a, b, 0x7531);
            const int e = 80 + t * 8 + 4 * g;
            s[e >> 5] = __dp4a(q, (int)yw[(e >> 2) * 33], s[e >> 5]);
        }
    }
    {
        uint32_t v = (w[6] & 0xffu) | (((w[6] >> 8) & 0xffu) << 16);
        #pragma unroll
        for (int t = 0; t < 4; t += 2) {
            uint32_t a = v * 3; v = a & 0x00ff00ffu;
            uint32_t b = v * 3; v = b & 0x00ff00ffu;
            int q = (int)__byte_perm(a, b, 0x7531);
            s[3] = __dp4a(q, (int)yw[(30 + t / 2) * 33], s[3]);
        }
    }
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        acc += __uint_as_float(yw[(32 + k) * 33]) * (float)s[k] - __uint_as_float(yw[(36 + k) * 33]);
    return __half2float(__ushort_as_half((unsigned short)(w[6] >> 16))) * acc;
}

// MODE 0: y = Wx, 1: y += Wx, 2: argmax of Wx into ((State *)y)->best, 3: into ->bestc[0] (bonsai_serve decode head),
// 4: into ->bestm[0] (bonsai_serve MTP draft head, one picked column)
template <int R, int MODE>
__device__ __forceinline__ void gemv_ptq1(const uint32_t *W, const int8_t *xq, const float2 *xf, float *y, int rows, int K) {
    __shared__ uint32_t sh[PTQ1_MAXG * PTQ1_GW];
    const int nb = K >> 7;
    ptq1_stage(sh, xq, xf, nb);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * PTQ1_NW + warp) * R;
    if (row0 >= rows) return;
    const int nr = rows - row0 < R ? rows - row0 : R;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    const uint32_t *base = W + (size_t)row0 * nb * 7;
    int b = lane, r = 0;
    while (b >= nb) { b -= nb; ++r; }
    for (int i = lane; i < nr * nb; i += 32) {
        float v = ptq1_block(base + (size_t)i * 7, sh + (b >> 5) * PTQ1_GW + (b & 31));
        #pragma unroll
        for (int rr = 0; rr < R; ++rr) if (rr == r) acc[rr] += v;
        b += 32;
        while (b >= nb) { b -= nb; ++r; }
    }
    #pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        float a = warp_sum(acc[rr]);
        if (lane == 0 && rr < nr) {
            if (MODE == 0) y[row0 + rr] = a;
            else if (MODE == 1) y[row0 + rr] += a;
            else {
                uint32_t u = __float_as_uint(a);
                u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                unsigned long long *bp = MODE == 2 ? &((State *)y)->best : MODE == 3 ? &((State *)y)->bestc[0] : &((State *)y)->bestm[0];   // 3: the server's k_spec_amax input, 4: MTP draft (k_sv_accept)
                atomicMax(bp, ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)(row0 + rr)));
            }
        }
    }
}
#define GEMV_PTQ1(NAME, R, MODE) \
extern "C" __global__ void __launch_bounds__(PTQ1_NW * 32) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1<R, MODE>(w, xq, xf, y, rows, K); }
GEMV_PTQ1(k_ptq1_r4, 4, 0)
GEMV_PTQ1(k_ptq1_r2, 2, 0)
GEMV_PTQ1(k_ptq1_r1, 1, 0)
GEMV_PTQ1(k_ptq1_add, 4, 1)
GEMV_PTQ1(k_ptq1_add_r2, 2, 1)
GEMV_PTQ1(k_ptq1_argmax, 4, 2)
GEMV_PTQ1(k_ptq1_argc, 4, 3)
GEMV_PTQ1(k_ptq1_argm, 4, 4)
// R = 8 (64 rows per CTA: the activation column is staged once per 64 rows instead of 32; for K = 17408 that
// is 21 KB of staging per 133 KB -> 266 KB of weights). Opt-in: BONSAI_PTQ1_R=8 (bonsai_pascal), ptq1_bench.
GEMV_PTQ1(k_ptq1_r8, 8, 0)
GEMV_PTQ1(k_ptq1_add_r8, 8, 1)

// ------------------------------------------------------------------------------------------------
// Two-column PTQ1_0 mat-vec (bonsai_serve 27B with MTP: the decode pass runs the token + 1 draft). Each
// block's trits are decoded ONCE and fed to both columns' dp4a, so the second column costs little on this
// decode-bound kernel. Per column the arithmetic is gemv_ptq1's, in the same order (same blocks per lane,
// same dp4a chain, same acc and warp_sum): column c is bit-identical to the one-column kernel.
// Staging (dynamic shared memory, both columns): word j of block b of column c at
// c * PTQ1C2_CW(nb) + b * 41 + (b >> 5) * 16 + j (j < 32 code words, 32..35 d, 36..39 d*sum). Stride 41 is
// odd, so lanes reading consecutive blocks hit distinct banks, and the +16 per 32 blocks keeps block b and
// b + 32 apart when one warp's lanes wrap into the next row. K <= PTQ1C2_MAXK (45 KB at K = 17408).
#define PTQ1C2_CW(nb) ((nb) * 41 + (((nb) + 31) >> 5) * 16 + 1)
#define PTQ1C2_MAXK 17408
__device__ __forceinline__ void ptq1n_stage(uint32_t *sh, const int8_t *xq, const float2 *xf, int nb, int cw, int nc) {
    const uint32_t *xw = (const uint32_t *)xq;
    for (int i = threadIdx.x; i < nc * nb * 32; i += blockDim.x) {
        int c = i / (nb * 32), r = i - c * nb * 32, b = r >> 5, j = r & 31;
        sh[c * cw + b * 41 + (b >> 5) * 16 + j] = __ldg(xw + (size_t)c * nb * 32 + r);
    }
    for (int i = threadIdx.x; i < nc * nb * 4; i += blockDim.x) {
        int c = i / (nb * 4), r = i - c * nb * 4, b = r >> 2, k = r & 3;
        float2 f = __ldg(xf + (size_t)c * nb * 4 + r);
        uint32_t *o = sh + c * cw + b * 41 + (b >> 5) * 16;
        o[32 + k] = __float_as_uint(f.x);
        o[36 + k] = __float_as_uint(f.y);
    }
    __syncthreads();
}
// one 128-block against NC columns' staged activations (y0 = column 0's 40 words of this block, column c at
// y0 + c * cw); o[c] = d_w * sum of column c (the arithmetic of ptq1_block per column)
template <int NC>
__device__ __forceinline__ void ptq1_blockn(const uint32_t *wp, const uint32_t *y0, int cw, float *o) {
    uint32_t w[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) w[j] = __ldg(wp + j);
    int s[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c) { s[c][0] = 0; s[c][1] = 0; s[c][2] = 0; s[c][3] = 0; }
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
            for (int c = 0; c < NC; ++c) s[c][e >> 5] = __dp4a(q, (int)y0[c * cw + (e >> 2)], s[c][e >> 5]);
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
            for (int c = 0; c < NC; ++c) s[c][e >> 5] = __dp4a(q, (int)y0[c * cw + (e >> 2)], s[c][e >> 5]);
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
            for (int c = 0; c < NC; ++c) s[c][3] = __dp4a(q, (int)y0[c * cw + 30 + t / 2], s[c][3]);
        }
    }
    float dw = __half2float(__ushort_as_half((unsigned short)(w[6] >> 16)));
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) acc += __uint_as_float(y0[c * cw + 32 + k]) * (float)s[c][k] - __uint_as_float(y0[c * cw + 36 + k]);
        o[c] = dw * acc;
    }
}
// ---- telescoping decode (k_ptq1t_*, BONSAI_PTQ1_DEC=t): the masked decode above spends, per 4 weights, 2 x (v*3),
// 2 x (& 0x00ff00ff), 1 PRMT, 1 dp4a. Without the masks, a 16-bit lane holds A_t = v * 3^t (v <= 255, t <= 5:
// <= 61965, no carry into the next lane) and F_t = A_t >> 8 (byte 1 of the lane) satisfies
// F_t = 3 F_(t-1) + trit_t, so sum_t trit_t x_t = sum_t F_t x_t - 3 sum_t F_(t-1) x_t: two dp4a per step
// (F bytes are unsigned, up to 242: dp4a.u32.s32) and no masks. The integer sums s[k] are exactly the masked
// decode's, so the float tail and the outputs are bit-identical to k_ptq1d_* / k_ptq1_*.
__device__ __forceinline__ int dp4a_us(uint32_t a, uint32_t b, int c) {
    int d; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
template <int NC>
__device__ __forceinline__ void ptq1_blockt(const uint32_t *wp, const uint32_t *y0, int cw, float *o) {
    uint32_t w[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) w[j] = __ldg(wp + j);
    int s[NC][4], u[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c)
        #pragma unroll
        for (int k = 0; k < 4; ++k) { s[c][k] = 0; u[c][k] = 0; }
    #pragma unroll
    for (int g = 0; g < 6; ++g) {
        uint32_t lo = __byte_perm(w[g], 0, 0x4140), hi = __byte_perm(w[g], 0, 0x4342), p = 0;
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            lo = mul3(lo); hi = mul3(hi);
            uint32_t q = __byte_perm(lo, hi, 0x7531);
            const int e = g < 4 ? t * 16 + 4 * g : 80 + t * 8 + 4 * (g - 4);
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                uint32_t x = y0[c * cw + (e >> 2)];
                s[c][e >> 5] = dp4a_us(q, x, s[c][e >> 5]);
                if (t) u[c][e >> 5] = dp4a_us(p, x, u[c][e >> 5]);
            }
            p = q;
        }
    }
    {
        uint32_t a0 = (w[6] & 0xffu) | (((w[6] >> 8) & 0xffu) << 16);
        uint32_t a1 = mul3(a0), a2 = mul3(a1), a3 = mul3(a2), a4 = mul3(a3);
        uint32_t q0 = __byte_perm(a1, a2, 0x7531), p0 = __byte_perm(a0, a1, 0x7531);
        uint32_t q1 = __byte_perm(a3, a4, 0x7531), p1 = __byte_perm(a2, a3, 0x7531);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            uint32_t x0 = y0[c * cw + 30], x1 = y0[c * cw + 31];
            s[c][3] = dp4a_us(q0, x0, s[c][3]); u[c][3] = dp4a_us(p0, x0, u[c][3]);
            s[c][3] = dp4a_us(q1, x1, s[c][3]); u[c][3] = dp4a_us(p1, x1, u[c][3]);
        }
    }
    float dw = __half2float(__ushort_as_half((unsigned short)(w[6] >> 16)));
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) acc += __uint_as_float(y0[c * cw + 32 + k]) * (float)(s[c][k] - 3 * u[c][k]) - __uint_as_float(y0[c * cw + 36 + k]);
        o[c] = dw * acc;
    }
}
// NC columns (1 or 2) from one decode of the trits. MODE 0: y[c * rows + r] = (Wx_c)_r, 1: +=, 3: argmax of
// column c into ((State *)y)->bestc[c], 4: (NC 1) into ->bestm[0]
template <int NC, int R, int MODE, int DEC = 0>
__device__ __forceinline__ void gemv_ptq1n(const uint32_t *W, const int8_t *xq, const float2 *xf, float *y, int rows, int K) {
    extern __shared__ uint32_t dsh[];
    const int nb = K >> 7, cw = PTQ1C2_CW(nb);
    ptq1n_stage(dsh, xq, xf, nb, cw, NC);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * PTQ1_NW + warp) * R;
    if (row0 >= rows) return;
    const int nr = rows - row0 < R ? rows - row0 : R;
    float acc[NC][R];
    #pragma unroll
    for (int c = 0; c < NC; ++c)
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.f;
    // running weight pointer and staging offset (no per-block 64-bit multiply / b * 41: those were XMADs on sm_61)
    const uint32_t *wp = W + (size_t)row0 * nb * 7 + lane * 7;
    int b = lane, r = 0;
    while (b >= nb) { b -= nb; ++r; }
    int so = b * 41 + (b >> 5) * 16;
    for (int i = lane; i < nr * nb; i += 32) {
        float v[NC];
        if (DEC) ptq1_blockt<NC>(wp, dsh + so, cw, v);
        else ptq1_blockn<NC>(wp, dsh + so, cw, v);
        #pragma unroll
        for (int rr = 0; rr < R; ++rr) if (rr == r) {
            #pragma unroll
            for (int c = 0; c < NC; ++c) acc[c][rr] += v[c];
        }
        wp += 32 * 7;
        b += 32;
        if (b >= nb) { do { b -= nb; ++r; } while (b >= nb); so = b * 41 + (b >> 5) * 16; }
        else so += 32 * 41 + 16;
    }
    #pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = warp_sum(acc[c][rr]);
            if (lane == 0 && rr < nr) {
                if (MODE == 0) y[(size_t)c * rows + row0 + rr] = a;
                else if (MODE == 1) y[(size_t)c * rows + row0 + rr] += a;
                else {
                    uint32_t u = __float_as_uint(a);
                    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                    unsigned long long *bp = MODE == 3 ? &((State *)y)->bestc[c] : &((State *)y)->bestm[0];
                    atomicMax(bp, ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)(row0 + rr)));
                }
            }
        }
    }
}
#define GEMV_PTQ1N(NAME, NC, R, MODE) \
extern "C" __global__ void __launch_bounds__(PTQ1_NW * 32) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1n<NC, R, MODE>(w, xq, xf, y, rows, K); }
// grid ceil(rows / (8 R)), block 256, dynamic shared 4 * NC * PTQ1C2_CW(K / 128) bytes
GEMV_PTQ1N(k_ptq1c2_set, 2, 4, 0)
GEMV_PTQ1N(k_ptq1c2_add, 2, 4, 1)
GEMV_PTQ1N(k_ptq1c2_arg, 2, 4, 3)
// 3 and 4 columns, same template (2026-12-08: the c2 verify beat vc2 by 6% on the 9B MTP pass; 3 columns = adaptive
// MTP's 2-draft pass, 3-4 = agent passes): per column the arithmetic of k_ptq1c2 / k_ptq1d. Dynamic shared
// 4 * NC * PTQ1C2_CW(K / 128) <= 48 KiB: 3 columns K <= 12288 (9B ffn_down fits), 4 columns K <= 9216.
GEMV_PTQ1N(k_ptq1c3_set, 3, 4, 0) GEMV_PTQ1N(k_ptq1c3_add, 3, 4, 1) GEMV_PTQ1N(k_ptq1c3_arg, 3, 4, 3)
GEMV_PTQ1N(k_ptq1c4_set, 4, 4, 0) GEMV_PTQ1N(k_ptq1c4_add, 4, 4, 1)
// one column with staging sized to K (BONSAI_PTQ1_DYN=1): the static 26 KB of gemv_ptq1 (sized for K 20480) caps
// it at 3 CTAs per SM; K 5120 needs 6.7 KB. Same arithmetic as k_ptq1_r4 / _r8 (bit-identical output).
GEMV_PTQ1N(k_ptq1d_r4, 1, 4, 0) GEMV_PTQ1N(k_ptq1d_add, 1, 4, 1) GEMV_PTQ1N(k_ptq1d_argc, 1, 4, 3) GEMV_PTQ1N(k_ptq1d_argm, 1, 4, 4)
GEMV_PTQ1N(k_ptq1d_r8, 1, 8, 0) GEMV_PTQ1N(k_ptq1d_add_r8, 1, 8, 1)
GEMV_PTQ1N(k_ptq1d_r2, 1, 2, 0)
// one row per warp (R = 1): 8 rows per CTA, for the small 9B mat-vecs (attention k / v: 1024 rows -> 16 CTAs at R = 8,
// fewer than the 10 SMs x 8 CTAs the GPU holds). Same arithmetic, bit-identical.
GEMV_PTQ1N(k_ptq1d_r1, 1, 1, 0) GEMV_PTQ1N(k_ptq1d_add_r1, 1, 1, 1)
// telescoping decode (ptq1_blockt): same launch geometry and shared staging as k_ptq1d_* / k_ptq1c2_*, bit-identical;
// min 8 CTAs of 256 per SM = 32 registers (without the hint _r8 took 38 -> 75% occupancy)
#define GEMV_PTQ1T(NAME, NC, R, MODE) \
extern "C" __global__ void __launch_bounds__(PTQ1_NW * 32, 8) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1n<NC, R, MODE, 1>(w, xq, xf, y, rows, K); }
GEMV_PTQ1T(k_ptq1t_r4, 1, 4, 0) GEMV_PTQ1T(k_ptq1t_add, 1, 4, 1) GEMV_PTQ1T(k_ptq1t_argc, 1, 4, 3) GEMV_PTQ1T(k_ptq1t_argm, 1, 4, 4)
GEMV_PTQ1T(k_ptq1t_r8, 1, 8, 0) GEMV_PTQ1T(k_ptq1t_add_r8, 1, 8, 1)
GEMV_PTQ1T(k_ptq1t_r2, 1, 2, 0) GEMV_PTQ1T(k_ptq1t_r1, 1, 1, 0) GEMV_PTQ1T(k_ptq1t_add_r1, 1, 1, 1)
// 2 columns: default register allocation (48 regs; a min-blocks hint of 1 gave 62)
#define GEMV_PTQ1TC2(NAME, MODE) \
extern "C" __global__ void __launch_bounds__(PTQ1_NW * 32) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1n<2, 4, MODE, 1>(w, xq, xf, y, rows, K); }
GEMV_PTQ1TC2(k_ptq1tc2_set, 0) GEMV_PTQ1TC2(k_ptq1tc2_add, 1) GEMV_PTQ1TC2(k_ptq1tc2_arg, 3)

// ------------------------------------------------------------------------------------------------
// Vector-load variant (BONSAI_PTQ1_VEC=1): the staged activations of a block are 40 CONTIGUOUS words at a 16-byte
// aligned base (stride 44 words per block, no group offset), so a lane reads them with 10 128-bit shared loads
// instead of 40 32-bit ones. LDS.128 is served per quarter-warp: 8 consecutive blocks start at banks 12 b mod 32
// (44 words = 11 x 16 B, 11 odd), i.e. 8 different 16-byte bank groups -> conflict-free. Same values, same dp4a
// chains, same float tail, same lane/row assignment and reductions as gemv_ptq1 / gemv_ptq1n: bit-identical.
#define PTQ1V_CW(nb) ((nb) * 44)
__device__ __forceinline__ void ptq1v_stage(uint32_t *sh, const int8_t *xq, const float2 *xf, int nb, int cw, int nc) {
    const uint32_t *xw = (const uint32_t *)xq;
    for (int i = threadIdx.x; i < nc * nb * 32; i += blockDim.x) {
        int c = i / (nb * 32), r = i - c * nb * 32, b = r >> 5, j = r & 31;
        sh[c * cw + b * 44 + j] = __ldg(xw + (size_t)c * nb * 32 + r);
    }
    for (int i = threadIdx.x; i < nc * nb * 4; i += blockDim.x) {
        int c = i / (nb * 4), r = i - c * nb * 4, b = r >> 2, k = r & 3;
        float2 f = __ldg(xf + (size_t)c * nb * 4 + r);
        uint32_t *o = sh + c * cw + b * 44;
        o[32 + k] = __float_as_uint(f.x);
        o[36 + k] = __float_as_uint(f.y);
    }
    __syncthreads();
}
__device__ __forceinline__ uint32_t u4c(const uint4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
#define YV(c, word) u4c(y[c][(word) >> 2], (word) & 3)
template <int NC>
__device__ __forceinline__ void ptq1_blockv(const uint32_t *wp, const uint32_t *y0, int cw, float *o) {
    uint32_t w[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) w[j] = __ldg(wp + j);
    uint4 y[NC][10];
    #pragma unroll
    for (int c = 0; c < NC; ++c)
        #pragma unroll
        for (int k = 0; k < 10; ++k) y[c][k] = ((const uint4 *)(y0 + c * cw))[k];
    int s[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c) { s[c][0] = 0; s[c][1] = 0; s[c][2] = 0; s[c][3] = 0; }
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
            for (int c = 0; c < NC; ++c) s[c][e >> 5] = __dp4a(q, (int)YV(c, e >> 2), s[c][e >> 5]);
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
            for (int c = 0; c < NC; ++c) s[c][e >> 5] = __dp4a(q, (int)YV(c, e >> 2), s[c][e >> 5]);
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
            for (int c = 0; c < NC; ++c) s[c][3] = __dp4a(q, (int)YV(c, 30 + t / 2), s[c][3]);
        }
    }
    float dw = __half2float(__ushort_as_half((unsigned short)(w[6] >> 16)));
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) acc += __uint_as_float(YV(c, 32 + k)) * (float)s[c][k] - __uint_as_float(YV(c, 36 + k));
        o[c] = dw * acc;
    }
}
#undef YV
template <int NC, int R, int MODE>
__device__ __forceinline__ void gemv_ptq1v(const uint32_t *W, const int8_t *xq, const float2 *xf, float *y, int rows, int K) {
    extern __shared__ uint4 dsh4[];
    uint32_t *dsh = (uint32_t *)dsh4;
    const int nb = K >> 7, cw = PTQ1V_CW(nb);
    ptq1v_stage(dsh, xq, xf, nb, cw, NC);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * PTQ1_NW + warp) * R;
    if (row0 >= rows) return;
    const int nr = rows - row0 < R ? rows - row0 : R;
    float acc[NC][R];
    #pragma unroll
    for (int c = 0; c < NC; ++c)
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.f;
    const uint32_t *base = W + (size_t)row0 * nb * 7;
    int b = lane, r = 0;
    while (b >= nb) { b -= nb; ++r; }
    for (int i = lane; i < nr * nb; i += 32) {
        float v[NC];
        ptq1_blockv<NC>(base + (size_t)i * 7, dsh + b * 44, cw, v);
        #pragma unroll
        for (int rr = 0; rr < R; ++rr) if (rr == r) {
            #pragma unroll
            for (int c = 0; c < NC; ++c) acc[c][rr] += v[c];
        }
        b += 32;
        while (b >= nb) { b -= nb; ++r; }
    }
    #pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = warp_sum(acc[c][rr]);
            if (lane == 0 && rr < nr) {
                if (MODE == 0) y[(size_t)c * rows + row0 + rr] = a;
                else if (MODE == 1) y[(size_t)c * rows + row0 + rr] += a;
                else {
                    uint32_t u = __float_as_uint(a);
                    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                    unsigned long long *bp = MODE == 3 ? &((State *)y)->bestc[c] : &((State *)y)->bestm[0];
                    atomicMax(bp, ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)(row0 + rr)));
                }
            }
        }
    }
}
#define GEMV_PTQ1V(NAME, NC, R, MODE) \
extern "C" __global__ void __launch_bounds__(PTQ1_NW * 32) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1v<NC, R, MODE>(w, xq, xf, y, rows, K); }
// grid ceil(rows / (8 R)), block 256, dynamic shared 4 * NC * PTQ1V_CW(K / 128) bytes (2 columns: K <= 17408)
GEMV_PTQ1V(k_ptq1v_r4, 1, 4, 0) GEMV_PTQ1V(k_ptq1v_add, 1, 4, 1) GEMV_PTQ1V(k_ptq1v_argc, 1, 4, 3) GEMV_PTQ1V(k_ptq1v_argm, 1, 4, 4)
GEMV_PTQ1V(k_ptq1v_r8, 1, 8, 0) GEMV_PTQ1V(k_ptq1v_add_r8, 1, 8, 1)
GEMV_PTQ1V(k_ptq1vc2_set, 2, 4, 0) GEMV_PTQ1V(k_ptq1vc2_add, 2, 4, 1) GEMV_PTQ1V(k_ptq1vc2_arg, 2, 4, 3)
// Phased staging (3-4 columns with K too large for 48 KiB, 9B ffn_down K 12288): blocks [b0, b0 + nbp) of every column
// are staged, every lane processes its (row, block) items of that range, then the next range. A lane's blocks of a row
// are the same set as in gemv_ptq1v and still come in increasing order (the ranges increase), so every accumulation
// happens in the same order: bit-identical per column to k_ptq1vc2 / k_ptq1d. nbp = PTQ1VP_NBP(nb, NC) (host: same).
#define PTQ1VP_MAXB(NC) (49152 / (4 * (NC) * 44))
#define PTQ1VP_NBP(nb, NC) (((nb) + ((nb) + PTQ1VP_MAXB(NC) - 1) / PTQ1VP_MAXB(NC) - 1) / (((nb) + PTQ1VP_MAXB(NC) - 1) / PTQ1VP_MAXB(NC)))
template <int NC, int R, int MODE>
__device__ __forceinline__ void gemv_ptq1vp(const uint32_t *W, const int8_t *xq, const float2 *xf, float *y, int rows, int K) {
    extern __shared__ uint4 dsh4[];
    uint32_t *dsh = (uint32_t *)dsh4;
    const int nb = K >> 7, nbp = PTQ1VP_NBP(nb, NC), cw = PTQ1V_CW(nbp);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * PTQ1_NW + warp) * R;
    const int nr = row0 >= rows ? 0 : rows - row0 < R ? rows - row0 : R;
    float acc[NC][R];
    #pragma unroll
    for (int c = 0; c < NC; ++c)
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.f;
    const uint32_t *base = W + (size_t)(row0 < rows ? row0 : 0) * nb * 7;
    const uint32_t *xw = (const uint32_t *)xq;
    for (int b0 = 0; b0 < nb; b0 += nbp) {
        const int nbr = nb - b0 < nbp ? nb - b0 : nbp;
        __syncthreads();
        for (int i = threadIdx.x; i < NC * nbr * 32; i += blockDim.x) {
            int c = i / (nbr * 32), r = i - c * nbr * 32, b = r >> 5, j = r & 31;
            dsh[c * cw + b * 44 + j] = __ldg(xw + (size_t)c * nb * 32 + (size_t)(b0 + b) * 32 + j);
        }
        for (int i = threadIdx.x; i < NC * nbr * 4; i += blockDim.x) {
            int c = i / (nbr * 4), r = i - c * nbr * 4, b = r >> 2, k = r & 3;
            float2 f = __ldg(xf + (size_t)c * nb * 4 + (size_t)(b0 + b) * 4 + k);
            uint32_t *o = dsh + c * cw + b * 44;
            o[32 + k] = __float_as_uint(f.x);
            o[36 + k] = __float_as_uint(f.y);
        }
        __syncthreads();
        int b = lane, r = 0;
        while (b >= nb) { b -= nb; ++r; }
        for (int i = lane; i < nr * nb; i += 32) {
            if (b >= b0 && b < b0 + nbr) {
                float v[NC];
                ptq1_blockv<NC>(base + (size_t)i * 7, dsh + (b - b0) * 44, cw, v);
                #pragma unroll
                for (int rr = 0; rr < R; ++rr) if (rr == r) {
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) acc[c][rr] += v[c];
                }
            }
            b += 32;
            while (b >= nb) { b -= nb; ++r; }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = warp_sum(acc[c][rr]);
            if (lane == 0 && rr < nr) {
                if (MODE == 0) y[(size_t)c * rows + row0 + rr] = a;
                else y[(size_t)c * rows + row0 + rr] += a;
            }
        }
    }
}
#define GEMV_PTQ1VP(NAME, NC, R, MODE) \
extern "C" __global__ void __launch_bounds__(PTQ1_NW * 32) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1vp<NC, R, MODE>(w, xq, xf, y, rows, K); }
GEMV_PTQ1VP(k_ptq1vp3_set, 3, 4, 0) GEMV_PTQ1VP(k_ptq1vp3_add, 3, 4, 1) GEMV_PTQ1VP(k_ptq1vp4_set, 4, 4, 0) GEMV_PTQ1VP(k_ptq1vp4_add, 4, 4, 1)
// 3 and 4 columns (agent mat-vec passes, multi_agent.h ma_gemvc): per column the same arithmetic as k_ptq1vc2 / k_ptq1d,
// so an agent's ids do not depend on the pass width; dynamic shared 4 * NC * 44 * (K / 128) <= 48 KiB (9B: K 4096, not ffn_down)
GEMV_PTQ1V(k_ptq1vc3_set, 3, 4, 0) GEMV_PTQ1V(k_ptq1vc3_add, 3, 4, 1) GEMV_PTQ1V(k_ptq1vc4_set, 4, 4, 0) GEMV_PTQ1V(k_ptq1vc4_add, 4, 4, 1)

// k_prep_n: k_prep for an RMSNorm prep whose width n is larger than one CTA's chunk (27B: D = 5120).
// Each CTA recomputes the sum of squares over all n (n floats from L2: cheap), then does its chunk
// exactly like k_prep. grid = n / chunk, block 1024, chunk <= 4096.
extern "C" __global__ void __launch_bounds__(1024) k_prep_n(const float *x, const float *w, const float *signs,
        int8_t *xq, float2 *xf, float *hn, int n, int chunk, int B, float eps, int swiglu) {
    __shared__ float s[4096];
    __shared__ float red[32];
    int c0 = blockIdx.x * chunk, t = threadIdx.x;
    for (int i = t; i < chunk; i += blockDim.x) {
        float v;
        if (swiglu) { float g = x[c0 + i], u = x[n + c0 + i]; v = g / (1.f + __expf(-g)) * u; }
        else v = x[c0 + i];
        s[i] = v;
    }
    if (w) {
        float ss = 0.f;
        for (int i = t; i < n; i += blockDim.x) {
            float v;
            if (swiglu) { float g = x[i], u = x[n + i]; v = g / (1.f + __expf(-g)) * u; }
            else v = x[i];
            ss += v * v;
        }
        float r = rsqrtf(block_sum(ss, red) / n + eps);   // syncs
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

// x = embedding row of st->token from a PTQ1_0 table in NATURAL element order (not repacked; it may
// live in host memory, read over PCIe: one row is n/128 * 28 bytes), then for a Hadamard-latent table
// x = signs * H(x) per B-block. grid 1, block 1024, n <= 8192.
extern "C" __global__ void __launch_bounds__(1024) k_embed_ptq1(const State *st, const uint8_t *w, const float *signs,
        float *x, int n, int B) {
    __shared__ float s[8192];
    const int nb = n >> 7;
    const uint8_t *row = w + (size_t)st->token * nb * 28;
    for (int i = threadIdx.x; i < nb * 26; i += blockDim.x) {   // one (block, code byte) per thread
        int b = i / 26, k = i % 26;
        const uint8_t *blk = row + b * 28;
        float d = __half2float(__ushort_as_half((unsigned short)(blk[26] | (blk[27] << 8))));
        uint32_t v = blk[k];
        int nt = k < 24 ? 5 : 4;
        for (int t = 0; t < nt; t++) {
            v *= 3; int q = (int)(v >> 8); v &= 0xffu;
            int e = k < 16 ? t * 16 + k : (k < 24 ? 80 + t * 8 + (k - 16) : 120 + 2 * t + (k - 24));
            s[b * 128 + e] = (float)(q - 1) * d;
        }
    }
    __syncthreads();
    float scale = 1.f;
    if (B) { fwht_shared(s, n, B); scale = rsqrtf((float)B); }
    for (int e = threadIdx.x; e < n; e += blockDim.x) x[e] = s[e] * scale * (B && signs ? signs[e] : 1.f);
}

// ================= PTQ1_0 prefill / verify GEMM (27B batched prefill, "make the 27B practical") ============
// y[c][row] (+)= W[row,:] . x_c for c < nc <= TT, on the same repacked weights as k_ptq1_* (28-byte blocks in
// the engine's permuted slot order) and the column activations k_prep_cols* write (column c at xq + c*K,
// xf + c*K/32). Structure of gemm_q2 (prefill_kernels.cuh v3): CTA 256 threads, a K chunk of 1024 weights
// (8 blocks) of all columns staged in shared memory, 8 warps = WR row groups x KW = 8 / WR K-warps, lane
// owns R consecutive rows of its group; each 128-block is decoded ONCE into 32 dp4a words (the fork decode
// of ptq1_block) and reused for every column. Per 32-group the integer sum is formed exactly (magic-number
// dp4a chain, as gemm_q2), then blk = sum_k (d_k * s_k - ds_k), acc += d_w * blk: the GEMV's arithmetic,
// summed over blocks in another order, so results agree to float rounding (not bit for bit).
// Partial sums of the K-warps meet in shared memory in a fixed order (deterministic). No local memory.
// grid = ceil(rows / (32 R WR)), block 256.
__device__ __forceinline__ void ptq1_decode32(const uint32_t w[7], int q[32]) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t lo = __byte_perm(w[g], 0, 0x4140), hi = __byte_perm(w[g], 0, 0x4342);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t a = mul3(lo), b = mul3(hi);
            lo = a & 0x00ff00ffu; hi = b & 0x00ff00ffu;
            q[4 * t + g] = (int)__byte_perm(a, b, 0x7531);          // position t*16 + 4g -> word 4t + g
        }
    }
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t lo = __byte_perm(w[4 + g], 0, 0x4140), hi = __byte_perm(w[4 + g], 0, 0x4342);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t a = mul3(lo), b = mul3(hi);
            lo = a & 0x00ff00ffu; hi = b & 0x00ff00ffu;
            q[20 + 2 * t + g] = (int)__byte_perm(a, b, 0x7531);     // position 80 + t*8 + 4g -> word 20 + 2t + g
        }
    }
    {
        uint32_t v = (w[6] & 0xffu) | (((w[6] >> 8) & 0xffu) << 16);
        #pragma unroll
        for (int t = 0; t < 4; t += 2) {
            uint32_t a = mul3(v); v = a & 0x00ff00ffu;
            uint32_t b = mul3(v); v = b & 0x00ff00ffu;
            q[30 + t / 2] = (int)__byte_perm(a, b, 0x7531);         // positions 120.. -> words 30, 31
        }
    }
}

template <int TT, int MODE, int R, int WR, bool C64 = false>
__device__ __forceinline__ void gemm_ptq1(const uint32_t *W, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) {
    const int NW = 8, CH = 1024, KW = NW / WR, GR = 32 * R * WR;
    // staging: TT * 1024 B of codes + TT * 32 float2; reduction: NW * R * TT * 32 floats (the larger one)
    __shared__ __align__(16) float smem[(NW * R * TT * 32) > (TT * 320) ? (NW * R * TT * 32) : (TT * 320)];
    int4 *sx = (int4 *)smem;                                 // [TT][CH / 16]
    float2 *sf = (float2 *)(smem + CH * TT / 4);             // [TT][CH / 32]
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wr = warp / KW, kw = warp % KW;
    const int nb = K >> 7;
    int rbase = blockIdx.x * GR + wr * 32 * R + lane * R;
    int rowc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) rowc[r] = min(rbase + r, rows - 1);   // clamped rows: results dropped
    float acc[R][TT];
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int c = 0; c < TT; c++) acc[r][c] = 0.f;
    uint32_t wn[R][7];
    int pp = kw;                                             // this warp's current block index
    #define PTQ1_LOADW(P) do { _Pragma("unroll") for (int r = 0; r < R; r++) { if ((P) < nb) { \
        const uint32_t *wp = W + ((size_t)rowc[r] * nb + (P)) * 7; \
        _Pragma("unroll") for (int j = 0; j < 7; j++) wn[r][j] = __ldg(wp + j); } } } while (0)
    PTQ1_LOADW(pp);
    for (int k0 = 0; k0 < K; k0 += CH) {
        int kc = min(CH, K - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < TT * (CH / 16); i += blockDim.x) {
            int c = i / (CH / 16), j = i % (CH / 16);
            sx[i] = (c < nc && j * 16 < kc) ? __ldg((const int4 *)(xq + (size_t)c * K + k0) + j) : make_int4(0, 0, 0, 0);
        }
        for (int i = threadIdx.x; i < TT * (CH / 32); i += blockDim.x) {
            int c = i / (CH / 32), j = i % (CH / 32);
            sf[i] = (c < nc && j * 32 < kc) ? __ldg(xf + (size_t)c * (K >> 5) + (k0 >> 5) + j) : make_float2(0.f, 0.f);
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < WR; s++) {
            bool active = pp < nb;
            int q[R][32]; float dw[R];                       // decode this block before the next block's loads reuse wn
            #pragma unroll
            for (int r = 0; r < R; r++) { ptq1_decode32(wn[r], q[r]); dw[r] = __half2float(__ushort_as_half((unsigned short)(wn[r][6] >> 16))); }
            int pnext = (s + 1 < WR) ? pp + KW : pp - KW * (WR - 1) + CH / 128;
            int kl = pp * 128 - k0;
            PTQ1_LOADW(pnext);
            if (active) {
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    #pragma unroll
                    for (int c = 0; c < TT; c++) {
                        if (c < nc) {
                            const int4 *xp = sx + c * (CH / 16) + (kl >> 4);
                            const float2 *fp = sf + c * (CH / 32) + (kl >> 5);
                            float blk = 0.f;
                            if (C64) {   // per-64 activation scales (k_prep_cols3c64): one int sum per 64 weights, the pair shares f.x
                                #pragma unroll
                                for (int hh = 0; hh < 2; hh++) {
                                    int4 x0 = xp[4 * hh], x1 = xp[4 * hh + 1], x2 = xp[4 * hh + 2], x3 = xp[4 * hh + 3];
                                    const int *qq = q[r] + 16 * hh;
                                    int sm = __dp4a(qq[0], x0.x, 0x4B400000);
                                    sm = __dp4a(qq[1], x0.y, sm); sm = __dp4a(qq[2], x0.z, sm); sm = __dp4a(qq[3], x0.w, sm);
                                    sm = __dp4a(qq[4], x1.x, sm); sm = __dp4a(qq[5], x1.y, sm); sm = __dp4a(qq[6], x1.z, sm); sm = __dp4a(qq[7], x1.w, sm);
                                    sm = __dp4a(qq[8], x2.x, sm); sm = __dp4a(qq[9], x2.y, sm); sm = __dp4a(qq[10], x2.z, sm); sm = __dp4a(qq[11], x2.w, sm);
                                    sm = __dp4a(qq[12], x3.x, sm); sm = __dp4a(qq[13], x3.y, sm); sm = __dp4a(qq[14], x3.z, sm); sm = __dp4a(qq[15], x3.w, sm);
                                    float fs = __fadd_rn(__int_as_float(sm), -12582912.0f);   // |sum| <= 64 * 2 * 127 < 2^22
                                    float4 f = *(const float4 *)(fp + 2 * hh);
                                    blk += f.x * fs - (f.y + f.w);
                                }
                            } else
                            #pragma unroll
                            for (int k = 0; k < 4; k++) {
                                int4 x0 = xp[2 * k], x1 = xp[2 * k + 1];
                                int sm = __dp4a(q[r][8 * k + 0], x0.x, 0x4B400000);
                                sm = __dp4a(q[r][8 * k + 1], x0.y, sm); sm = __dp4a(q[r][8 * k + 2], x0.z, sm); sm = __dp4a(q[r][8 * k + 3], x0.w, sm);
                                sm = __dp4a(q[r][8 * k + 4], x1.x, sm); sm = __dp4a(q[r][8 * k + 5], x1.y, sm); sm = __dp4a(q[r][8 * k + 6], x1.z, sm); sm = __dp4a(q[r][8 * k + 7], x1.w, sm);
                                float fs = __fadd_rn(__int_as_float(sm), -12582912.0f);   // exact: |sum| < 2^22
                                float2 f = fp[k];
                                blk += f.x * fs - f.y;
                            }
                            acc[r][c] = fmaf(dw[r], blk, acc[r][c]);
                        }
                    }
                }
            }
            pp = pnext;
        }
    }
    #undef PTQ1_LOADW
    __syncthreads();
    float (*red)[R * TT][32] = (float (*)[R * TT][32])smem;
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int c = 0; c < TT; c++)
            red[warp][r * TT + c][lane] = acc[r][c];
    __syncthreads();
    for (int i = threadIdx.x; i < WR * R * TT * 32; i += blockDim.x) {
        int ln = i & 31, rest = i >> 5, rc = rest % (R * TT), g = rest / (R * TT), r = rc / TT, c = rc % TT;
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
#define GEMM_PTQ1(NAME, TT, MODE, R, WR) \
extern "C" __global__ void __launch_bounds__(256, 3 - R) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_ptq1<TT, MODE, R, WR>(w, xq, xf, y, rows, K, nc); }
// __launch_bounds__(256, 3 - R): lets ptxas use 128 / 255 registers (its default choice of 80 spilled = local memory).
// grid = ceil(rows / (32 R WR)). Default k_ptq1g16w4 (R 1, WR 4: 128 rows per CTA, 2 K-warps per row group);
// variants for the laptop A/B: w8 (256 rows, no K split), w2 (64 rows, 4 K-warps), r2w4 (R 2: 256 rows), g8 (T <= 8)
GEMM_PTQ1(k_ptq1g16w4_set, 16, 0, 1, 4) GEMM_PTQ1(k_ptq1g16w4_add, 16, 1, 1, 4)
GEMM_PTQ1(k_ptq1g16w8_set, 16, 0, 1, 8) GEMM_PTQ1(k_ptq1g16w8_add, 16, 1, 1, 8)
GEMM_PTQ1(k_ptq1g16w2_set, 16, 0, 1, 2) GEMM_PTQ1(k_ptq1g16w2_add, 16, 1, 1, 2)
GEMM_PTQ1(k_ptq1g16r2w4_set, 16, 0, 2, 4) GEMM_PTQ1(k_ptq1g16r2w4_add, 16, 1, 2, 4)
GEMM_PTQ1(k_ptq1g8w4_set, 8, 0, 1, 4) GEMM_PTQ1(k_ptq1g8w4_add, 8, 1, 1, 4)
// per-64 activation scales (LOSSY prefill toggle BONSAI_PF_SCALE=64, as k_q2g16w4c for Q2_0): half the float work per column
#define GEMM_PTQ1C(NAME, TT, MODE, R, WR) \
extern "C" __global__ void __launch_bounds__(256, 3 - R) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_ptq1<TT, MODE, R, WR, true>(w, xq, xf, y, rows, K, nc); }
GEMM_PTQ1C(k_ptq1g16w4c_set, 16, 0, 1, 4) GEMM_PTQ1C(k_ptq1g16w4c_add, 16, 1, 1, 4)
GEMM_PTQ1C(k_ptq1g16r2w4c_set, 16, 0, 2, 4) GEMM_PTQ1C(k_ptq1g16r2w4c_add, 16, 1, 2, 4)   // R 2 (256 rows per CTA): bench variant

// ---- half-block prefill GEMM (gemm_ptq1h, 2026-12-08 prompt-speed work) ----
// The 128-block is decoded in two halves of 64 positions: half 0 = steps t 0..3 of words 0-3 (positions t*16 + 4g,
// q words 0..15), half 1 = step 4 of words 0-3 (positions 64..79) + words 4-5 + word 6 (positions 80..127, q words
// 16..31); the lo/hi state of words 0-3 carries over. Only 16 decoded words per row are live at a time, so R = 2 rows
// per lane fit in the registers: the staged activations (LDS) and the scales are read once for two rows, as gemm_q2.
// Per half and column: acc = fma(d_w, half sum, acc) (C64: one int sum per half; else two per-32 sums), so results
// agree with gemm_ptq1 to float rounding, not bit for bit. Same staging, K split, reduction and grid as gemm_ptq1.
template <int R>
__device__ __forceinline__ void ptq1_half0(const uint32_t (&wn)[R][7], uint32_t (&lo)[R][4], uint32_t (&hi)[R][4], int (&q)[R][16]) {
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t l = __byte_perm(wn[r][g], 0, 0x4140), h = __byte_perm(wn[r][g], 0, 0x4342);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint32_t a = mul3(l), b = mul3(h);
                l = a & 0x00ff00ffu; h = b & 0x00ff00ffu;
                q[r][4 * t + g] = (int)__byte_perm(a, b, 0x7531);
            }
            lo[r][g] = l; hi[r][g] = h;
        }
}
template <int R>
__device__ __forceinline__ void ptq1_half1(const uint32_t (&wn)[R][7], const uint32_t (&lo)[R][4], const uint32_t (&hi)[R][4], int (&q)[R][16]) {
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t a = mul3(lo[r][g]), b = mul3(hi[r][g]);
            q[r][g] = (int)__byte_perm(a, b, 0x7531);                   // positions 64 + 4g -> word 16 + g
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t l = __byte_perm(wn[r][4 + g], 0, 0x4140), h = __byte_perm(wn[r][4 + g], 0, 0x4342);
            #pragma unroll
            for (int t = 0; t < 5; ++t) {
                uint32_t a = mul3(l), b = mul3(h);
                l = a & 0x00ff00ffu; h = b & 0x00ff00ffu;
                q[r][4 + 2 * t + g] = (int)__byte_perm(a, b, 0x7531);     // position 80 + t*8 + 4g -> word 20 + 2t + g
            }
        }
        uint32_t v = (wn[r][6] & 0xffu) | (((wn[r][6] >> 8) & 0xffu) << 16);
        #pragma unroll
        for (int t = 0; t < 4; t += 2) {
            uint32_t a = mul3(v); v = a & 0x00ff00ffu;
            uint32_t b = mul3(v); v = b & 0x00ff00ffu;
            q[r][14 + t / 2] = (int)__byte_perm(a, b, 0x7531);             // words 30, 31
        }
    }
}
template <int TT, int MODE, int R, int WR, bool C64>
__device__ __forceinline__ void gemm_ptq1h(const uint32_t *W, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) {
    const int NW = 8, CH = 1024, KW = NW / WR, GR = 32 * R * WR;
    // NH: the cross-warp reduction in NH column slices when one pass would not fit 48 KiB (TT 32, R 2)
    constexpr int NH = NW * R * TT * 32 * 4 > 40960 ? 2 : 1, TTH = TT / NH;
    __shared__ __align__(16) float smem[(NW * R * TTH * 32) > (TT * 320) ? (NW * R * TTH * 32) : (TT * 320)];
    int4 *sx = (int4 *)smem;
    float2 *sf = (float2 *)(smem + CH * TT / 4);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wr = warp / KW, kw = warp % KW;
    const int nb = K >> 7;
    int rbase = blockIdx.x * GR + wr * 32 * R + lane * R;
    int rowc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) rowc[r] = min(rbase + r, rows - 1);
    float acc[R][TT];
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int c = 0; c < TT; c++) acc[r][c] = 0.f;
    uint32_t wn[R][7];
    int pp = kw;
    #define PTQ1H_LOADW(P) do { _Pragma("unroll") for (int r = 0; r < R; r++) { if ((P) < nb) { \
        const uint32_t *wp = W + ((size_t)rowc[r] * nb + (P)) * 7; \
        _Pragma("unroll") for (int j = 0; j < 7; j++) wn[r][j] = __ldg(wp + j); } } } while (0)
    PTQ1H_LOADW(pp);
    for (int k0 = 0; k0 < K; k0 += CH) {
        int kc = min(CH, K - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < TT * (CH / 16); i += blockDim.x) {
            int c = i / (CH / 16), j = i % (CH / 16);
            sx[i] = (c < nc && j * 16 < kc) ? __ldg((const int4 *)(xq + (size_t)c * K + k0) + j) : make_int4(0, 0, 0, 0);
        }
        for (int i = threadIdx.x; i < TT * (CH / 32); i += blockDim.x) {
            int c = i / (CH / 32), j = i % (CH / 32);
            sf[i] = (c < nc && j * 32 < kc) ? __ldg(xf + (size_t)c * (K >> 5) + (k0 >> 5) + j) : make_float2(0.f, 0.f);
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < WR; s++) {
            bool active = pp < nb;
            uint32_t w6[R][7], lo[R][4], hi[R][4]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                #pragma unroll
                for (int j = 0; j < 7; j++) w6[r][j] = wn[r][j];
                dw[r] = __half2float(__ushort_as_half((unsigned short)(wn[r][6] >> 16)));
            }
            int pnext = (s + 1 < WR) ? pp + KW : pp - KW * (WR - 1) + CH / 128;
            int kl = pp * 128 - k0;
            PTQ1H_LOADW(pnext);
            if (active) {
                #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    int q[R][16];
                    if (hh == 0) ptq1_half0<R>(w6, lo, hi, q); else ptq1_half1<R>(w6, lo, hi, q);
                    #pragma unroll
                    for (int c = 0; c < TT; c++) {
                        if (c < nc) {
                            const int4 *xp = sx + c * (CH / 16) + (kl >> 4) + 4 * hh;
                            const float2 *fp = sf + c * (CH / 32) + (kl >> 5) + 2 * hh;
                            int4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                            float4 f = *(const float4 *)fp;
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                if (C64) {
                                    int sm = __dp4a(q[r][0], x0.x, 0x4B400000);
                                    sm = __dp4a(q[r][1], x0.y, sm); sm = __dp4a(q[r][2], x0.z, sm); sm = __dp4a(q[r][3], x0.w, sm);
                                    sm = __dp4a(q[r][4], x1.x, sm); sm = __dp4a(q[r][5], x1.y, sm); sm = __dp4a(q[r][6], x1.z, sm); sm = __dp4a(q[r][7], x1.w, sm);
                                    sm = __dp4a(q[r][8], x2.x, sm); sm = __dp4a(q[r][9], x2.y, sm); sm = __dp4a(q[r][10], x2.z, sm); sm = __dp4a(q[r][11], x2.w, sm);
                                    sm = __dp4a(q[r][12], x3.x, sm); sm = __dp4a(q[r][13], x3.y, sm); sm = __dp4a(q[r][14], x3.z, sm); sm = __dp4a(q[r][15], x3.w, sm);
                                    float fs = __fadd_rn(__int_as_float(sm), -12582912.0f);
                                    acc[r][c] = fmaf(dw[r], f.x * fs - (f.y + f.w), acc[r][c]);
                                } else {
                                    int sa = __dp4a(q[r][0], x0.x, 0x4B400000);
                                    sa = __dp4a(q[r][1], x0.y, sa); sa = __dp4a(q[r][2], x0.z, sa); sa = __dp4a(q[r][3], x0.w, sa);
                                    sa = __dp4a(q[r][4], x1.x, sa); sa = __dp4a(q[r][5], x1.y, sa); sa = __dp4a(q[r][6], x1.z, sa); sa = __dp4a(q[r][7], x1.w, sa);
                                    int sb = __dp4a(q[r][8], x2.x, 0x4B400000);
                                    sb = __dp4a(q[r][9], x2.y, sb); sb = __dp4a(q[r][10], x2.z, sb); sb = __dp4a(q[r][11], x2.w, sb);
                                    sb = __dp4a(q[r][12], x3.x, sb); sb = __dp4a(q[r][13], x3.y, sb); sb = __dp4a(q[r][14], x3.z, sb); sb = __dp4a(q[r][15], x3.w, sb);
                                    float fa = __fadd_rn(__int_as_float(sa), -12582912.0f), fb = __fadd_rn(__int_as_float(sb), -12582912.0f);
                                    acc[r][c] = fmaf(dw[r], (f.x * fa - f.y) + (f.z * fb - f.w), acc[r][c]);
                                }
                            }
                        }
                    }
                }
            }
            pp = pnext;
        }
    }
    #undef PTQ1H_LOADW
    #pragma unroll
    for (int h = 0; h < NH; h++) {
    __syncthreads();
    float (*red)[R * TTH][32] = (float (*)[R * TTH][32])smem;
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int c = 0; c < TTH; c++)
            red[warp][r * TTH + c][lane] = acc[r][h * TTH + c];
    __syncthreads();
    for (int i = threadIdx.x; i < WR * R * TTH * 32; i += blockDim.x) {
        int ln = i & 31, rest = i >> 5, rc = rest % (R * TTH), g = rest / (R * TTH), r = rc / TTH, c = h * TTH + rc % TTH;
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
#define GEMM_PTQ1H(NAME, TT, MODE, R, WR, C, MINB) \
extern "C" __global__ void __launch_bounds__(256, MINB) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_ptq1h<TT, MODE, R, WR, C>(w, xq, xf, y, rows, K, nc); }
// grid = ceil(rows / (32 R WR)). h1 = 1 row per lane (fewer registers than k_ptq1g16w4), h2 = 2 rows per lane.
GEMM_PTQ1H(k_ptq1h16r1w4_set, 16, 0, 1, 4, false, 3) GEMM_PTQ1H(k_ptq1h16r1w4_add, 16, 1, 1, 4, false, 3)
GEMM_PTQ1H(k_ptq1h16r2w4_set, 16, 0, 2, 4, false, 2) GEMM_PTQ1H(k_ptq1h16r2w4_add, 16, 1, 2, 4, false, 2)
GEMM_PTQ1H(k_ptq1h16r2w4c_set, 16, 0, 2, 4, true, 2) GEMM_PTQ1H(k_ptq1h16r2w4c_add, 16, 1, 2, 4, true, 2)
// 32-token tiles (2026-12-08, user: decode each block once for a larger token tile, no expanded copy): one decode per
// (row, block) feeds 32 tokens instead of 16. Needs 32-token prompt passes in the engine; kernel A/B in ptq1_bench first.
GEMM_PTQ1H(k_ptq1h32r1w4_set, 32, 0, 1, 4, false, 2) GEMM_PTQ1H(k_ptq1h32r1w4_add, 32, 1, 1, 4, false, 2)
GEMM_PTQ1H(k_ptq1h32r2w4_set, 32, 0, 2, 4, false, 1) GEMM_PTQ1H(k_ptq1h32r2w4_add, 32, 1, 2, 4, false, 1)
GEMM_PTQ1H(k_ptq1h32r2w2_set, 32, 0, 2, 2, false, 1) GEMM_PTQ1H(k_ptq1h32r2w2_add, 32, 1, 2, 2, false, 1)

// (2026-12-07: a sub-block-outer variant k_ptq1gk16r{1,2}w4 was bit-identical but 20-32% SLOWER on the laptop
// (run_gemm27.sh, 14c3667): fewer registers did not help; removed, see git history.)

// k_prep_cols_n: k_prep_n for column blockIdx.y (27B: RMSNorm over D = 5120 > one chunk). Same math as k_prep_n.
// grid (n / chunk, T), block 1024; outputs at xq + c*n, xf + c*n/32, hn + c*n; input x + c*in_stride.
extern "C" __global__ void __launch_bounds__(1024) k_prep_cols_n(const float *x, int in_stride, const float *w, const float *signs,
        int8_t *xq, float2 *xf, float *hn, int n, int chunk, int B, float eps, int swiglu) {
    __shared__ float s[4096];
    __shared__ float red[32];
    int col = blockIdx.y;
    x += (size_t)col * in_stride; xq += (size_t)col * n; xf += (size_t)col * (n / 32); if (hn) hn += (size_t)col * n;
    int c0 = blockIdx.x * chunk, t = threadIdx.x;
    for (int i = t; i < chunk; i += blockDim.x) {
        float v;
        if (swiglu) { float g = x[c0 + i], u = x[n + c0 + i]; v = g / (1.f + __expf(-g)) * u; }
        else v = x[c0 + i];
        s[i] = v;
    }
    if (w) {
        float ss = 0.f;
        for (int i = t; i < n; i += blockDim.x) {
            float v;
            if (swiglu) { float g = x[i], u = x[n + i]; v = g / (1.f + __expf(-g)) * u; }
            else v = x[i];
            ss += v * v;
        }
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

// k_embed_ptq1 for column blockIdx.y: token toks[c], output x + c*n. Same decode as k_embed_ptq1.
extern "C" __global__ void __launch_bounds__(1024) k_embed_ptq1_cols(const uint32_t *toks, const uint8_t *w, const float *signs,
        float *x, int n, int B) {
    __shared__ float s[8192];
    const int nb = n >> 7, col = blockIdx.y;
    const uint8_t *row = w + (size_t)toks[col] * nb * 28;
    for (int i = threadIdx.x; i < nb * 26; i += blockDim.x) {
        int b = i / 26, k = i % 26;
        const uint8_t *blk = row + b * 28;
        float d = __half2float(__ushort_as_half((unsigned short)(blk[26] | (blk[27] << 8))));
        uint32_t v = blk[k];
        int nt = k < 24 ? 5 : 4;
        for (int t = 0; t < nt; t++) {
            v *= 3; int q = (int)(v >> 8); v &= 0xffu;
            int e = k < 16 ? t * 16 + k : (k < 24 ? 80 + t * 8 + (k - 16) : 120 + 2 * t + (k - 24));
            s[b * 128 + e] = (float)(q - 1) * d;
        }
    }
    __syncthreads();
    float scale = 1.f;
    if (B) { fwht_shared(s, n, B); scale = rsqrtf((float)B); }
    for (int e = threadIdx.x; e < n; e += blockDim.x) x[(size_t)col * n + e] = s[e] * scale * (B && signs ? signs[e] : 1.f);
}

// ---- load-time experiments (load_bench.c, 2026-12-06): the host repack (ptq1_repack.h) on the GPU ----
// k_ptq1_repack: GGUF PTQ1_0 blocks (src, e.g. pinned host memory read by the GPU over PCIe) -> the kernel
// layout (dst, VRAM). One thread per block; the 128 trits go through shared memory element-major (no per-thread
// local arrays: they fault on this driver path). tabs = PTQ1_ENC5[243] then PTQ1_ENC4[81] (ptq1_repack.h).
// grid ceil(nblk / 256), block 256. Same bytes as ptq1_repack_block (checked by load_bench's hashes).
extern "C" __global__ void __launch_bounds__(256) k_ptq1_repack(const uint32_t *src, uint32_t *dst, const uint8_t *tabs, unsigned long long nblk) {
    __shared__ uint8_t tr[128 * 256];
    __shared__ uint8_t enc[324];
    const int t = threadIdx.x;
    for (int i = t; i < 324; i += 256) enc[i] = tabs[i];
    __syncthreads();
    unsigned long long b = (unsigned long long)blockIdx.x * 256 + t;
    if (b >= nblk) return;
    uint32_t w[7];
    #pragma unroll
    for (int k = 0; k < 7; k++) w[k] = src[b * 7 + k];
    #define TR(e) tr[(e) * 256 + t]
    #pragma unroll
    for (int j = 0; j < 26; j++) {
        uint32_t v = (w[j >> 2] >> ((j & 3) * 8)) & 0xffu;
        if (j < 16) {
            #pragma unroll
            for (int s = 0; s < 5; s++) { v *= 3; TR(s * 16 + j) = (uint8_t)(v >> 8); v &= 0xffu; }
        } else if (j < 24) {
            #pragma unroll
            for (int s = 0; s < 5; s++) { v *= 3; TR(80 + s * 8 + (j - 16)) = (uint8_t)(v >> 8); v &= 0xffu; }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; s++) { v *= 3; TR(120 + 2 * s + (j - 24)) = (uint8_t)(v >> 8); v &= 0xffu; }
        }
    }
    // permuted slot p holds element (p & ~15) + (p & 3) * 4 + ((p & 15) >> 2)
    #define PT(p) TR(((p) & ~15) + ((p) & 3) * 4 + (((p) & 15) >> 2))
    uint32_t o[7] = {0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int j = 0; j < 26; j++) {
        uint32_t byte;
        if (j < 16) { int i = 0;
            #pragma unroll
            for (int s = 0; s < 5; s++) i = i * 3 + PT(s * 16 + j);
            byte = enc[i];
        } else if (j < 24) { int i = 0;
            #pragma unroll
            for (int s = 0; s < 5; s++) i = i * 3 + PT(80 + s * 8 + (j - 16));
            byte = enc[i];
        } else { int i = 0;
            #pragma unroll
            for (int s = 0; s < 4; s++) i = i * 3 + PT(120 + 2 * s + (j - 24));
            byte = enc[243 + i];
        }
        o[j >> 2] |= byte << ((j & 3) * 8);
    }
    o[6] |= w[6] & 0xffff0000u;   // bytes 26, 27: fp16 d unchanged
    #undef PT
    #undef TR
    #pragma unroll
    for (int k = 0; k < 7; k++) dst[b * 7 + k] = o[k];
}
// order-independent 64-bit hash of n words at p (word i counts as index base + i), xor-ed into *out
__device__ __forceinline__ unsigned long long lb_mix(unsigned long long x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33; return x;
}
extern "C" __global__ void __launch_bounds__(256) k_hash_words(const uint32_t *p, unsigned long long n, unsigned long long base, unsigned long long *out) {
    unsigned long long h = 0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * 256)
        h ^= lb_mix(((unsigned long long)(base + i) << 32) ^ p[i]);
    for (int o = 16; o; o >>= 1) h ^= __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) atomicXor(out, h);
}

// ------------------------------------------------------------------------------------------------
// Row-per-lane PTQ1_0 mat-vec, bit-identical to the lane-per-block kernels (k_ptq1d_* / vc2 / vc3 / vc4) per column
// (ternary lab, thread "Cut GPU work per token for ternary Bonsai", 2026-12-08). LAB ONLY: nothing in the engine calls it.
// Why: in the lane-per-block kernels every lane reads its own block's activations, so shared-memory traffic grows with
// columns x rows (at 4 columns it is the limit). Here lane = row and all lanes of a warp work on the SAME block, so the
// activation loads are warp-uniform (one broadcast per warp) and each block is decoded once for NC columns.
// Exactness: the reference adds, per row, lane l's blocks l, l+32, l+64, ... into acc_l (0.f first) and then reduces the 32
// acc_l with the xor butterfly 16, 8, 4, 2, 1 of which lane 0's value is stored. That value is a fixed binary tree over
// l whose lowest level pairs l with l^16. This kernel computes each acc_l the same way and evaluates the same tree
// sequentially: leaves visited in bit-reversed order with one register per tree level (merge on carry). With KS warps
// splitting K (warp class c holds the leaves l = c mod KS), the class trees are merged at the end in the butterfly's order
// (KS 2: T0+T1; 4: (T0+T2)+(T1+T3)). Needs K/128 a multiple of 32 (every 9B matrix) and rows a multiple of 32.
// Weights in the ROW-TILED layout (same 28-byte blocks, reordered): word j of block b of row 32T+l at
// ((T * nb + b) * 7 + j) * 32 + l, so each warp load is one coalesced 128-byte line.
// grid = ceil(rows / (32 * 8 / KS)), block 256, no dynamic shared memory; y[c * rows + row].
template <int NC>
__device__ __forceinline__ void ptq1rt_block(const uint32_t *wt, const int8_t *xq, const float2 *xf, int K, int b, float *o) {
    uint32_t w[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) w[j] = __ldg(wt + j * 32);
    int s[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c) { s[c][0] = 0; s[c][1] = 0; s[c][2] = 0; s[c][3] = 0; }
    uint32_t lo[6], hi[6];
    #pragma unroll
    for (int g = 0; g < 6; ++g) { lo[g] = __byte_perm(w[g], 0, 0x4140); hi[g] = __byte_perm(w[g], 0, 0x4342); }
    #pragma unroll
    for (int t = 0; t < 5; ++t) {   // words 0-3, step t: activation words 4t .. 4t+3 (one broadcast uint4 per column)
        uint4 xv[NC];
        #pragma unroll
        for (int c = 0; c < NC; ++c) xv[c] = __ldg((const uint4 *)(xq + (size_t)c * K + (size_t)b * 128) + t);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t a = mul3(lo[g]), bb = mul3(hi[g]);
            lo[g] = a & 0x00ff00ffu; hi[g] = bb & 0x00ff00ffu;
            int q = (int)__byte_perm(a, bb, 0x7531);
            const int e = t * 16 + 4 * g;
            #pragma unroll
            for (int c = 0; c < NC; ++c) s[c][e >> 5] = __dp4a(q, (int)u4c(xv[c], g), s[c][e >> 5]);
        }
    }
    #pragma unroll
    for (int tp = 0; tp < 3; ++tp) {   // activation words 20+4tp .. 23+4tp: words 4-5 at steps 2tp, 2tp+1 (tp 2: step 4 + word 6)
        uint4 xv[NC];
        #pragma unroll
        for (int c = 0; c < NC; ++c) xv[c] = __ldg((const uint4 *)(xq + (size_t)c * K + (size_t)b * 128) + 5 + tp);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = 2 * tp + h;
            if (t < 5) {
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint32_t a = mul3(lo[4 + g]), bb = mul3(hi[4 + g]);
                    lo[4 + g] = a & 0x00ff00ffu; hi[4 + g] = bb & 0x00ff00ffu;
                    int q = (int)__byte_perm(a, bb, 0x7531);
                    const int e = 80 + t * 8 + 4 * g;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) s[c][e >> 5] = __dp4a(q, (int)u4c(xv[c], 2 * h + g), s[c][e >> 5]);
                }
            }
        }
        if (tp == 2) {   // word 6: activation words 30, 31 (components 2, 3)
            uint32_t v = (w[6] & 0xffu) | (((w[6] >> 8) & 0xffu) << 16);
            #pragma unroll
            for (int t = 0; t < 4; t += 2) {
                uint32_t a = mul3(v); v = a & 0x00ff00ffu;
                uint32_t bb = mul3(v); v = bb & 0x00ff00ffu;
                int q = (int)__byte_perm(a, bb, 0x7531);
                #pragma unroll
                for (int c = 0; c < NC; ++c) s[c][3] = __dp4a(q, (int)u4c(xv[c], 2 + t / 2), s[c][3]);
            }
        }
    }
    float dw = __half2float(__ushort_as_half((unsigned short)(w[6] >> 16)));
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 f01 = __ldg((const float4 *)(xf + (size_t)c * (K >> 5) + (size_t)b * 4));
        const float4 f23 = __ldg((const float4 *)(xf + (size_t)c * (K >> 5) + (size_t)b * 4) + 1);
        const float fd[4] = {f01.x, f01.z, f23.x, f23.z}, fs[4] = {f01.y, f01.w, f23.y, f23.w};
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) acc += fd[k] * (float)s[c][k] - fs[k];
        o[c] = dw * acc;
    }
}
__device__ __forceinline__ int ptq1rt_rev(int p, int bits) { return (int)(__brev((uint32_t)p) >> (32 - bits)); }
template <int NC, int KS>
__device__ __forceinline__ void gemv_ptq1rt(const uint32_t *W, const int8_t *xq, const float2 *xf, float *y, int rows, int K) {
    constexpr int LB = KS == 1 ? 5 : KS == 2 ? 4 : KS == 4 ? 3 : 2;   // tree levels inside one warp class
    constexpr int G = 8 / KS;                                         // row groups (of 32) per CTA
    __shared__ float red[KS > 1 ? KS * G * 32 * NC : 1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = warp / KS, cls = warp % KS;
    const int nb = K >> 7, nj = nb >> 5;
    const int tile = blockIdx.x * G + g, row = tile * 32 + lane;
    const bool live = tile * 32 < rows;
    float L[LB][NC], acc[NC];
    if (live) {
        const uint32_t *wt = W + (size_t)tile * nb * 7 * 32 + lane;
        #pragma unroll 1
        for (int p = 0; p < (1 << LB); ++p) {
            const int l = cls + KS * ptq1rt_rev(p, LB);
            #pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.f;
            #pragma unroll 1
            for (int j = 0; j < nj; ++j) {
                const int b = l + 32 * j;
                float v[NC];
                ptq1rt_block<NC>(wt + (size_t)b * 7 * 32, xq, xf, K, b, v);
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc[c] += v[c];
            }
            // push leaf p: merge with the stored left subtree for every trailing 1 bit of p (warp-uniform branches)
            bool carry = true;   // static register indices (a break here put L in local memory)
            #pragma unroll
            for (int k = 0; k < LB; ++k) {
                if (carry) {
                    if ((p >> k) & 1) {
                        #pragma unroll
                        for (int c = 0; c < NC; ++c) acc[c] = L[k][c] + acc[c];
                    } else {
                        #pragma unroll
                        for (int c = 0; c < NC; ++c) L[k][c] = acc[c];
                        carry = false;
                    }
                }
            }
        }
    }
    // after p = 2^LB - 1 acc holds the class total
    if (KS == 1) {
        if (live && row < rows) {
            #pragma unroll
            for (int c = 0; c < NC; ++c) y[(size_t)c * rows + row] = acc[c];
        }
    } else {
        #pragma unroll
        for (int c = 0; c < NC; ++c) red[(cls * G * 32 + g * 32 + lane) * NC + c] = acc[c];
        __syncthreads();
        if (cls == 0 && live && row < rows) {
            #define RTT(k) red[(((k) % KS) * G * 32 + g * 32 + lane) * NC + c]
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                float r;
                if (KS == 2) r = RTT(0) + RTT(1);
                else if (KS == 4) r = (RTT(0) + RTT(2)) + (RTT(1) + RTT(3));
                else r = ((RTT(0) + RTT(4)) + (RTT(2) + RTT(6))) + ((RTT(1) + RTT(5)) + (RTT(3) + RTT(7)));
                y[(size_t)c * rows + row] = r;
            }
            #undef RTT
        }
    }
}
#define GEMV_PTQ1RT(NAME, NC, KS) \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1rt<NC, KS>(w, xq, xf, y, rows, K); }
GEMV_PTQ1RT(k_ptq1rt1k1_set, 1, 1) GEMV_PTQ1RT(k_ptq1rt1k2_set, 1, 2) GEMV_PTQ1RT(k_ptq1rt1k4_set, 1, 4)
GEMV_PTQ1RT(k_ptq1rt2k2_set, 2, 2) GEMV_PTQ1RT(k_ptq1rt2k4_set, 2, 4)
GEMV_PTQ1RT(k_ptq1rt4k2_set, 4, 2) GEMV_PTQ1RT(k_ptq1rt4k4_set, 4, 4)
GEMV_PTQ1RT(k_ptq1rt8k2_set, 8, 2) GEMV_PTQ1RT(k_ptq1rt8k4_set, 8, 4)

// v2 (k_ptq1rs*): same exact order as k_ptq1rt*, but the activations of the current 32-block chunk are staged in shared
// memory (broadcast LDS instead of uniform global loads) and each warp class keeps its M = 32 / KS leaf sums in registers
// (chunk-outer: leaf l adds blocks l, l+32, l+64 in increasing order as the reference does); the class tree over its
// leaves (pairs m, m + M/2 first = lanes l, l^16) and the class merge run at the end. Staging: column c, block l of the
// chunk at (c * 32 + l) * 40 words: 32 activation words, then 4 x {d, d*sum q}.
template <int NC, int WS = 32>
__device__ __forceinline__ void ptq1rs_block(const uint32_t *wt, const uint32_t *sx, float *o) {
    uint32_t w[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) w[j] = __ldg(wt + j * WS);
    int s[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c) { s[c][0] = 0; s[c][1] = 0; s[c][2] = 0; s[c][3] = 0; }
    uint32_t lo[6], hi[6];
    #pragma unroll
    for (int g = 0; g < 6; ++g) { lo[g] = __byte_perm(w[g], 0, 0x4140); hi[g] = __byte_perm(w[g], 0, 0x4342); }
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        uint4 xv[NC];
        #pragma unroll
        for (int c = 0; c < NC; ++c) xv[c] = ((const uint4 *)(sx + c * 32 * 40))[t];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t a = mul3(lo[g]), bb = mul3(hi[g]);
            lo[g] = a & 0x00ff00ffu; hi[g] = bb & 0x00ff00ffu;
            int q = (int)__byte_perm(a, bb, 0x7531);
            const int e = t * 16 + 4 * g;
            #pragma unroll
            for (int c = 0; c < NC; ++c) s[c][e >> 5] = __dp4a(q, (int)u4c(xv[c], g), s[c][e >> 5]);
        }
    }
    #pragma unroll
    for (int tp = 0; tp < 3; ++tp) {
        uint4 xv[NC];
        #pragma unroll
        for (int c = 0; c < NC; ++c) xv[c] = ((const uint4 *)(sx + c * 32 * 40))[5 + tp];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = 2 * tp + h;
            if (t < 5) {
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint32_t a = mul3(lo[4 + g]), bb = mul3(hi[4 + g]);
                    lo[4 + g] = a & 0x00ff00ffu; hi[4 + g] = bb & 0x00ff00ffu;
                    int q = (int)__byte_perm(a, bb, 0x7531);
                    const int e = 80 + t * 8 + 4 * g;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) s[c][e >> 5] = __dp4a(q, (int)u4c(xv[c], 2 * h + g), s[c][e >> 5]);
                }
            }
        }
        if (tp == 2) {
            uint32_t v = (w[6] & 0xffu) | (((w[6] >> 8) & 0xffu) << 16);
            #pragma unroll
            for (int t = 0; t < 4; t += 2) {
                uint32_t a = mul3(v); v = a & 0x00ff00ffu;
                uint32_t bb = mul3(v); v = bb & 0x00ff00ffu;
                int q = (int)__byte_perm(a, bb, 0x7531);
                #pragma unroll
                for (int c = 0; c < NC; ++c) s[c][3] = __dp4a(q, (int)u4c(xv[c], 2 + t / 2), s[c][3]);
            }
        }
    }
    float dw = __half2float(__ushort_as_half((unsigned short)(w[6] >> 16)));
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 f01 = ((const float4 *)(sx + c * 32 * 40 + 32))[0], f23 = ((const float4 *)(sx + c * 32 * 40 + 32))[1];
        const float fd[4] = {f01.x, f01.z, f23.x, f23.z}, fs[4] = {f01.y, f01.w, f23.y, f23.w};
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) acc += fd[k] * (float)s[c][k] - fs[k];
        o[c] = dw * acc;
    }
}
// MODE 0 set / 1 add (y = y + r, as k_ptq1d_add_r8); ncol < NC: only columns < ncol are stored (agent passes of 5-7
// columns on the 8-column kernel; the other columns compute on whatever the buffers hold and are dropped)
template <int NC, int KS, bool TILED = true, int MODE = 0>
__device__ __forceinline__ void gemv_ptq1rs(const uint32_t *W, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int ncol = NC) {
    constexpr int M = 32 / KS, G = 8 / KS;
    __shared__ __align__(16) uint32_t S[NC * 32 * 40];
    __shared__ float red[KS > 1 ? KS * G * 32 * NC : 1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = warp / KS, cls = warp % KS;
    const int nb = K >> 7, nj = nb >> 5;
    const int tile = blockIdx.x * G + g, row = tile * 32 + lane;
    const bool live = tile * 32 < rows;
    const uint32_t *xw = (const uint32_t *)xq;
    // TILED: row-tiled layout (coalesced 128-byte warp loads); else the engine's own row-major layout (row = lane: each lane
    // reads its own 28-byte block, like the GEMMs do), so no second copy of the weights is needed
    const uint32_t *wt = TILED ? W + (size_t)(live ? tile : 0) * nb * 7 * 32 + lane : W + (size_t)(live && row < rows ? row : 0) * nb * 7;
    float A[M][NC];
    #pragma unroll
    for (int m = 0; m < M; ++m)
        #pragma unroll
        for (int c = 0; c < NC; ++c) A[m][c] = 0.f;
    for (int j = 0; j < nj; ++j) {
        if (j) __syncthreads();
        for (int i = threadIdx.x; i < NC * 32 * 8; i += blockDim.x) {   // uint4 units: column c, block l, quarter q of 32 words
            const int c = i >> 8, l = (i >> 3) & 31, q = i & 7;
            ((uint4 *)S)[(c * 32 + l) * 10 + q] = __ldg((const uint4 *)(xw + (size_t)c * nb * 32 + (size_t)(32 * j + l) * 32) + q);
        }
        for (int i = threadIdx.x; i < NC * 32 * 2; i += blockDim.x) {   // float4 = 2 x {d, d*sum}
            const int c = i >> 6, l = (i >> 1) & 31, q = i & 1;
            ((float4 *)S)[(c * 32 + l) * 10 + 8 + q] = __ldg((const float4 *)(xf + (size_t)c * nb * 4 + (size_t)(32 * j + l) * 4) + q);
        }
        __syncthreads();
        if (live) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const int l = cls + KS * m;
                float v[NC];
                ptq1rs_block<NC, TILED ? 32 : 1>(wt + (size_t)(32 * j + l) * 7 * (TILED ? 32 : 1), S + l * 40, v);
                #pragma unroll
                for (int c = 0; c < NC; ++c) A[m][c] += v[c];
            }
        }
    }
    // class tree over leaves m (lane bit 4 = top bit of m pairs first)
    #pragma unroll
    for (int h = M / 2; h >= 1; h >>= 1)
        #pragma unroll
        for (int m = 0; m < h; ++m)
            #pragma unroll
            for (int c = 0; c < NC; ++c) A[m][c] = A[m][c] + A[m + h][c];
    if (KS == 1) {
        if (live && row < rows) {
            #pragma unroll
            for (int c = 0; c < NC; ++c) if (c < ncol) {
                if (MODE) y[(size_t)c * rows + row] = y[(size_t)c * rows + row] + A[0][c];
                else y[(size_t)c * rows + row] = A[0][c];
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < NC; ++c) red[(cls * G * 32 + g * 32 + lane) * NC + c] = A[0][c];
        __syncthreads();
        if (cls == 0 && live && row < rows) {
            #define RTT(k) red[(((k) % KS) * G * 32 + g * 32 + lane) * NC + c]
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                float r;
                if (KS == 2) r = RTT(0) + RTT(1);
                else if (KS == 4) r = (RTT(0) + RTT(2)) + (RTT(1) + RTT(3));
                else r = ((RTT(0) + RTT(4)) + (RTT(2) + RTT(6))) + ((RTT(1) + RTT(5)) + (RTT(3) + RTT(7)));
                if (c < ncol) {
                    if (MODE) y[(size_t)c * rows + row] = y[(size_t)c * rows + row] + r;
                    else y[(size_t)c * rows + row] = r;
                }
            }
            #undef RTT
        }
    }
}
#define GEMV_PTQ1RS(NAME, NC, KS) \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1rs<NC, KS>(w, xq, xf, y, rows, K); }
#define GEMV_PTQ1RSN(NAME, NC, KS, MINB) \
extern "C" __global__ void __launch_bounds__(256, MINB) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1rs<NC, KS, false>(w, xq, xf, y, rows, K); }
#define GEMV_PTQ1RSB(NAME, NC, KS, MINB) \
extern "C" __global__ void __launch_bounds__(256, MINB) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1rs<NC, KS>(w, xq, xf, y, rows, K); }
GEMV_PTQ1RS(k_ptq1rs1k4_set, 1, 4) GEMV_PTQ1RS(k_ptq1rs1k8_set, 1, 8)
GEMV_PTQ1RS(k_ptq1rs2k4_set, 2, 4) GEMV_PTQ1RS(k_ptq1rs2k8_set, 2, 8)
GEMV_PTQ1RS(k_ptq1rs4k4_set, 4, 4)
GEMV_PTQ1RS(k_ptq1rs8k8_set, 8, 8)
GEMV_PTQ1RSB(k_ptq1rs3k8_set, 3, 8, 1) GEMV_PTQ1RSB(k_ptq1rs4k8_set, 4, 8, 1)
// engine layout (no tiled copy): 1/2/3/4/8 columns, KS 8
// (min-blocks 1 only where the default allocation spilled: 3 / 4 columns; it raises registers elsewhere)
#define GEMV_PTQ1RSN0(NAME, NC, KS) \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1rs<NC, KS, false>(w, xq, xf, y, rows, K); }
GEMV_PTQ1RSN0(k_ptq1rsn1k8_set, 1, 8) GEMV_PTQ1RSN0(k_ptq1rsn2k8_set, 2, 8) GEMV_PTQ1RSN(k_ptq1rsn3k8_set, 3, 8, 1)
GEMV_PTQ1RSN(k_ptq1rsn4k8_set, 4, 8, 1) GEMV_PTQ1RSN0(k_ptq1rsn8k8_set, 8, 8)
// agent mode (multi_agent.h BONSAI_AGENT_PTQ1_RS=1): 3-4 column passes and 5-8 column passes (ncol <= 8) on the engine layout,
// set and add; each column bit-identical to k_ptq1d_r8 / k_ptq1d_add_r8 alone (needs K % 4096 == 0)
// grid ceil(rows / 32), block 256, no dynamic shared memory
#define GEMV_PTQ1RA(NAME, NC, MODE, MINB) \
extern "C" __global__ void __launch_bounds__(256, MINB) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int ncol) \
{ gemv_ptq1rs<NC, 8, false, MODE>(w, xq, xf, y, rows, K, ncol); }
GEMV_PTQ1RA(k_ptq1ra3_set, 3, 0, 1) GEMV_PTQ1RA(k_ptq1ra3_add, 3, 1, 1)
GEMV_PTQ1RA(k_ptq1ra4_set, 4, 0, 1) GEMV_PTQ1RA(k_ptq1ra4_add, 4, 1, 1)
#define GEMV_PTQ1RA0(NAME, NC, MODE) \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int ncol) \
{ gemv_ptq1rs<NC, 8, false, MODE>(w, xq, xf, y, rows, K, ncol); }
// 5-7 columns: min-blocks 1 like 3-4. With the plain bound ptxas held ra5_set to 80 registers (aiming at 3 CTAs/SM,
// which its 30 KB of shared memory would allow) and spilled 16 bytes (nvp counts LDL/STL; Stage A audit 2026-12-12,
// NVRTC 12.6): min-blocks 1 gives 114 registers, no spills, 2 CTAs/SM. ra6/ra7 compile identically either way
// (115 / 118 registers, 2 CTAs/SM); forcing 3 CTAs/SM (80 registers) spills in every width 4-8.
GEMV_PTQ1RA(k_ptq1ra5_set, 5, 0, 1) GEMV_PTQ1RA(k_ptq1ra5_add, 5, 1, 1)
GEMV_PTQ1RA(k_ptq1ra6_set, 6, 0, 1) GEMV_PTQ1RA(k_ptq1ra6_add, 6, 1, 1)
GEMV_PTQ1RA(k_ptq1ra7_set, 7, 0, 1) GEMV_PTQ1RA(k_ptq1ra7_add, 7, 1, 1)
GEMV_PTQ1RA0(k_ptq1ra8_set, 8, 0) GEMV_PTQ1RA0(k_ptq1ra8_add, 8, 1)
