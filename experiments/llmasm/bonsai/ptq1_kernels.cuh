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
            uint32_t a = lo * 3, b = hi * 3;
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
            uint32_t a = lo * 3, b = hi * 3;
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
            uint32_t a = v * 3; v = a & 0x00ff00ffu;
            uint32_t b = v * 3; v = b & 0x00ff00ffu;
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
// NC columns (1 or 2) from one decode of the trits. MODE 0: y[c * rows + r] = (Wx_c)_r, 1: +=, 3: argmax of
// column c into ((State *)y)->bestc[c], 4: (NC 1) into ->bestm[0]
template <int NC, int R, int MODE>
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
    const uint32_t *base = W + (size_t)row0 * nb * 7;
    int b = lane, r = 0;
    while (b >= nb) { b -= nb; ++r; }
    for (int i = lane; i < nr * nb; i += 32) {
        float v[NC];
        ptq1_blockn<NC>(base + (size_t)i * 7, dsh + b * 41 + (b >> 5) * 16, cw, v);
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
#define GEMV_PTQ1N(NAME, NC, R, MODE) \
extern "C" __global__ void __launch_bounds__(PTQ1_NW * 32) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K) \
{ gemv_ptq1n<NC, R, MODE>(w, xq, xf, y, rows, K); }
// grid ceil(rows / (8 R)), block 256, dynamic shared 4 * NC * PTQ1C2_CW(K / 128) bytes
GEMV_PTQ1N(k_ptq1c2_set, 2, 4, 0)
GEMV_PTQ1N(k_ptq1c2_add, 2, 4, 1)
GEMV_PTQ1N(k_ptq1c2_arg, 2, 4, 3)
// one column with staging sized to K (BONSAI_PTQ1_DYN=1): the static 26 KB of gemv_ptq1 (sized for K 20480) caps
// it at 3 CTAs per SM; K 5120 needs 6.7 KB. Same arithmetic as k_ptq1_r4 / _r8 (bit-identical output).
GEMV_PTQ1N(k_ptq1d_r4, 1, 4, 0) GEMV_PTQ1N(k_ptq1d_add, 1, 4, 1) GEMV_PTQ1N(k_ptq1d_argc, 1, 4, 3) GEMV_PTQ1N(k_ptq1d_argm, 1, 4, 4)
GEMV_PTQ1N(k_ptq1d_r8, 1, 8, 0) GEMV_PTQ1N(k_ptq1d_add_r8, 1, 8, 1)
GEMV_PTQ1N(k_ptq1d_r2, 1, 2, 0)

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
            uint32_t a = lo * 3, b = hi * 3;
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
            uint32_t a = lo * 3, b = hi * 3;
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
            uint32_t a = v * 3; v = a & 0x00ff00ffu;
            uint32_t b = v * 3; v = b & 0x00ff00ffu;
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
            uint32_t a = lo * 3, b = hi * 3;
            lo = a & 0x00ff00ffu; hi = b & 0x00ff00ffu;
            q[4 * t + g] = (int)__byte_perm(a, b, 0x7531);          // position t*16 + 4g -> word 4t + g
        }
    }
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t lo = __byte_perm(w[4 + g], 0, 0x4140), hi = __byte_perm(w[4 + g], 0, 0x4342);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t a = lo * 3, b = hi * 3;
            lo = a & 0x00ff00ffu; hi = b & 0x00ff00ffu;
            q[20 + 2 * t + g] = (int)__byte_perm(a, b, 0x7531);     // position 80 + t*8 + 4g -> word 20 + 2t + g
        }
    }
    {
        uint32_t v = (w[6] & 0xffu) | (((w[6] >> 8) & 0xffu) << 16);
        #pragma unroll
        for (int t = 0; t < 4; t += 2) {
            uint32_t a = v * 3; v = a & 0x00ff00ffu;
            uint32_t b = v * 3; v = b & 0x00ff00ffu;
            q[30 + t / 2] = (int)__byte_perm(a, b, 0x7531);         // positions 120.. -> words 30, 31
        }
    }
}

template <int TT, int MODE, int R, int WR>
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

// ------------------------------------------------------------------------------------------------
// Prefill GEMM, sub-block-outer variant (BONSAI_PF_PTQ1G=k_ptq1gk16r{1,2}w4; thread "Make the 27B practical",
// user 2026-12-07 "redesign the prefill GEMM"). gemm_ptq1 decodes all 32 trit words of a block into registers, then
// runs the 16 columns. Here the trit chains advance one 32-weight sub-block at a time (8 words), each sub-block is
// run against every column, and the per-column block sums blk[r][c] stay in registers: 8 q registers per row instead
// of 32, so R = 2 rows per lane fits (each staged activation load then serves 2 rows). The integer sums are exact
// and every float operation (fs, blk += f.x * fs - f.y in sub-block order, acc = fmaf(dw, blk, acc) in block order,
// the K-warp reduction) is the one gemm_ptq1 does, in the same order: bit-identical to k_ptq1g16w4.
template <int TT, int MODE, int R, int WR>
__device__ __forceinline__ void gemm_ptq1k(const uint32_t *W, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) {
    const int NW = 8, CH = 1024, KW = NW / WR, GR = 32 * R * WR;
    __shared__ __align__(16) float smem[(NW * R * TT * 32) > (TT * 320) ? (NW * R * TT * 32) : (TT * 320)];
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
    #define PTQ1K_LOADW(P) do { _Pragma("unroll") for (int r = 0; r < R; r++) { if ((P) < nb) { \
        const uint32_t *wp = W + ((size_t)rowc[r] * nb + (P)) * 7; \
        _Pragma("unroll") for (int j = 0; j < 7; j++) wn[r][j] = __ldg(wp + j); } } } while (0)
    PTQ1K_LOADW(pp);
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
            // trit chains of this block (gemm_ptq1's ptq1_decode32, advanced per sub-block below)
            uint32_t lo[R][4], hi[R][4], lo2[R][2], hi2[R][2], v6[R]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                #pragma unroll
                for (int g = 0; g < 4; g++) { lo[r][g] = __byte_perm(wn[r][g], 0, 0x4140); hi[r][g] = __byte_perm(wn[r][g], 0, 0x4342); }
                #pragma unroll
                for (int g = 0; g < 2; g++) { lo2[r][g] = __byte_perm(wn[r][4 + g], 0, 0x4140); hi2[r][g] = __byte_perm(wn[r][4 + g], 0, 0x4342); }
                v6[r] = (wn[r][6] & 0xffu) | (((wn[r][6] >> 8) & 0xffu) << 16);
                dw[r] = __half2float(__ushort_as_half((unsigned short)(wn[r][6] >> 16)));
            }
            int pnext = (s + 1 < WR) ? pp + KW : pp - KW * (WR - 1) + CH / 128;
            int kl = pp * 128 - k0;
            PTQ1K_LOADW(pnext);
            if (active) {
                float blk[R][TT];
                #pragma unroll
                for (int r = 0; r < R; r++)
                    #pragma unroll
                    for (int c = 0; c < TT; c++) blk[r][c] = 0.f;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int q[R][8];   // words 8k .. 8k+7 of the block
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        #pragma unroll
                        for (int j = 0; j < 8; j++) {
                            const int wd = 8 * k + j;
                            uint32_t a, b;
                            if (wd < 20) {          // word 4t + g of the w[0..3] chains
                                const int g = wd & 3;
                                a = lo[r][g] * 3; b = hi[r][g] * 3; lo[r][g] = a & 0x00ff00ffu; hi[r][g] = b & 0x00ff00ffu;
                            } else if (wd < 30) {   // word 20 + 2t + g of the w[4..5] chains
                                const int g = (wd - 20) & 1;
                                a = lo2[r][g] * 3; b = hi2[r][g] * 3; lo2[r][g] = a & 0x00ff00ffu; hi2[r][g] = b & 0x00ff00ffu;
                            } else {                // words 30, 31 from w[6]
                                a = v6[r] * 3; v6[r] = a & 0x00ff00ffu;
                                b = v6[r] * 3; v6[r] = b & 0x00ff00ffu;
                            }
                            q[r][j] = (int)__byte_perm(a, b, 0x7531);
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < TT; c++) {
                        if (c < nc) {
                            const int4 *xp = sx + c * (CH / 16) + (kl >> 4);
                            const float2 *fp = sf + c * (CH / 32) + (kl >> 5);
                            int4 x0 = xp[2 * k], x1 = xp[2 * k + 1];
                            float2 f = fp[k];
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                int sm = __dp4a(q[r][0], x0.x, 0x4B400000);
                                sm = __dp4a(q[r][1], x0.y, sm); sm = __dp4a(q[r][2], x0.z, sm); sm = __dp4a(q[r][3], x0.w, sm);
                                sm = __dp4a(q[r][4], x1.x, sm); sm = __dp4a(q[r][5], x1.y, sm); sm = __dp4a(q[r][6], x1.z, sm); sm = __dp4a(q[r][7], x1.w, sm);
                                float fs = __fadd_rn(__int_as_float(sm), -12582912.0f);
                                blk[r][c] += f.x * fs - f.y;
                            }
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < R; r++)
                    #pragma unroll
                    for (int c = 0; c < TT; c++)
                        if (c < nc) acc[r][c] = fmaf(dw[r], blk[r][c], acc[r][c]);
            }
            pp = pnext;
        }
    }
    #undef PTQ1K_LOADW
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
#define GEMM_PTQ1K(NAME, TT, MODE, R, WR, MINB) \
extern "C" __global__ void __launch_bounds__(256, MINB) NAME(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_ptq1k<TT, MODE, R, WR>(w, xq, xf, y, rows, K, nc); }
// grid = ceil(rows / (32 R WR)); r1: 128 rows per CTA like k_ptq1g16w4, r2: 256
GEMM_PTQ1K(k_ptq1gk16r1w4_set, 16, 0, 1, 4, 3) GEMM_PTQ1K(k_ptq1gk16r1w4_add, 16, 1, 1, 4, 3)
GEMM_PTQ1K(k_ptq1gk16r2w4_set, 16, 0, 2, 4, 1) GEMM_PTQ1K(k_ptq1gk16r2w4_add, 16, 1, 2, 4, 1)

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
