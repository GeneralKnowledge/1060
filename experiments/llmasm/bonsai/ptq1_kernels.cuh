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

// MODE 0: y = Wx, 1: y += Wx, 2: argmax of Wx into ((State *)y)->best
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
                atomicMax(&((State *)y)->best, ((unsigned long long)u << 32) | (0xffffffffu - (uint32_t)(row0 + rr)));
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
