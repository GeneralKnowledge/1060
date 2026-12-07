// K1 bench v4: PTQ1_0 one-token mat-vec on Pascal, built to drop into the PrismML fork unchanged.
// Build:  nvcc -O3 -arch=sm_61 -ccbin g++-12 -o ptq1_bench4 ptq1_bench4.cu
//
// v3 result: AoS (no repack) + 16x LUT reaches 84-95 GB/s, planes + LUT16 91-101, fork 50-78.
// Reading the fork's own decode (vec_dot_ptq1_0_q8_1_multi in vecdotq.cuh at d7b2896) showed it is
// leaner than my SIMD variant: v*3 per 16-bit lane, mask, and one byte_perm(0x7531) pulls trit t of
// four consecutive bytes, which are four CONSECUTIVE elements (byte j holds elements j, j+16, ...),
// so it needs no activation permutation at all.
//
// v4 therefore keeps everything the fork already has: the original 28-byte AoS weights, the fork's
// own q8_1 activation layout for one column (GGML_CUDA_Q8_1_SOA_ISUM: 32 K-blocks per group, word w
// of the group stored contiguously, ds = half2(d, exact int sum) per 32 values) and the fork's decode.
// Only the launch geometry changes: 8 warps x R rows per CTA, one lane per 128-weight block over the
// warp's R*nb consecutive blocks (instead of the stock generic table's 4 warps x 1 row).
// If this is fast, the fork integration is one kernel plus a dispatch check, with no model or
// quantizer changes, and the numbers match the stock kernel's to fp32 rounding.
//
// Variants:  A = activations read from global/L1 (like the fork),  S = staged in shared memory first.
//            raw = no decode (roofline for the same loads).
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static uint16_t f32_to_f16(float f) {  // normal range only
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int) ((x >> 23) & 0xFF) - 127 + 15;
    const uint32_t mant = x & 0x7FFFFFu;
    uint32_t h = sign | ((uint32_t) exp << 10) | (mant >> 13);
    if (mant & 0x1000u) h += 1;
    return (uint16_t) h;
}
static float f16_to_f32(uint16_t h) {
    const uint32_t x = ((uint32_t) (h & 0x8000u) << 16) | ((((h >> 10) & 0x1Fu) - 15 + 127) << 23) | ((uint32_t) (h & 0x3FFu) << 13);
    float f; memcpy(&f, &x, 4); return f;
}
__device__ __forceinline__ float h2f(uint32_t bits16) {
    float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short) bits16)); return f;
}
static int trit_cpu(const uint8_t * blk, int e) {  // 0..2, mirrors the fork's ptq1_0_trit
    uint8_t b; int n;
    if (e < 80) { b = blk[e & 15]; n = e >> 4; }
    else if (e < 120) { int t = e - 80; b = blk[16 + (t & 7)]; n = t >> 3; }
    else { int t = e - 120; b = blk[24 + (t & 1)]; n = t >> 1; }
    uint32_t v = b;
    for (int i = 0; i < n; ++i) v = (v * 3) & 0xFF;
    return (int) ((v * 3) >> 8);
}

// The fork's SOA_ISUM word index (ggml_cuda_ptq1_q8_word): ib = q8_1 block (32 values), w 0..7 qs, 8 = ds.
constexpr int GROUP_KB = 32, WORDS_PER_KB = 36, GROUP_WORDS = GROUP_KB * WORDS_PER_KB;
static int q8_word(int ib, int w) {
    const int kb = ib >> 2, sub = ib & 3, g = kb >> 5, lane = kb & 31;
    const int ww = w < 8 ? sub * 8 + w : 32 + sub;
    return g * GROUP_WORDS + ww * GROUP_KB + lane;
}

constexpr int NWARPS = 8;

// The fork's per-block dot (decode copied from vec_dot_ptq1_0_q8_1_multi, one column), reading the
// weight block as seven aligned 32-bit words and the activations through yw (word ww at yw[ww*32]).
template <bool RAW>
__device__ __forceinline__ float block_dot(const uint32_t * __restrict__ wp, const int * yw) {
    uint32_t w[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) w[j] = __ldg(wp + j);
    int sumi[4] = {0, 0, 0, 0};
#define U(sub, m) yw[((sub) * 8 + (m)) * GROUP_KB]
    if (RAW) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) sumi[t] = __dp4a((int) w[j], U(t, j), sumi[t]);
    } else {
#pragma unroll
        for (int g = 0; g < 4; ++g) {           // qs[0..15]: elements t*16 + 4g + 0..3
            uint32_t v_lo = __byte_perm(w[g], 0, 0x4140), v_hi = __byte_perm(w[g], 0, 0x4342);
#pragma unroll
            for (int t = 0; t < 5; ++t) {
                const uint32_t w_lo = v_lo * 3, w_hi = v_hi * 3;
                v_lo = w_lo & 0x00FF00FF; v_hi = w_hi & 0x00FF00FF;
                const int q = __byte_perm(w_lo, w_hi, 0x7531);
                const int e = t * 16 + 4 * g;
                sumi[e >> 5] = __dp4a(q, U(e >> 5, (e & 31) >> 2), sumi[e >> 5]);
            }
        }
#pragma unroll
        for (int g = 0; g < 2; ++g) {           // qs[16..23]: elements 80 + t*8 + 4g + 0..3
            uint32_t v_lo = __byte_perm(w[4 + g], 0, 0x4140), v_hi = __byte_perm(w[4 + g], 0, 0x4342);
#pragma unroll
            for (int t = 0; t < 5; ++t) {
                const uint32_t w_lo = v_lo * 3, w_hi = v_hi * 3;
                v_lo = w_lo & 0x00FF00FF; v_hi = w_hi & 0x00FF00FF;
                const int q = __byte_perm(w_lo, w_hi, 0x7531);
                const int e = 80 + t * 8 + 4 * g;
                sumi[e >> 5] = __dp4a(q, U(e >> 5, (e & 31) >> 2), sumi[e >> 5]);
            }
        }
        uint32_t v = (w[6] & 0xFF) | (((w[6] >> 8) & 0xFF) << 16);  // qh[0], qh[1]
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
            const uint32_t w0 = v * 3; v = w0 & 0x00FF00FF;
            const uint32_t w1 = v * 3; v = w1 & 0x00FF00FF;
            const int q = __byte_perm(w0, w1, 0x7531);
            sumi[3] = __dp4a(q, U(3, 6 + t / 2), sumi[3]);
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t ds = (uint32_t) yw[(32 + k) * GROUP_KB];
        acc += h2f(ds & 0xFFFF) * (float) (sumi[k] - (int) (short) (ds >> 16));
    }
#undef U
    return h2f(w[6] >> 16) * acc;
}

// STAGE: copy the activation column (nwords words) into shared memory first.
template <bool RAW, bool STAGE, int R>
__global__ void __launch_bounds__(NWARPS * 32) ptq1_mv4(const uint32_t * __restrict__ W, const int * __restrict__ Y,
                                                       float * __restrict__ out, int m, int nb, int nwords) {
    extern __shared__ int ys[];
    const int * yb = Y;
    if (STAGE) {
        for (int i = threadIdx.x; i < nwords; i += blockDim.x) ys[i] = __ldg(Y + i);
        __syncthreads();
        yb = ys;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * NWARPS + warp) * R;
    if (row0 >= m) return;
    const size_t base = (size_t) row0 * nb;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    int b = lane, r = 0;
    for (int i = lane; i < R * nb; i += 32) {
        const int * yw = yb + (b >> 5) * GROUP_WORDS + (b & 31);
        const float v = block_dot<RAW>(W + (base + i) * 7, yw);
#pragma unroll
        for (int rr = 0; rr < R; ++rr) if (rr == r) acc[rr] += v;
        b += 32;
        if (b >= nb) { b -= nb; ++r; }
    }
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        float v = acc[rr];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) out[row0 + rr] = v;
    }
}

template <bool RAW, bool STAGE, int R>
static float run(const uint32_t * W, const int * Y, float * out, int m, int nb, int nwords, int iters) {
    if (m % (NWARPS * R) || (R * nb) % 32 || nb < 32) return -1.0f;
    const size_t sm = STAGE ? (size_t) nwords * 4 : 0;
    if (sm > 48 * 1024) return -1.0f;
    dim3 grid(m / (NWARPS * R)), block(NWARPS * 32);
    for (int i = 0; i < 5; ++i) ptq1_mv4<RAW, STAGE, R><<<grid, block, sm>>>(W, Y, out, m, nb, nwords);
    CK(cudaGetLastError());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) ptq1_mv4<RAW, STAGE, R><<<grid, block, sm>>>(W, Y, out, m, nb, nwords);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms * 1000.0f / iters;
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 300;
    const int shapes[][2] = {{17408, 5120}, {5120, 17408}, {10240, 5120}, {12288, 5120}, {6144, 5120}, {5120, 6144}};
    const char * names[] = {"ffn_up/gate", "ffn_down", "attn_qkv", "attn_q", "attn_gate", "ssm_out"};
    const float fork[] = {71, 50, 70, 70, 68, 78};
    const float v3[] = {93, 95, 90, 93, 84, 91};  // v3 AoS LUT16
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s, sm_%d%d, %d SMs\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("%-12s %6s %6s | %-14s %8s %7s %9s | fork  v3-AoS\n", "matrix", "m", "k", "variant", "us", "GB/s", "max_err");
    std::mt19937 rng(1234);
    for (int si = 0; si < 6; ++si) {
        const int m = shapes[si][0], k = shapes[si][1], nb = k / 128;
        const size_t nblk = (size_t) m * nb;
        std::vector<uint8_t> W(nblk * 28);
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_real_distribution<float> dd(0.005f, 0.02f);
        for (size_t i = 0; i < nblk; ++i) {
            uint8_t * p = &W[i * 28];
            for (int j = 0; j < 26; ++j) p[j] = (uint8_t) byte(rng);
            const uint16_t h = f32_to_f16(dd(rng)); memcpy(p + 26, &h, 2);
        }
        // activation column in the fork's SOA_ISUM layout, K padded to a multiple of 32*128
        const int kpad = (k + GROUP_KB * 128 - 1) / (GROUP_KB * 128) * (GROUP_KB * 128);
        const int nwords = kpad / 128 * WORDS_PER_KB;
        std::vector<int32_t> Y(nwords, 0);
        std::vector<int8_t> xq(k); std::vector<float> dx(k / 32); std::vector<int> isum(k / 32, 0);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int ib = 0; ib < k / 32; ++ib) {
            float x[32], amax = 0;
            for (int e = 0; e < 32; ++e) { x[e] = nd(rng); amax = fmaxf(amax, fabsf(x[e])); }
            const uint16_t dh = f32_to_f16(amax / 127.0f);
            dx[ib] = f16_to_f32(dh);
            for (int e = 0; e < 32; ++e) { const int q = (int) lrintf(x[e] / dx[ib]); xq[ib * 32 + e] = (int8_t) (q > 127 ? 127 : q < -127 ? -127 : q); isum[ib] += xq[ib * 32 + e]; }
            for (int w = 0; w < 8; ++w) { int32_t v; memcpy(&v, &xq[ib * 32 + 4 * w], 4); Y[q8_word(ib, w)] = v; }
            Y[q8_word(ib, 8)] = (int32_t) ((uint32_t) dh | ((uint32_t) (uint16_t) (int16_t) isum[ib] << 16));
        }
        std::vector<double> ref(m); double rmax = 0;
        for (int r = 0; r < m; ++r) {
            double acc = 0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t * p = &W[((size_t) r * nb + b) * 28];
                uint16_t h; memcpy(&h, p + 26, 2);
                double blk = 0;
                for (int sub = 0; sub < 4; ++sub) {
                    long s = 0;
                    for (int e = 32 * sub; e < 32 * sub + 32; ++e) s += (long) (trit_cpu(p, e) - 1) * xq[b * 128 + e];
                    blk += (double) s * dx[b * 4 + sub];
                }
                acc += blk * f16_to_f32(h);
            }
            ref[r] = acc; rmax = fmax(rmax, fabs(acc));
        }
        uint32_t * dW; int * dY; float * dout;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dY, nwords * 4)); CK(cudaMemcpy(dY, Y.data(), nwords * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dout, m * 4));
        std::vector<float> o(m);
        const double gb = (double) nblk * 28 / 1e9;
        auto report = [&](const char * vn, float us, bool check) {
            if (us < 0) { printf("%-12s %6d %6d | %-14s %8s\n", names[si], m, k, vn, "n/a"); return; }
            char err[16] = "-";
            if (check) {
                CK(cudaMemcpy(o.data(), dout, m * 4, cudaMemcpyDeviceToHost));
                double e = 0; for (int r = 0; r < m; ++r) e = fmax(e, fabs(o[r] - ref[r]) / rmax);
                snprintf(err, sizeof err, "%.2e", e);
            }
            printf("%-12s %6d %6d | %-14s %8.1f %7.1f %9s | %4.0f  %4.0f\n", names[si], m, k, vn, us, gb / (us * 1e-6), err, fork[si], v3[si]);
        };
        report("raw     A R=4", run<true,  false, 4>(dW, dY, dout, m, nb, nwords, iters), false);
        report("raw     S R=4", run<true,  true,  4>(dW, dY, dout, m, nb, nwords, iters), false);
        report("fork-dc A R=2", run<false, false, 2>(dW, dY, dout, m, nb, nwords, iters), true);
        report("fork-dc A R=4", run<false, false, 4>(dW, dY, dout, m, nb, nwords, iters), true);
        report("fork-dc S R=4", run<false, true,  4>(dW, dY, dout, m, nb, nwords, iters), true);
        report("fork-dc S R=8", run<false, true,  8>(dW, dY, dout, m, nb, nwords, iters), true);
        cudaFree(dW); cudaFree(dY); cudaFree(dout);
    }
    printf("GB/s counts weight bytes only (28 B per 128 weights). Card peak is about 192 GB/s.\n");
    return 0;
}
