// K1 bench v3: PTQ1_0 one-token mat-vec on Pascal (sm_61).
// Build:  nvcc -O3 -arch=sm_61 -ccbin g++-12 -o ptq1_bench3 ptq1_bench3.cu
// v2 result (2026-12-05): planes raw read 130-145 GB/s, best decode 84-103 GB/s (fork 50-78): the decode
// is now the limit. v3 adds (a) decode 3 = LUT replicated 16x in shared memory, indexed by
// (byte << 4 | lane & 15), so a warp's 32 lookups hit at most 2-way bank conflicts; and (b) layout
// L = 1: read the original 28-byte AoS blocks (seven 4-byte loads per lane, one block per lane)
// with no repack, to see whether a fork integration can skip the repack.
// Everything below the v2 notes is unchanged unless marked v3.
//
// Lesson from v1 (ptq1_bench.cu): even with no decode at all, 4-byte loads of the 28-byte AoS
// blocks only read 63-72 GB/s, so the access pattern was the limit, not the base-3 decode.
//
// v2 changes:
//  * Weights are repacked at load into four planes over the flat block index i = row*nb + b
//    (same 28 bytes per block, so the same VRAM):
//      P0[i] = qs[0..7]   (8 B)   P1[i] = qs[8..15] (8 B)   P2[i] = qs[16..23] (8 B)
//      PH[i] = qh[0..1] | d << 16 (4 B)
//    One lane owns one whole block; consecutive lanes read consecutive blocks, so every load is a
//    fully coalesced 8-byte (or 4-byte) warp access with no wasted sector bytes.
//  * A warp owns R consecutive rows, i.e. R*nb consecutive blocks, and strides them 32 at a time.
//    (R*nb % 32 == 0 for all 27B shapes with R >= 4, so no lane idles.)
//  * Activations (int8, one scale per 128-block, permuted to match the decode) are staged once per
//    CTA in shared memory, word-major (act_s[w*nb + b]) so 32 lanes reading 32 blocks hit 32 banks.
//    With 8 warps x R rows per CTA the staging costs 128 B per 8*R*28 B of weights.
//
// Decode variants: 0 = none (raw read through the same pattern: the roofline),
//                  1 = 256-entry shared LUT for trits 0-3 of a byte + SIMD arithmetic for trit 4,
//                  2 = SIMD arithmetic for all five trits (two bytes per 32-bit multiply).
// Element order is the fork's ptq1_0_trit(): see ptq1_bench.cu for the derivation.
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

static uint16_t f32_to_f16(float f) {  // normal range only (scales here are 0.005-0.02)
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

// element index for qs word q (0..5) / qh (q == 6), byte c of that word, trit n
static int elem_of(int q, int c, int n) {
    if (q < 4) return 4 * q + c + 16 * n;
    if (q < 6) return 80 + 4 * (q - 4) + c + 8 * n;
    if (c < 2 && n < 4) return 120 + c + 2 * n;
    return -1;
}
static int trit_cpu(const uint8_t * blk, int e) {  // 0..2, mirrors ptq1_0_trit
    uint8_t b; int n;
    if (e < 80) { b = blk[e & 15]; n = e >> 4; }
    else if (e < 120) { int t = e - 80; b = blk[16 + (t & 7)]; n = t >> 3; }
    else { int t = e - 120; b = blk[24 + (t & 1)]; n = t >> 1; }
    uint32_t v = b;
    for (int i = 0; i < n; ++i) v = (v * 3) & 0xFF;
    return (int) ((v * 3) >> 8);
}

// Activation words per block, layout shared by variants 1 and 2 (32 words = 128 int8):
//   word q*5 + c (q 0..5, c 0..3): trits 0-3 of byte c of qs word q   -> [x(q,c,0..3)]
//   word q*5 + 4               : trit 4 of the four bytes of word q   -> [x(q,0..3,4)]
//   word 30 + c (c 0..1)       : trits 0-3 of qh byte c               -> [x(6,c,0..3)]
// Variant 2 builds per-trit words [t(byte0..3, n)], so it uses a second layout (AT):
//   word q*5 + n: [x(q,0..3,n)]; words 30, 31 as above (qh decoded per byte).

template <int V>
__device__ __forceinline__ int dot_word(uint32_t w, const int * __restrict__ a, int stride, const uint32_t * lut4, int sum, int l16 = 0) {
    // a[k*stride] is activation word k of this word's group (5 words)
    if (V == 0) {
#pragma unroll
        for (int k = 0; k < 5; ++k) sum = __dp4a((int) w, a[k * stride], sum);
        return sum;
    }
    const uint32_t lo = w & 0x00FF00FFu, hi = (w >> 8) & 0x00FF00FFu;
    if (V == 3) {  // v3: lut4 is the 16x replicated table, l16 = lane & 15
        sum = __dp4a((int) lut4[((w & 0xFF) << 4) | l16],         a[0],          sum);
        sum = __dp4a((int) lut4[(((w >> 8) & 0xFF) << 4) | l16],  a[stride],     sum);
        sum = __dp4a((int) lut4[(((w >> 16) & 0xFF) << 4) | l16], a[2 * stride], sum);
        sum = __dp4a((int) lut4[((w >> 24) << 4) | l16],          a[3 * stride], sum);
        const uint32_t vl = (lo * 81u) & 0x00FF00FFu, vh = (hi * 81u) & 0x00FF00FFu;
        const uint32_t t5 = (((vl * 3u) >> 8) & 0x00FF00FFu) | ((((vh * 3u) >> 8) & 0x00FF00FFu) << 8);
        return __dp4a((int) t5, a[4 * stride], sum);
    }
    if (V == 1) {
        sum = __dp4a((int) lut4[w & 0xFF],         a[0],          sum);
        sum = __dp4a((int) lut4[(w >> 8) & 0xFF],  a[stride],     sum);
        sum = __dp4a((int) lut4[(w >> 16) & 0xFF], a[2 * stride], sum);
        sum = __dp4a((int) lut4[w >> 24],          a[3 * stride], sum);
        const uint32_t vl = (lo * 81u) & 0x00FF00FFu, vh = (hi * 81u) & 0x00FF00FFu;
        const uint32_t t5 = (((vl * 3u) >> 8) & 0x00FF00FFu) | ((((vh * 3u) >> 8) & 0x00FF00FFu) << 8);
        return __dp4a((int) t5, a[4 * stride], sum);
    }
    uint32_t p = 1;
#pragma unroll
    for (int n = 0; n < 5; ++n) {
        const uint32_t vl = (lo * p) & 0x00FF00FFu, vh = (hi * p) & 0x00FF00FFu;
        const uint32_t t = (((vl * 3u) >> 8) & 0x00FF00FFu) | ((((vh * 3u) >> 8) & 0x00FF00FFu) << 8);
        sum = __dp4a((int) t, a[n * stride], sum);
        p *= 3u;
    }
    return sum;
}

constexpr int NWARPS = 8;

template <int V, int R, int L>
__global__ void __launch_bounds__(NWARPS * 32) ptq1_mv2(
        const uint32_t * __restrict__ WA,  // v3: original AoS blocks, 7 words each (L == 1)
        const uint2 * __restrict__ P0, const uint2 * __restrict__ P1, const uint2 * __restrict__ P2,
        const uint32_t * __restrict__ PH, const int * __restrict__ A, const float * __restrict__ da,
        const int * __restrict__ S, float * __restrict__ out, int m, int nb) {
    extern __shared__ int smem[];
    int * act_s = smem;                       // 32 * nb words, word-major
    float * da_s = (float *) (act_s + 32 * nb);
    int * S_s = (int *) (da_s + nb);
    __shared__ uint32_t lut4[V == 3 ? 4096 : 256];

    for (int i = threadIdx.x; i < 32 * nb; i += blockDim.x) {
        const int b = i % nb, w = i / nb;
        act_s[i] = __ldg(A + (size_t) b * 32 + w);
    }
    for (int i = threadIdx.x; i < nb; i += blockDim.x) { da_s[i] = __ldg(da + i); S_s[i] = __ldg(S + i); }
    if (V == 1 || V == 3) {
        const int sh = V == 3 ? 4 : 0;
        for (int i = threadIdx.x; i < (256 << sh); i += blockDim.x) {
            uint32_t v = i >> sh, w4 = 0;
            for (int n = 0; n < 4; ++n) { w4 |= ((v * 3) >> 8) << (8 * n); v = (v * 3) & 0xFF; }
            lut4[i] = w4;
        }
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * NWARPS + warp) * R;
    if (row0 >= m) return;
    const size_t base = (size_t) row0 * nb;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    int b = lane, r = 0;                     // block within row, row offset; nb >= 32 so one wrap max
    const int total = R * nb;
#pragma unroll 2
    for (int i = lane; i < total; i += 32) {
        uint2 q01, q23, q45; uint32_t hd;
        if (L == 0) {
            q01 = __ldg(P0 + base + i); q23 = __ldg(P1 + base + i); q45 = __ldg(P2 + base + i);
            hd = __ldg(PH + base + i);
        } else {
            const uint32_t * wp = WA + (base + i) * 7;
            q01.x = __ldg(wp); q01.y = __ldg(wp + 1); q23.x = __ldg(wp + 2); q23.y = __ldg(wp + 3);
            q45.x = __ldg(wp + 4); q45.y = __ldg(wp + 5); hd = __ldg(wp + 6);
        }
        const int l16 = lane & 15;
        const int * a = act_s + b;           // word k of this block: a[k * nb]
        int sum = 0;
        sum = dot_word<V>(q01.x, a + 0 * 5 * nb, nb, lut4, sum, l16);
        sum = dot_word<V>(q01.y, a + 1 * 5 * nb, nb, lut4, sum, l16);
        sum = dot_word<V>(q23.x, a + 2 * 5 * nb, nb, lut4, sum, l16);
        sum = dot_word<V>(q23.y, a + 3 * 5 * nb, nb, lut4, sum, l16);
        sum = dot_word<V>(q45.x, a + 4 * 5 * nb, nb, lut4, sum, l16);
        sum = dot_word<V>(q45.y, a + 5 * 5 * nb, nb, lut4, sum, l16);
        if (V == 0) {
            sum = __dp4a((int) hd, a[30 * nb], sum);
            sum = __dp4a((int) hd, a[31 * nb], sum);
        } else {  // qh bytes 0, 1: trits 0-3 each, per byte
            uint32_t w0, w1;
            if (V == 1) { w0 = lut4[hd & 0xFF]; w1 = lut4[(hd >> 8) & 0xFF]; }
            else if (V == 3) { w0 = lut4[((hd & 0xFF) << 4) | l16]; w1 = lut4[(((hd >> 8) & 0xFF) << 4) | l16]; }
            else {
                w0 = 0; w1 = 0;
                uint32_t v0 = hd & 0xFF, v1 = (hd >> 8) & 0xFF;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    w0 |= ((v0 * 3) >> 8) << (8 * n); v0 = (v0 * 3) & 0xFF;
                    w1 |= ((v1 * 3) >> 8) << (8 * n); v1 = (v1 * 3) & 0xFF;
                }
            }
            sum = __dp4a((int) w0, a[30 * nb], sum);
            sum = __dp4a((int) w1, a[31 * nb], sum);
        }
        const float v = (float) (sum - S_s[b]) * (h2f(hd >> 16) * da_s[b]);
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

struct Dev { uint32_t * WA; uint2 *P0, *P1, *P2; uint32_t * PH; int *A1, *A2, *S; float *da, *out; };

template <int V, int R, int L>
static float run(const Dev & d, int m, int nb, int iters) {
    if (m % (NWARPS * R) || (R * nb) % 32 || nb < 32) return -1.0f;
    const size_t sm = (size_t) nb * (32 * 4 + 8);
    if (sm + (V == 3 ? 16384 : 1024) > 48 * 1024) return -1.0f;
    const int * A = V == 2 ? d.A2 : d.A1;  // V 0, 1, 3 use A1
    dim3 grid(m / (NWARPS * R)), block(NWARPS * 32);
    for (int i = 0; i < 5; ++i) ptq1_mv2<V, R, L><<<grid, block, sm>>>(d.WA, d.P0, d.P1, d.P2, d.PH, A, d.da, d.S, d.out, m, nb);
    CK(cudaGetLastError());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) ptq1_mv2<V, R, L><<<grid, block, sm>>>(d.WA, d.P0, d.P1, d.P2, d.PH, A, d.da, d.S, d.out, m, nb);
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
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s, sm_%d%d, %d SMs\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("%-12s %6s %6s | %-13s %8s %7s %9s | fork GB/s\n", "matrix", "m", "k", "variant", "us", "GB/s", "max_err");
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
        // load-time repack into planes (what a fork integration would do once at model load)
        std::vector<uint8_t> P0(nblk * 8), P1(nblk * 8), P2(nblk * 8), PH(nblk * 4);
        for (size_t i = 0; i < nblk; ++i) {
            memcpy(&P0[i * 8], &W[i * 28 + 0], 8);
            memcpy(&P1[i * 8], &W[i * 28 + 8], 8);
            memcpy(&P2[i * 8], &W[i * 28 + 16], 8);
            memcpy(&PH[i * 4], &W[i * 28 + 24], 4);
        }
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<int8_t> xq(k); std::vector<float> dav(nb); std::vector<int> Sv(nb, 0);
        for (int b = 0; b < nb; ++b) {
            float x[128], amax = 0;
            for (int e = 0; e < 128; ++e) { x[e] = nd(rng); amax = fmaxf(amax, fabsf(x[e])); }
            dav[b] = amax / 127.0f;
            for (int e = 0; e < 128; ++e) { const int q = (int) lrintf(x[e] / dav[b]); xq[b * 128 + e] = (int8_t) q; Sv[b] += q; }
        }
        std::vector<int8_t> A1((size_t) nb * 128, 0), A2((size_t) nb * 128, 0);
        for (int b = 0; b < nb; ++b) {
            int8_t * a1 = &A1[(size_t) b * 128], * a2 = &A2[(size_t) b * 128];
            auto X = [&](int q, int c, int n) -> int8_t { const int e = elem_of(q, c, n); return e < 0 ? 0 : xq[b * 128 + e]; };
            for (int q = 0; q < 6; ++q)
                for (int c = 0; c < 4; ++c)
                    for (int n = 0; n < 5; ++n) {
                        a1[(n < 4 ? q * 5 + c : q * 5 + 4) * 4 + (n < 4 ? n : c)] = X(q, c, n);
                        a2[(q * 5 + n) * 4 + c] = X(q, c, n);
                    }
            for (int c = 0; c < 2; ++c)
                for (int n = 0; n < 4; ++n) { a1[(30 + c) * 4 + n] = X(6, c, n); a2[(30 + c) * 4 + n] = X(6, c, n); }
        }
        std::vector<double> ref(m); double rmax = 0;
        for (int r = 0; r < m; ++r) {
            double acc = 0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t * p = &W[((size_t) r * nb + b) * 28];
                uint16_t h; memcpy(&h, p + 26, 2);
                long isum = 0;
                for (int e = 0; e < 128; ++e) isum += (long) (trit_cpu(p, e) - 1) * xq[b * 128 + e];
                acc += (double) isum * f16_to_f32(h) * dav[b];
            }
            ref[r] = acc; rmax = fmax(rmax, fabs(acc));
        }
        Dev d;
        CK(cudaMalloc(&d.WA, W.size())); CK(cudaMemcpy(d.WA, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d.P0, P0.size())); CK(cudaMemcpy(d.P0, P0.data(), P0.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d.P1, P1.size())); CK(cudaMemcpy(d.P1, P1.data(), P1.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d.P2, P2.size())); CK(cudaMemcpy(d.P2, P2.data(), P2.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d.PH, PH.size())); CK(cudaMemcpy(d.PH, PH.data(), PH.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d.A1, A1.size())); CK(cudaMemcpy(d.A1, A1.data(), A1.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d.A2, A2.size())); CK(cudaMemcpy(d.A2, A2.data(), A2.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d.S, nb * 4)); CK(cudaMemcpy(d.S, Sv.data(), nb * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d.da, nb * 4)); CK(cudaMemcpy(d.da, dav.data(), nb * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d.out, m * 4));
        std::vector<float> o(m);
        const double gb = (double) nblk * 28 / 1e9;
        auto report = [&](const char * vn, float us, bool check) {
            if (us < 0) { printf("%-12s %6d %6d | %-13s %8s\n", names[si], m, k, vn, "n/a"); return; }
            char err[16] = "-";
            if (check) {
                CK(cudaMemcpy(o.data(), d.out, m * 4, cudaMemcpyDeviceToHost));
                double e = 0; for (int r = 0; r < m; ++r) e = fmax(e, fabs(o[r] - ref[r]) / rmax);
                snprintf(err, sizeof err, "%.2e", e);
            }
            printf("%-12s %6d %6d | %-13s %8.1f %7.1f %9s | %.0f\n", names[si], m, k, vn, us, gb / (us * 1e-6), err, fork[si]);
        };
        report("planes raw   ", run<0, 4, 0>(d, m, nb, iters), false);
        report("planes LUT   ", run<1, 4, 0>(d, m, nb, iters), true);
        report("planes LUT16 ", run<3, 4, 0>(d, m, nb, iters), true);
        report("planes SIMD  ", run<2, 4, 0>(d, m, nb, iters), true);
        report("AoS    raw   ", run<0, 4, 1>(d, m, nb, iters), false);
        report("AoS    LUT   ", run<1, 4, 1>(d, m, nb, iters), true);
        report("AoS    LUT16 ", run<3, 4, 1>(d, m, nb, iters), true);
        report("AoS    SIMD  ", run<2, 4, 1>(d, m, nb, iters), true);
        cudaFree(d.WA); cudaFree(d.P0); cudaFree(d.P1); cudaFree(d.P2); cudaFree(d.PH); cudaFree(d.A1); cudaFree(d.A2);
        cudaFree(d.S); cudaFree(d.da); cudaFree(d.out);
    }
    printf("GB/s counts weight bytes only (28 B per 128 weights). Card peak is about 192 GB/s.\n");
    return 0;
}
