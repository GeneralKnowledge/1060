// K1 microbenchmark: one-token PTQ1_0 mat-vec on Pascal (sm_61), three decode variants.
// Standalone (no ggml). Build:  nvcc -O3 -arch=sm_61 -ccbin g++-12 -o ptq1_bench ptq1_bench.cu
//
// PTQ1_0 block (ggml-common.h in the PrismML fork): 128 weights in 28 bytes:
//   qs[24] (120 trits, 5 per byte, base-3 fraction), qh[2] (8 trits, 4 per byte), fp16 d.
// Element order follows ptq1_0_trit() in ggml-cuda/common.cuh:
//   e <  80: byte qs[e & 15],      trit n = e >> 4
//   e < 120: byte qs[16 + (t & 7)], trit n = t >> 3   (t = e - 80)
//   else   : byte qh[t & 1],        trit n = t >> 1   (t = e - 120)
// Trit n of byte v: apply v = (v*3) & 0xFF n times, then t = (v*3) >> 8, weight = t - 1.
//
// Kernel geometry: one warp per row (R rows per warp), 4 warps per CTA. A warp reads 4 blocks per
// step: 8 lanes per block, lanes 0-6 each load one 4-byte word of the 28-byte block (fully coalesced,
// 112 contiguous bytes), lane 7 applies the -sum(x) correction. Every lane runs the same 5-dp4a code;
// the activation layout puts zeros under trits that do not exist (qh 5th trit, the d bytes), so
// there is no divergence. Activations are int8 with one float scale per 128-block, pre-permuted on
// the host to line up with each variant's dp4a words (the real quantize kernel can write any layout).
//
// Variants: 0 = no decode (raw word into dp4a: memory roofline for this access pattern)
//           1 = shared-memory lookup table (byte -> 4 trits word + 5th trit)
//           2 = SIMD arithmetic (two bytes per 32-bit multiply, as the fork does)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <cuda_runtime.h>

static uint16_t f32_to_f16(float f) {  // round-to-nearest, normal range only (scales here are 0.005-0.02)
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    uint32_t h = sign | ((uint32_t) exp << 10) | (mant >> 13);
    if (mant & 0x1000u) h += 1;
    return (uint16_t) h;
}
static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = ((h >> 10) & 0x1F) - 15 + 127;
    const uint32_t x = sign | (exp << 23) | ((uint32_t) (h & 0x3FFu) << 13);
    float f; memcpy(&f, &x, 4); return f;
}
__device__ __forceinline__ float h2f(uint32_t bits16) {
    float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short) bits16)); return f;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static int elem_of(int s, int c, int n) {  // element index for lane s, byte c of its word, trit n; -1 = none
    if (s < 4) return 4 * s + c + 16 * n;
    if (s < 6) return 80 + 4 * (s - 4) + c + 8 * n;
    if (s == 6 && c < 2 && n < 4) return 120 + c + 2 * n;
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

template <int V, int R>
__global__ void __launch_bounds__(128) ptq1_mv(const uint32_t * __restrict__ W, const int * __restrict__ A,
                                              const float * __restrict__ da, const int * __restrict__ S,
                                              float * __restrict__ out, int m, int nb) {
    __shared__ uint32_t lut4[256];
    __shared__ uint32_t lut5[256];
    if (V == 1) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            uint32_t v = i, w4 = 0;
            for (int n = 0; n < 4; ++n) { w4 |= ((v * 3) >> 8) << (8 * n); v = (v * 3) & 0xFF; }
            lut4[i] = w4;
            lut5[i] = (v * 3) >> 8;
        }
        __syncthreads();
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int s = lane & 7, g = lane >> 3;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    if (row0 >= m) return;  // whole warp exits together (m % (4*R) == 0 is checked on the host)
    const size_t rw = (size_t) nb * 7;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

#pragma unroll 2
    for (int b = g; b < nb; b += 4) {  // nb % 4 == 0 is checked on the host
        const int * ap = A + ((size_t) b * 8 + s) * 5;
        const int a0 = __ldg(ap), a1 = __ldg(ap + 1), a2 = __ldg(ap + 2), a3 = __ldg(ap + 3), a4 = __ldg(ap + 4);
        const float dab = __ldg(da + b);
        const int sb = (s == 7) ? __ldg(S + b) : 0;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t w = (s < 7) ? __ldg(W + (size_t) (row0 + r) * rw + (size_t) b * 7 + s) : 0u;
            int sum = 0;
            if (V == 0) {
                sum = __dp4a((int) w, a0, sum); sum = __dp4a((int) w, a1, sum); sum = __dp4a((int) w, a2, sum);
                sum = __dp4a((int) w, a3, sum); sum = __dp4a((int) w, a4, sum);
            } else if (V == 1) {
                const uint32_t b0 = w & 0xFF, b1 = (w >> 8) & 0xFF, b2 = (w >> 16) & 0xFF, b3 = w >> 24;
                sum = __dp4a((int) lut4[b0], a0, sum);
                sum = __dp4a((int) lut4[b1], a1, sum);
                sum = __dp4a((int) lut4[b2], a2, sum);
                sum = __dp4a((int) lut4[b3], a3, sum);
                const uint32_t w5 = lut5[b0] | (lut5[b1] << 8) | (lut5[b2] << 16) | (lut5[b3] << 24);
                sum = __dp4a((int) w5, a4, sum);
            } else {
                const uint32_t lo = w & 0x00FF00FFu, hi = (w >> 8) & 0x00FF00FFu;
                const int as[5] = {a0, a1, a2, a3, a4};
                uint32_t p = 1;
#pragma unroll
                for (int n = 0; n < 5; ++n) {
                    const uint32_t vl = (lo * p) & 0x00FF00FFu, vh = (hi * p) & 0x00FF00FFu;
                    const uint32_t tl = ((vl * 3) >> 8) & 0x00FF00FFu, th = ((vh * 3) >> 8) & 0x00FF00FFu;
                    sum = __dp4a((int) (tl | (th << 8)), as[n], sum);
                    p *= 3;
                }
            }
            const uint32_t w6 = __shfl_sync(0xffffffffu, w, (lane & ~7) + 6);
            const float d = h2f(w6 >> 16);
            acc[r] += (float) (sum - sb) * (d * dab);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) out[row0 + r] = v;
    }
}

template <int V, int R>
static float run(const uint32_t * W, const int * A, const float * da, const int * S, float * out, int m, int nb, int iters) {
    dim3 grid(m / (4 * R)), block(128);
    for (int i = 0; i < 5; ++i) ptq1_mv<V, R><<<grid, block>>>(W, A, da, S, out, m, nb);
    CK(cudaGetLastError());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) ptq1_mv<V, R><<<grid, block>>>(W, A, da, S, out, m, nb);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    return ms * 1000.0f / iters;  // us per call
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 300;
    const int shapes[][2] = {{17408, 5120}, {5120, 17408}, {10240, 5120}, {12288, 5120}, {6144, 5120}, {5120, 6144}};
    const char * names[] = {"ffn_up/gate", "ffn_down", "attn_qkv", "attn_q", "attn_gate", "ssm_out"};
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s, sm_%d%d, %d SMs\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("%-12s %6s %6s | %-14s %8s %7s %9s\n", "matrix", "m", "k", "variant", "us", "GB/s", "max_err");
    std::mt19937 rng(1234);
    for (int si = 0; si < 6; ++si) {
        const int m = shapes[si][0], k = shapes[si][1], nb = k / 128;
        if (nb % 4 || m % 16) { printf("skip %d x %d\n", m, k); continue; }
        // weights
        std::vector<uint8_t> Wb((size_t) m * nb * 28);
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_real_distribution<float> dd(0.005f, 0.02f);
        for (size_t blk = 0; blk < (size_t) m * nb; ++blk) {
            uint8_t * p = &Wb[blk * 28];
            for (int i = 0; i < 26; ++i) p[i] = (uint8_t) byte(rng);
            const uint16_t h = f32_to_f16(dd(rng)); memcpy(p + 26, &h, 2);
        }
        // activations, int8 with one scale per 128-block
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<int8_t> xq(k); std::vector<float> dav(nb); std::vector<int> Sv(nb, 0);
        for (int b = 0; b < nb; ++b) {
            float x[128], amax = 0;
            for (int e = 0; e < 128; ++e) { x[e] = nd(rng); amax = fmaxf(amax, fabsf(x[e])); }
            dav[b] = amax / 127.0f;
            for (int e = 0; e < 128; ++e) { int q = (int) lrintf(x[e] / dav[b]); xq[b * 128 + e] = (int8_t) q; Sv[b] += q; }
        }
        // two activation layouts: T (trit-major, variants 0 and 2) and B (byte-major, variant 1)
        std::vector<int8_t> AT((size_t) nb * 8 * 5 * 4, 0), AB((size_t) nb * 8 * 5 * 4, 0);
        for (int b = 0; b < nb; ++b)
            for (int s = 0; s < 8; ++s)
                for (int c = 0; c < 4; ++c)
                    for (int n = 0; n < 5; ++n) {
                        const int e = elem_of(s, c, n);
                        const int8_t v = e < 0 ? 0 : xq[b * 128 + e];
                        const size_t base = ((size_t) b * 8 + s) * 20;
                        AT[base + n * 4 + c] = v;                            // word n, byte c
                        AB[base + (n < 4 ? c * 4 + n : 16 + c)] = v;          // word c (trits 0-3) / word 4 (5th trits)
                    }
        // CPU reference
        std::vector<double> ref(m);
        double rmax = 0;
        for (int r = 0; r < m; ++r) {
            double acc = 0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t * p = &Wb[((size_t) r * nb + b) * 28];
                uint16_t h; memcpy(&h, p + 26, 2);
                long isum = 0;
                for (int e = 0; e < 128; ++e) isum += (long) (trit_cpu(p, e) - 1) * xq[b * 128 + e];
                acc += (double) isum * f16_to_f32(h) * dav[b];
            }
            ref[r] = acc; rmax = fmax(rmax, fabs(acc));
        }
        uint32_t * dW; int *dAT, *dAB, *dS; float *dda, *dout;
        CK(cudaMalloc(&dW, Wb.size())); CK(cudaMemcpy(dW, Wb.data(), Wb.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dAT, AT.size())); CK(cudaMemcpy(dAT, AT.data(), AT.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dAB, AB.size())); CK(cudaMemcpy(dAB, AB.data(), AB.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dS, nb * 4)); CK(cudaMemcpy(dS, Sv.data(), nb * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dda, nb * 4)); CK(cudaMemcpy(dda, dav.data(), nb * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dout, m * 4));
        std::vector<float> o(m);
        const double gb = (double) Wb.size() / 1e9;
        auto report = [&](const char * vname, float us, bool check) {
            double err = 0;
            if (check) {
                CK(cudaMemcpy(o.data(), dout, m * 4, cudaMemcpyDeviceToHost));
                for (int r = 0; r < m; ++r) err = fmax(err, fabs(o[r] - ref[r]) / rmax);
            }
            if (check) printf("%-12s %6d %6d | %-14s %8.1f %7.1f %9.2e\n", names[si], m, k, vname, us, gb / (us * 1e-6), err);
            else       printf("%-12s %6d %6d | %-14s %8.1f %7.1f %9s\n",   names[si], m, k, vname, us, gb / (us * 1e-6), "-");
        };
        report("0 raw read",  run<0, 1>(dW, dAT, dda, dS, dout, m, nb, iters), false);
        report("1 LUT  R=1",  run<1, 1>(dW, dAB, dda, dS, dout, m, nb, iters), true);
        report("1 LUT  R=2",  run<1, 2>(dW, dAB, dda, dS, dout, m, nb, iters), true);
        report("1 LUT  R=4",  run<1, 4>(dW, dAB, dda, dS, dout, m, nb, iters), true);
        report("2 SIMD R=1",  run<2, 1>(dW, dAT, dda, dS, dout, m, nb, iters), true);
        report("2 SIMD R=2",  run<2, 2>(dW, dAT, dda, dS, dout, m, nb, iters), true);
        report("2 SIMD R=4",  run<2, 4>(dW, dAT, dda, dS, dout, m, nb, iters), true);
        cudaFree(dW); cudaFree(dAT); cudaFree(dAB); cudaFree(dS); cudaFree(dda); cudaFree(dout);
    }
    printf("GB/s counts weight bytes only (28 B per 128 weights), like experiments/lowbit/k1/SUMMARY.md.\n");
    printf("Fork baseline from test-backend-ops: ffn_up/gate 71, ffn_down 50, attn_qkv 70, attn_q 70, attn_gate 68, ssm_out 78 GB/s.\n");
    return 0;
}
