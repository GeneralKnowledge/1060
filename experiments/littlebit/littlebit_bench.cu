// LittleBit factorised matmul on one layer, straight from packed bits.
//
//   y = u1 * (sign(U) @ (l * (sign(V) @ (v2 * x))))     (+ a residual pair)
//
// The effective weight matrix is never built. Each stage is a GEMV over a
// row-major bit matrix (bit = 1 means -1, LSB first, as lbprep.py packs it):
//
//   f32   activations in fp32 shared memory, each bit flips the sign of one
//         activation (exact: no multiplies, no rounding beyond fp32 adds)
//   dp4a  activations quantised to int8 per 32 values (like ggml's Q8_1);
//         sum(sign*q) = sum(q) - 2*sum(bit*q), the second term by dp4a on
//         bits spread into bytes. Pascal (sm_61) runs dp4a at 4x int8 rate.
//
// Reference points on the same GPU:
//   folded   SamsungLabs' inference path: scales folded into two dense
//            matrices (s x in, out x s), two cuBLAS SGEMMs. fp32, because
//            Pascal consumer GPUs run fp16 maths at 1/64 rate.
//   dense    one cuBLAS SGEMM with a full out x in fp32 matrix (roofline).
//
// Every run checks each kernel's output against an fp64 CPU reference
// computed from the same factors, and prints one JSON line per measurement.
//
// Build: nvcc -O3 -arch=sm_61 -o littlebit_bench littlebit_bench.cu -lcublas

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                         \
    do {                                                                              \
        cudaError_t e_ = (x);                                                         \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)
#define CB(x)                                                                         \
    do {                                                                              \
        cublasStatus_t s_ = (x);                                                      \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                            \
            fprintf(stderr, "%s:%d %s: cublas %d\n", __FILE__, __LINE__, #x, (int)s_); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

static constexpr int MAX_BATCH = 8;
static constexpr int WARPS = 8;             // per block
static constexpr int ROWS_PER_WARP = 4;
static constexpr int ROWS_PER_BLOCK = WARPS * ROWS_PER_WARP;
static constexpr int CHUNK_WORDS = 32;      // one word per lane: 1024 activations per chunk

// ------------------------------------------------------------------ f32 ----
// grid.x: row blocks, grid.y: K chunks. out[b*rows + r] += oscale[r] * sum_j s(r,j) * in_scale[j] * x[b*kpad + j]
template <int NB>
__global__ void gemv_bits_f32(const uint32_t * __restrict__ bits, int rows, int words,
                              const float * __restrict__ x, int kpad,
                              const float * __restrict__ in_scale,
                              const float * __restrict__ oscale, float * __restrict__ out, int ostride) {
    __shared__ float sx[NB][CHUNK_WORDS * 33];  // padded: lane-major, conflict-free
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int w0 = blockIdx.y * CHUNK_WORDS;
    const int nw = min(CHUNK_WORDS, words - w0);

    for (int i = threadIdx.x; i < CHUNK_WORDS * 32; i += blockDim.x) {
        const int j = w0 * 32 + i;
        const bool ok = (i >> 5) < nw;
        const float sc = (ok && in_scale) ? in_scale[j] : 1.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) sx[b][(i >> 5) * 33 + (i & 31)] = ok ? x[b * kpad + j] * sc : 0.0f;
    }
    __syncthreads();

    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        const int r = blockIdx.x * ROWS_PER_BLOCK + warp * ROWS_PER_WARP + rr;
        if (r >= rows) break;
        float acc[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
        if (lane < nw) {
            const uint32_t w = bits[(size_t)r * words + w0 + lane];
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const uint32_t flip = ((w >> k) & 1u) << 31;
#pragma unroll
                for (int b = 0; b < NB; ++b)
                    acc[b] += __int_as_float(__float_as_int(sx[b][lane * 33 + k]) ^ flip);
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float v = acc[b];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) atomicAdd(&out[b * ostride + r], oscale[r] * v);
        }
    }
}

// ----------------------------------------------------------------- dp4a ----
// Quantise x*in_scale to int8 in blocks of 32 (one bit word per block).
// q: NB x kpad int8, d: NB x words scale, qsum: NB x words sum of q.
__global__ void quantize_q8(const float * __restrict__ x, int kpad, int words,
                            const float * __restrict__ in_scale, int8_t * __restrict__ q,
                            float * __restrict__ d, int * __restrict__ qsum) {
    const int b = blockIdx.y;
    const int wid = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (wid >= words) return;
    const int j = wid * 32 + lane;
    const float v = x[b * kpad + j] * (in_scale ? in_scale[j] : 1.0f);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float dd = amax / 127.0f;
    const int qi = amax > 0.0f ? __float2int_rn(v / dd) : 0;
    q[(size_t)b * kpad + j] = (int8_t)qi;
    int s = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) {
        d[b * words + wid] = dd;
        qsum[b * words + wid] = s;
    }
}

// Four bits -> four bytes of 0/1 (no carries: the shifted copies don't overlap).
__device__ __forceinline__ int spread4(uint32_t nib) { return (int)((nib * 0x00204081u) & 0x01010101u); }

template <int NB>
__global__ void gemv_bits_dp4a(const uint32_t * __restrict__ bits, int rows, int words,
                               const int8_t * __restrict__ q, int kpad, const float * __restrict__ d,
                               const int * __restrict__ qsum, const float * __restrict__ oscale,
                               float * __restrict__ out, int ostride) {
    __shared__ int sq[NB][CHUNK_WORDS * 9];  // 8 ints per word, padded to 9
    __shared__ float sd[NB][CHUNK_WORDS];
    __shared__ int ss[NB][CHUNK_WORDS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int w0 = blockIdx.y * CHUNK_WORDS;
    const int nw = min(CHUNK_WORDS, words - w0);

    for (int i = threadIdx.x; i < CHUNK_WORDS * 8; i += blockDim.x) {
        const int wi = i >> 3;
#pragma unroll
        for (int b = 0; b < NB; ++b)
            sq[b][wi * 9 + (i & 7)] = wi < nw ? ((const int *)(q + (size_t)b * kpad))[(w0 + wi) * 8 + (i & 7)] : 0;
    }
    for (int i = threadIdx.x; i < CHUNK_WORDS; i += blockDim.x) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            sd[b][i] = i < nw ? d[b * words + w0 + i] : 0.0f;
            ss[b][i] = i < nw ? qsum[b * words + w0 + i] : 0;
        }
    }
    __syncthreads();

    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        const int r = blockIdx.x * ROWS_PER_BLOCK + warp * ROWS_PER_WARP + rr;
        if (r >= rows) break;
        float acc[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
        if (lane < nw) {
            const uint32_t w = bits[(size_t)r * words + w0 + lane];
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int neg = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) neg = __dp4a(spread4((w >> (4 * k)) & 0xFu), sq[b][lane * 9 + k], neg);
                acc[b] = sd[b][lane] * (float)(ss[b][lane] - 2 * neg);
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float v = acc[b];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) atomicAdd(&out[b * ostride + r], oscale[r] * v);
        }
    }
}

// --------------------------------------------------------------- helpers ----
__global__ void fold_rows(const uint32_t * bits, int rows, int words, int cols, const float * rs,
                          const float * cs, float * dense /* rows x cols, row-major */) {
    const size_t n = (size_t)rows * cols;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / cols), c = (int)(i % cols);
        const float sgn = ((bits[(size_t)r * words + c / 32] >> (c % 32)) & 1u) ? -1.0f : 1.0f;
        dense[i] = rs[r] * sgn * cs[c];
    }
}

__global__ void fill_random(float * p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)i * 2654435761u ^ seed;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
        p[i] = ((h & 0xFFFF) / 32768.0f - 1.0f) * 0.02f;
    }
}

struct Pair {
    std::vector<uint32_t> U, V;  // out x wu, s x wv
    std::vector<float> u1, l, v2;
    uint32_t *dU = nullptr, *dV = nullptr;
    float *du1 = nullptr, *dl = nullptr, *dv2 = nullptr;
};

struct Factors {
    int out = 0, in = 0, s = 0, wu = 0, wv = 0;
    std::vector<Pair> pairs;
};

static Factors load_lbf(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    char magic[4];
    uint32_t hdr[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "LBF1", 4) || fread(hdr, 4, 4, f) != 4) {
        fprintf(stderr, "%s: not an LBF1 file\n", path);
        exit(1);
    }
    Factors F;
    F.out = hdr[0]; F.in = hdr[1]; F.s = hdr[2];
    F.wu = (F.s + 31) / 32; F.wv = (F.in + 31) / 32;
    F.pairs.resize(hdr[3]);
    auto rd = [&](void * p, size_t n) {
        if (fread(p, 1, n, f) != n) { fprintf(stderr, "%s: truncated\n", path); exit(1); }
    };
    for (auto & p : F.pairs) {
        p.U.resize((size_t)F.out * F.wu); rd(p.U.data(), p.U.size() * 4);
        p.V.resize((size_t)F.s * F.wv);   rd(p.V.data(), p.V.size() * 4);
        p.u1.resize(F.out); rd(p.u1.data(), F.out * 4);
        p.l.resize(F.s);    rd(p.l.data(), F.s * 4);
        p.v2.resize(F.in);  rd(p.v2.data(), F.in * 4);
    }
    fclose(f);
    return F;
}

static inline bool neg_bit(const std::vector<uint32_t> & bits, int words, int r, int c) {
    return (bits[(size_t)r * words + c / 32] >> (c % 32)) & 1u;
}

// fp64 reference: y[b][o] for x[b][in]
static std::vector<double> reference(const Factors & F, const std::vector<float> & x, int nb) {
    std::vector<double> y((size_t)nb * F.out, 0.0);
    for (const auto & p : F.pairs) {
        for (int b = 0; b < nb; ++b) {
            std::vector<double> t(F.s, 0.0);
            for (int r = 0; r < F.s; ++r) {
                double acc = 0;
                for (int j = 0; j < F.in; ++j) {
                    const double a = (double)x[(size_t)b * F.in + j] * p.v2[j];
                    acc += neg_bit(p.V, F.wv, r, j) ? -a : a;
                }
                t[r] = acc * p.l[r];
            }
            for (int o = 0; o < F.out; ++o) {
                double acc = 0;
                for (int r = 0; r < F.s; ++r) acc += neg_bit(p.U, F.wu, o, r) ? -t[r] : t[r];
                y[(size_t)b * F.out + o] += acc * p.u1[o];
            }
        }
    }
    return y;
}

static double rel_err(const std::vector<float> & got, const std::vector<double> & ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        num += (got[i] - ref[i]) * (got[i] - ref[i]);
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

template <typename Fn>
static double time_us(Fn fn, int iters) {
    for (int i = 0; i < 10; ++i) fn();
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    std::vector<double> runs;
    const int reps = 5, per = std::max(1, iters / reps);
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a));
        for (int i = 0; i < per; ++i) fn();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        runs.push_back(1000.0 * ms / per);
    }
    std::sort(runs.begin(), runs.end());
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return runs[reps / 2];
}

template <int NB>
static void launch_f32(const uint32_t * bits, int rows, int words, const float * x, int kpad,
                       const float * in_scale, const float * oscale, float * out, int ostride) {
    dim3 grid((rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, (words + CHUNK_WORDS - 1) / CHUNK_WORDS);
    gemv_bits_f32<NB><<<grid, WARPS * 32>>>(bits, rows, words, x, kpad, in_scale, oscale, out, ostride);
}

int main(int argc, char ** argv) {
    std::string path, device_note;
    std::vector<int> batches = {1, 4, 8};
    std::vector<int> big_batches = {512};
    int iters = 200;
    bool check = true, dense = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--factors") path = next();
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--no-check") check = false;
        else if (a == "--no-dense") dense = false;
        else if (a == "--prefill") { big_batches.clear(); std::string v = next(); if (v != "0") big_batches.push_back(std::stoi(v)); }
        else { fprintf(stderr, "usage: %s --factors lb.lbf [--iters N] [--prefill N|0] [--no-check] [--no-dense]\n", argv[0]); return 2; }
    }
    if (path.empty()) { fprintf(stderr, "--factors is required\n"); return 2; }

    Factors F = load_lbf(path.c_str());
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    size_t free0, total;
    CK(cudaMemGetInfo(&free0, &total));
    fprintf(stderr, "%s, sm_%d%d, %.0f MB free of %.0f MB; factors out=%d in=%d s=%d pairs=%zu\n", prop.name,
            prop.major, prop.minor, free0 / 1e6, total / 1e6, F.out, F.in, F.s, F.pairs.size());

    const int kin = F.wv * 32, ks = F.wu * 32;  // padded lengths
    size_t factor_bytes = 0;
    for (auto & p : F.pairs) {
        CK(cudaMalloc(&p.dU, p.U.size() * 4)); CK(cudaMemcpy(p.dU, p.U.data(), p.U.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&p.dV, p.V.size() * 4)); CK(cudaMemcpy(p.dV, p.V.data(), p.V.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> v2p(kin, 0.0f);
        std::copy(p.v2.begin(), p.v2.end(), v2p.begin());
        CK(cudaMalloc(&p.du1, F.out * 4)); CK(cudaMemcpy(p.du1, p.u1.data(), F.out * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&p.dl, F.s * 4));    CK(cudaMemcpy(p.dl, p.l.data(), F.s * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&p.dv2, kin * 4));   CK(cudaMemcpy(p.dv2, v2p.data(), kin * 4, cudaMemcpyHostToDevice));
        factor_bytes += p.U.size() * 4 + p.V.size() * 4 + (F.out + F.s + F.in) * 4;
    }
    size_t free1;
    CK(cudaMemGetInfo(&free1, &total));

    const int nbmax = MAX_BATCH;
    float *dx, *dt, *dy;
    int8_t * dq;
    float * dd;
    int * dqs;
    const int qk = std::max(kin, ks), qw = qk / 32;
    CK(cudaMalloc(&dx, (size_t)nbmax * kin * 4));
    CK(cudaMalloc(&dt, (size_t)nbmax * ks * 4 * F.pairs.size()));
    CK(cudaMalloc(&dy, (size_t)nbmax * F.out * 4));
    CK(cudaMalloc(&dq, (size_t)nbmax * qk));
    CK(cudaMalloc(&dd, (size_t)nbmax * qw * 4));
    CK(cudaMalloc(&dqs, (size_t)nbmax * qw * 4));
    const size_t scratch_bytes = (size_t)nbmax * (kin * 4 + ks * 4 * F.pairs.size() + F.out * 4 + qk + qw * 8);

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t)nbmax * F.in), hxp((size_t)nbmax * kin, 0.0f);
    for (int b = 0; b < nbmax; ++b)
        for (int j = 0; j < F.in; ++j) hxp[(size_t)b * kin + j] = hx[(size_t)b * F.in + j] = nd(rng);
    CK(cudaMemcpy(dx, hxp.data(), hxp.size() * 4, cudaMemcpyHostToDevice));
    std::vector<double> yref;
    if (check) {
        fprintf(stderr, "computing fp64 reference on the CPU...\n");
        yref = reference(F, hx, nbmax);
    }

    auto emit = [&](const char * kernel, int nb, double us, size_t wbytes, double err) {
        printf("{\"tool\": \"littlebit_bench\", \"kernel\": \"%s\", \"source\": \"%s\", \"out\": %d, \"in\": %d, "
               "\"rank\": %d, \"pairs\": %zu, \"batch\": %d, \"us_median\": %.2f, \"weight_bytes\": %zu, "
               "\"scratch_bytes\": %zu, \"rel_err\": %.3e, \"device\": \"%s\", \"vram_delta_bytes\": %zu}\n",
               kernel, path.c_str(), F.out, F.in, F.s, F.pairs.size(), nb, us, wbytes, scratch_bytes, err,
               prop.name, free0 - free1);
        fflush(stdout);
    };
    auto check_y = [&](int nb) -> double {
        if (!check) return NAN;
        std::vector<float> hy((size_t)nb * F.out);
        CK(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> r(yref.begin(), yref.begin() + (size_t)nb * F.out);
        return rel_err(hy, r);
    };

    // ---- f32 bit kernels
    auto run_f32 = [&](int nb) {
        CK(cudaMemsetAsync(dt, 0, (size_t)nb * ks * 4 * F.pairs.size()));
        CK(cudaMemsetAsync(dy, 0, (size_t)nb * F.out * 4));
        for (size_t pi = 0; pi < F.pairs.size(); ++pi) {
            auto & p = F.pairs[pi];
            float * t = dt + pi * (size_t)nbmax * ks;
            switch (nb) {
                case 1: launch_f32<1>(p.dV, F.s, F.wv, dx, kin, p.dv2, p.dl, t, ks);
                        launch_f32<1>(p.dU, F.out, F.wu, t, ks, nullptr, p.du1, dy, F.out); break;
                case 4: launch_f32<4>(p.dV, F.s, F.wv, dx, kin, p.dv2, p.dl, t, ks);
                        launch_f32<4>(p.dU, F.out, F.wu, t, ks, nullptr, p.du1, dy, F.out); break;
                case 8: launch_f32<8>(p.dV, F.s, F.wv, dx, kin, p.dv2, p.dl, t, ks);
                        launch_f32<8>(p.dU, F.out, F.wu, t, ks, nullptr, p.du1, dy, F.out); break;
                default: fprintf(stderr, "batch %d not built\n", nb); exit(2);
            }
        }
        CK(cudaGetLastError());
    };
    // ---- dp4a bit kernels
    auto run_dp4a = [&](int nb) {
        CK(cudaMemsetAsync(dt, 0, (size_t)nb * ks * 4 * F.pairs.size()));
        CK(cudaMemsetAsync(dy, 0, (size_t)nb * F.out * 4));
        for (size_t pi = 0; pi < F.pairs.size(); ++pi) {
            auto & p = F.pairs[pi];
            float * t = dt + pi * (size_t)nbmax * ks;
            dim3 g1((F.s + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, (F.wv + CHUNK_WORDS - 1) / CHUNK_WORDS);
            dim3 g2((F.out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, (F.wu + CHUNK_WORDS - 1) / CHUNK_WORDS);
            quantize_q8<<<dim3((F.wv + 7) / 8, nb), 256>>>(dx, kin, F.wv, p.dv2, dq, dd, dqs);
            switch (nb) {
                case 1: gemv_bits_dp4a<1><<<g1, WARPS * 32>>>(p.dV, F.s, F.wv, dq, kin, dd, dqs, p.dl, t, ks); break;
                case 4: gemv_bits_dp4a<4><<<g1, WARPS * 32>>>(p.dV, F.s, F.wv, dq, kin, dd, dqs, p.dl, t, ks); break;
                case 8: gemv_bits_dp4a<8><<<g1, WARPS * 32>>>(p.dV, F.s, F.wv, dq, kin, dd, dqs, p.dl, t, ks); break;
                default: fprintf(stderr, "batch %d not built\n", nb); exit(2);
            }
            quantize_q8<<<dim3((F.wu + 7) / 8, nb), 256>>>(t, ks, F.wu, nullptr, dq, dd, dqs);
            switch (nb) {
                case 1: gemv_bits_dp4a<1><<<g2, WARPS * 32>>>(p.dU, F.out, F.wu, dq, ks, dd, dqs, p.du1, dy, F.out); break;
                case 4: gemv_bits_dp4a<4><<<g2, WARPS * 32>>>(p.dU, F.out, F.wu, dq, ks, dd, dqs, p.du1, dy, F.out); break;
                case 8: gemv_bits_dp4a<8><<<g2, WARPS * 32>>>(p.dU, F.out, F.wu, dq, ks, dd, dqs, p.du1, dy, F.out); break;
            }
        }
        CK(cudaGetLastError());
    };

    size_t packed_bytes = 0, scale_bytes_fp16 = 0;
    for (auto & p : F.pairs) {
        packed_bytes += (p.U.size() + p.V.size()) * 4;
        scale_bytes_fp16 += (F.out + F.s + F.in) * 2;
    }
    for (int nb : batches) {
        double us = time_us([&] { run_f32(nb); }, iters);
        run_f32(nb);
        CK(cudaDeviceSynchronize());
        const double err = check_y(nb);
        emit("littlebit-bits-f32", nb, us, factor_bytes, err);
        if (check && !(err < 1e-3)) { fprintf(stderr, "f32 kernel disagrees with the reference (%.3e): bug\n", err); return 1; }
    }
    for (int nb : batches) {
        double us = time_us([&] { run_dp4a(nb); }, iters);
        run_dp4a(nb);
        CK(cudaDeviceSynchronize());
        emit("littlebit-bits-dp4a", nb, us, factor_bytes, check_y(nb));
    }
    fprintf(stderr, "packed bits %.2f MB + scales %.3f MB at fp16 (stored here as fp32: %.3f MB)\n",
            packed_bytes / 1e6, scale_bytes_fp16 / 1e6, (factor_bytes - packed_bytes) / 1e6);

    // ---- reference points with cuBLAS
    cublasHandle_t h;
    CB(cublasCreate(&h));
    const float one = 1.0f, zero = 0.0f;
    {
        // folded: W_in = diag(l) sign(V) diag(v2) (s x in), W_out = diag(u1) sign(U) (out x s), fp32, pairs stacked
        const int S = F.s * (int)F.pairs.size();
        float *win, *wout, *tt, *xb, *yb;
        CK(cudaMalloc(&win, (size_t)S * F.in * 4));
        CK(cudaMalloc(&wout, (size_t)F.out * S * 4));
        std::vector<float> ones(std::max(F.s, F.out), 1.0f);
        float * dones;
        CK(cudaMalloc(&dones, ones.size() * 4));
        CK(cudaMemcpy(dones, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice));
        // Build stacked matrices pair by pair into temporary row-major buffers.
        for (size_t pi = 0; pi < F.pairs.size(); ++pi) {
            auto & p = F.pairs[pi];
            fold_rows<<<1024, 256>>>(p.dV, F.s, F.wv, F.in, p.dl, p.dv2, win + pi * (size_t)F.s * F.in);
        }
        float * wtmp;  // out x s per pair, then interleave into out x S
        CK(cudaMalloc(&wtmp, (size_t)F.out * F.s * 4));
        for (size_t pi = 0; pi < F.pairs.size(); ++pi) {
            auto & p = F.pairs[pi];
            fold_rows<<<1024, 256>>>(p.dU, F.out, F.wu, F.s, p.du1, dones, wtmp);
            CK(cudaMemcpy2D(wout + pi * F.s, (size_t)S * 4, wtmp, (size_t)F.s * 4, (size_t)F.s * 4, F.out,
                            cudaMemcpyDeviceToDevice));
        }
        CK(cudaFree(wtmp));
        CK(cudaDeviceSynchronize());
        const int nbig = big_batches.empty() ? 0 : *std::max_element(big_batches.begin(), big_batches.end());
        const int nalloc = std::max(nbmax, nbig);
        CK(cudaMalloc(&xb, (size_t)nalloc * F.in * 4));
        CK(cudaMalloc(&tt, (size_t)nalloc * S * 4));
        CK(cudaMalloc(&yb, (size_t)nalloc * F.out * 4));
        fill_random<<<1024, 256>>>(xb, (size_t)nalloc * F.in, 11);
        // Row-major A (m x k) is column-major A^T: y^T(nb x out) via C(out x nb) = W(out x k) * X(k x nb).
        auto folded = [&](int nb, const float * x) {
            CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, S, nb, F.in, &one, win, F.in, x, F.in, &zero, tt, S));
            CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, F.out, nb, S, &one, wout, S, tt, S, &zero, yb, F.out));
        };
        const size_t folded_bytes = ((size_t)S * F.in + (size_t)F.out * S) * 4;
        // the same activations as the bit kernels, without the padding
        CK(cudaMemcpy2D(xb, (size_t)F.in * 4, dx, (size_t)kin * 4, (size_t)F.in * 4, nbmax, cudaMemcpyDeviceToDevice));
        for (int nb : batches) {
            const double us = time_us([&] { folded(nb, xb); }, iters);
            double err = NAN;
            if (check) {
                folded(nb, xb);
                std::vector<float> hy((size_t)nb * F.out);
                CK(cudaMemcpy(hy.data(), yb, hy.size() * 4, cudaMemcpyDeviceToHost));
                std::vector<double> r(yref.begin(), yref.begin() + (size_t)nb * F.out);
                err = rel_err(hy, r);
            }
            emit("folded-fp32-cublas", nb, us, folded_bytes, err);
        }
        for (int nb : big_batches) emit("folded-fp32-cublas", nb, time_us([&] { folded(nb, xb); }, std::max(10, iters / 10)), folded_bytes, NAN);
        CK(cudaFree(win)); CK(cudaFree(wout)); CK(cudaFree(dones));

        if (dense) {
            float * w;
            const size_t wbytes = (size_t)F.out * F.in * 4;
            size_t fr, tot;
            CK(cudaMemGetInfo(&fr, &tot));
            if (wbytes + (64u << 20) < fr) {
                CK(cudaMalloc(&w, wbytes));
                fill_random<<<1024, 256>>>(w, (size_t)F.out * F.in, 3);
                auto dn = [&](int nb) {
                    CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, F.out, nb, F.in, &one, w, F.in, xb, F.in, &zero, yb, F.out));
                };
                for (int nb : batches) emit("dense-fp32-cublas", nb, time_us([&] { dn(nb); }, iters), wbytes, NAN);
                for (int nb : big_batches) emit("dense-fp32-cublas", nb, time_us([&] { dn(nb); }, std::max(10, iters / 10)), wbytes, NAN);
                CK(cudaFree(w));
            } else {
                fprintf(stderr, "skipping dense fp32 baseline: %.0f MB doesn't fit\n", wbytes / 1e6);
            }
        }
        CK(cudaFree(xb)); CK(cudaFree(tt)); CK(cudaFree(yb));
    }
    CB(cublasDestroy(h));
    return 0;
}
