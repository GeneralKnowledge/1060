#pragma once
// Pascal (sm_6x) one-column PTQ1_0 mat-vec for the PrismML llama.cpp fork (written against d7b2896).
// Lab experiment K1 (GeneralKnowledge/1060, experiments/lowbit/k1). Disable at run time with
// GGML_CUDA_PTQ1_PASCAL=0.
//
// It reads exactly what the stock kernel reads: the 28-byte AoS block_ptq1_0 weights and the
// GGML_CUDA_Q8_1_SOA_ISUM activation column written by quantize_row_q8_1_cuda (or by the FWHT
// producer), and it uses the stock decode from vec_dot_ptq1_0_q8_1_multi. Only the launch geometry
// differs: the activation column is staged in shared memory once per CTA, and 8 warps x R rows per CTA
// use one lane per 128-weight block over the warp's R*nb consecutive blocks, so the weight loads of
// a warp are one contiguous 896-byte run. On the GTX 1060 the stock
// geometry (4 warps x 1 row) reads 50-71 GB/s at the Bonsai-2-27B shapes; this kernel 117-131 GB/s
// in the standalone bench (experiments/lowbit/k1/ptq1_bench4.cu, variant fork-dc S R=4).
// Optional fused gate + GLU (gate rows share the activation loads), same semantics as the stock path.

#include "common.cuh"
#include "unary.cuh"

#define PTQ1P_NWARPS 8
#define PTQ1P_R      4

static __device__ __forceinline__ void ptq1p_block_sumi(const uint32_t * __restrict__ wp, const int * __restrict__ yw,
                                                        int sumi[4], uint32_t & w6) {
    uint32_t w[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) w[j] = __ldg(wp + j);
    w6 = w[6];
#define PTQ1P_U(sub, m) yw[((sub) * 8 + (m)) * GGML_CUDA_PTQ1_Q8_GROUP_KB]
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t v_lo = __byte_perm(w[g], 0, 0x4140), v_hi = __byte_perm(w[g], 0, 0x4342);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3, w_hi = v_hi * 3;
            v_lo = w_lo & 0x00FF00FF; v_hi = w_hi & 0x00FF00FF;
            const int q = __byte_perm(w_lo, w_hi, 0x7531);
            const int e = t * 16 + 4 * g;
            sumi[e >> 5] = ggml_cuda_dp4a(q, PTQ1P_U(e >> 5, (e & 31) >> 2), sumi[e >> 5]);
        }
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t v_lo = __byte_perm(w[4 + g], 0, 0x4140), v_hi = __byte_perm(w[4 + g], 0, 0x4342);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3, w_hi = v_hi * 3;
            v_lo = w_lo & 0x00FF00FF; v_hi = w_hi & 0x00FF00FF;
            const int q = __byte_perm(w_lo, w_hi, 0x7531);
            const int e = 80 + t * 8 + 4 * g;
            sumi[e >> 5] = ggml_cuda_dp4a(q, PTQ1P_U(e >> 5, (e & 31) >> 2), sumi[e >> 5]);
        }
    }
    uint32_t v = (w[6] & 0xFF) | (((w[6] >> 8) & 0xFF) << 16);
#pragma unroll
    for (int t = 0; t < 4; t += 2) {
        const uint32_t w0 = v * 3; v = w0 & 0x00FF00FF;
        const uint32_t w1 = v * 3; v = w1 & 0x00FF00FF;
        const int q = __byte_perm(w0, w1, 0x7531);
        sumi[3] = ggml_cuda_dp4a(q, PTQ1P_U(3, 6 + t / 2), sumi[3]);
    }
#undef PTQ1P_U
}

static __device__ __forceinline__ float ptq1p_finish(const int * __restrict__ yw, const int sumi[4], uint32_t w6) {
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ds_bits = yw[(32 + k) * GGML_CUDA_PTQ1_Q8_GROUP_KB];
        const half2 ds = *reinterpret_cast<const half2 *>(&ds_bits);
        acc += __low2float(ds) * (float) (sumi[k] - (int) __half_as_short(__high2half(ds)));
    }
    const uint16_t dbits = (uint16_t) (w6 >> 16);
    return __half2float(*reinterpret_cast<const half *>(&dbits)) * acc;
}

template <bool has_gate>
static __global__ void __launch_bounds__(PTQ1P_NWARPS * 32)
mul_mat_vec_ptq1_0_pascal(const void * __restrict__ vx, const void * __restrict__ vgate, const void * __restrict__ vy,
                          float * __restrict__ dst, const int nrows, const int nb, const int nwords,
                          const ggml_glu_op glu_op, const float glu_limit) {
    // Stage the whole activation column (nwords 32-bit words, SOA_ISUM layout) in shared memory first:
    // on the 1060 this is the difference between 66-88 GB/s and 117-131 GB/s (bench v4).
    extern __shared__ int ptq1p_ys[];
    for (int i = threadIdx.x; i < nwords; i += blockDim.x) {
        ptq1p_ys[i] = __ldg((const int *) vy + i);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * PTQ1P_NWARPS + warp) * PTQ1P_R;
    if (row0 >= nrows) {
        return;
    }
    const uint32_t * W = (const uint32_t *) vx;
    const uint32_t * G = (const uint32_t *) vgate;
    const int * Y = ptq1p_ys;
    const size_t base = (size_t) row0 * nb;
    float acc[PTQ1P_R], accg[PTQ1P_R];
#pragma unroll
    for (int r = 0; r < PTQ1P_R; ++r) { acc[r] = 0.0f; accg[r] = 0.0f; }

    int b = lane, r = 0;  // host guarantees nb >= 32, so one wrap per step at most
    for (int i = lane; i < PTQ1P_R * nb; i += 32) {
        const int * yw = Y + (b >> 5) * GGML_CUDA_PTQ1_Q8_GROUP_WORDS + (b & 31);
        int sumi[4] = {0, 0, 0, 0};
        uint32_t w6;
        ptq1p_block_sumi(W + (base + i) * 7, yw, sumi, w6);
        const float v = ptq1p_finish(yw, sumi, w6);
        float vg = 0.0f;
        if constexpr (has_gate) {
            int sg[4] = {0, 0, 0, 0};
            uint32_t g6;
            ptq1p_block_sumi(G + (base + i) * 7, yw, sg, g6);
            vg = ptq1p_finish(yw, sg, g6);
        }
#pragma unroll
        for (int rr = 0; rr < PTQ1P_R; ++rr) {
            if (rr == r) { acc[rr] += v; accg[rr] += vg; }
        }
        b += 32;
        if (b >= nb) { b -= nb; ++r; }
    }
#pragma unroll
    for (int rr = 0; rr < PTQ1P_R; ++rr) {
        float v = warp_reduce_sum(acc[rr]);
        if constexpr (has_gate) {
            const float g = warp_reduce_sum(accg[rr]);
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:       v *= ggml_cuda_op_silu_single(g); break;
                case GGML_GLU_OP_GEGLU:        v *= ggml_cuda_op_gelu_single(g); break;
                case GGML_GLU_OP_SWIGLU_OAI:   v = ggml_cuda_op_swiglu_oai_single(g, v); break;
                case GGML_GLU_OP_SWIGLU_CLAMP: v = ggml_cuda_op_swiglu_clamp_single(g, v, glu_limit); break;
                default:                       v *= g; break;
            }
        }
        if (lane == 0) {
            dst[row0 + rr] = v;
        }
    }
}

static bool ggml_cuda_ptq1_pascal_enabled() {
    static const bool on = getenv("GGML_CUDA_PTQ1_PASCAL") == nullptr || atoi(getenv("GGML_CUDA_PTQ1_PASCAL")) != 0;
    return on;
}
