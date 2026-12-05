// test_kernels.cu - probes for the multi-CTA k_quant / k_swiglu_q failure on the 1060 (see qwen3_pascal.c unit tests)
#ifdef __CUDACC_RTC__
typedef unsigned int uint32_t; typedef signed char int8_t;
#endif

__device__ __forceinline__ float wmax(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// out[4i..4i+3] = ctaid, tid, laneid, warpid
extern "C" __global__ void t_ids(uint32_t *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t lane, warp;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(warp));
    out[4 * i] = blockIdx.x; out[4 * i + 1] = threadIdx.x; out[4 * i + 2] = lane; out[4 * i + 3] = warp;
}

// every lane stores the warp max of |in| as a float: all 32 lanes of a block must agree
extern "C" __global__ void t_wmax(const float *in, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = wmax(fabsf(in[i]));
}

// k_quant with the block max read from memory by every lane (no shuffles)
extern "C" __global__ void t_quant_mem(const float *x, int8_t *xq, float *xd, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float *b = x + (i & ~31);
    float amax = 0.f;
    for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(b[j]));
    float dq = amax / 127.f, inv = dq > 0.f ? 1.f / dq : 0.f;
    xq[i] = (int8_t)__float2int_rn(x[i] * inv);
    if ((i & 31) == 0) xd[i / 32] = dq;
}

// k_quant exactly, but the shuffle result is stored as a float too (out2) to separate shuffle vs store
extern "C" __global__ void t_quant_dbg(const float *x, int8_t *xq, float *xd, float *amax_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float amax = wmax(fabsf(v));
    amax_out[i] = amax;
    float dq = amax / 127.f, inv = dq > 0.f ? 1.f / dq : 0.f;
    xq[i] = (int8_t)__float2int_rn(v * inv);
    if ((i & 31) == 0) xd[i / 32] = dq;
}
