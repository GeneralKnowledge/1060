// SPDX-License-Identifier: GPL-3.0-or-later (written from Stockfish 18; see LICENSING.md)
// nnue_kernels.cu - batched NNUE evaluation for the no-CUDA Pascal path (nvp.h from
// experiments/llmasm/pascal, the Bonsai engine's driver layer). Build with that directory's
// build_cubin.py (NVRTC from pip, no CUDA toolkit):
//   ARCH=sm_61 python3 $LLMASM/pascal/build_cubin.py nnue_kernels.cu -default-device -std=c++17 -I.
//
// k_nnue_eval   one 128-thread CTA per position (grid = batch)
// k_nnue_eval_pk the same with packed feature-transformer rows (i16/i8/i4/t2 segments, nnue_body.h)
// k_empty       dispatch-overhead probe (does nothing)
// k_read        bandwidth probe: each thread sums uint4 loads, grid-stride; one word per CTA out
#include "nnue_body.h"

extern "C" __global__ void __launch_bounds__(NNUE_THREADS)
k_nnue_eval(const short *ft, const short *ftb, const int *psqt, const signed char *w0, const int *b0,
            const signed char *w1, const int *b1, const signed char *w2, const int *b2,
            const int *in, int *out, int n_pos) {
    __shared__ nnue_shared s;
    const int b = blockIdx.x, tid = threadIdx.x;
    if (b >= n_pos) return;
    nnue_net n = {ft, ftb, psqt, w0, b0, w1, b1, w2, b2};
    const int *rec = in + b * NNUE_REC;
    nnue_p1(&n, &s, rec, tid); __syncthreads();
    nnue_p2(&s, tid); __syncthreads();
    nnue_p3(&n, &s, tid); __syncthreads();
    nnue_p4(&n, &s, tid); __syncthreads();
    nnue_p5(&n, &s, tid); __syncthreads();
    nnue_p6(&n, &s, out + b * 2, tid);
}

// k_nnue_eval_pk: same, with the feature transformer (and optionally PSQT) read from packed rows
extern "C" __global__ void __launch_bounds__(NNUE_THREADS)
k_nnue_eval_pk(const nnue_ptab *ftp, const nnue_ptab *psp, const short *ftb, const int *psqt,
               const signed char *w0, const int *b0, const signed char *w1, const int *b1,
               const signed char *w2, const int *b2, const int *in, int *out, int n_pos) {
    __shared__ nnue_shared s;
    const int b = blockIdx.x, tid = threadIdx.x;
    if (b >= n_pos) return;
    nnue_net n = {0, ftb, psqt, w0, b0, w1, b1, w2, b2};
    const int *rec = in + b * NNUE_REC;
    nnue_p1_packed(&n, ftp, psp, &s, rec, tid); __syncthreads();
    nnue_p2(&s, tid); __syncthreads();
    nnue_p3(&n, &s, tid); __syncthreads();
    nnue_p4(&n, &s, tid); __syncthreads();
    nnue_p5(&n, &s, tid); __syncthreads();
    nnue_p6(&n, &s, out + b * 2, tid);
}

extern "C" __global__ void k_empty(int *sink) {
    if (sink && threadIdx.x == 1024) sink[0] = 1;   // never true; keeps the parameter
}

extern "C" __global__ void __launch_bounds__(256)
k_read(const uint4 *src, unsigned long long n16, unsigned int *out) {
    __shared__ unsigned int red[256];
    unsigned int acc = 0;
    for (unsigned long long i = blockIdx.x * 256ull + threadIdx.x; i < n16; i += gridDim.x * 256ull) {
        uint4 v = __ldg(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] ^= red[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = red[0];
}
