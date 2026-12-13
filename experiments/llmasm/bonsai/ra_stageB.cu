// ra_stageB.cu - Stage B launch-bound variants of k_ptq1ra3..8 (_m1/_m2/_m3 = __launch_bounds__(256, 1/2/3)) for ra_bench (PR 36 gate). Test cubin only: the engine loads bonsai_kernels.cubin.
#include "bonsai_kernels.cu"
#define RAV(NC, MODE, TAG, ...) \
extern "C" __global__ void __launch_bounds__(__VA_ARGS__) k_ptq1ra##NC##_##TAG(const uint32_t *w, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int ncol) \
{ gemv_ptq1rs<NC, 8, false, MODE>(w, xq, xf, y, rows, K, ncol); }
#define RAW(NC) RAV(NC, 0, set_m1, 256, 1) RAV(NC, 1, add_m1, 256, 1) RAV(NC, 0, set_m2, 256, 2) RAV(NC, 1, add_m2, 256, 2) RAV(NC, 0, set_m3, 256, 3) RAV(NC, 1, add_m3, 256, 3)
RAW(3) RAW(4) RAW(5) RAW(6) RAW(7) RAW(8)
