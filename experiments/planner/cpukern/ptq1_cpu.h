// ptq1_cpu.h - AVX2 PTQ1_0 x Q8_0 matrix multiply for several columns at once (prompt processing on the CPU).
// Thread "Build a 27B planner with 9B worker agents" (user decision 2026-12-08: write a CPU PTQ1_0 kernel).
//
// Why: the PrismML fork's CPU path calls ggml_vec_dot_ptq1_0_q8_0 once per (weight row, column), so every weight
// block is re-decoded from base-3 for every prompt token: prompt reading ran at 1.8 tok/s, about the same as decode.
// Here each weight row is decoded once into signed trits a = t-1 in {-1,0,1} (scratch, 128 B per block), then
// dotted with up to PTQ1C_NC columns: sum(a*y) = maddubs(1, sign(y, a)) (exact: q8_0 values are in [-127,127]).
//
// Bit-identical to the fork's AVX2 vec_dot: same element order per q8_0 sub-block (the fork's c0..c3/sh2/sh3
// decode), same int32 lane partition (lane k = bytes 4k..4k+3), same float ops in the same order
// (acc = fma(cvt(p), d_x*d_y, acc) per sub-block in block order, then hsum_float_8).
#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#ifndef PTQ1C_QK
#define PTQ1C_QK 128
typedef struct { uint8_t qs[24]; uint8_t qh[2]; uint16_t d; } ptq1c_block;   // = block_ptq1_0 (28 B)
typedef struct { uint16_t d; int8_t qs[32]; } ptq1c_q8;                      // = block_q8_0 (34 B)
#endif

static inline float ptq1c_h2f(uint16_t h) { return _cvtsh_ss(h); }

static inline __m256i ptq1c_mul_u8(__m256i x, __m256i c) {
    const __m256i lo = _mm256_and_si256(_mm256_mullo_epi16(x, c), _mm256_set1_epi16(0x00FF));
    const __m256i hi = _mm256_mullo_epi16(_mm256_and_si256(x, _mm256_set1_epi16((short) 0xFF00)), c);
    return _mm256_or_si256(lo, hi);
}
// signed trit a = t-1 in {-1,0,1}: t = (v >= 86) + (v >= 171) -> a = -(m1 + m2) - 1
static inline __m256i ptq1c_trit_s(__m256i v) {
    const __m256i vs = _mm256_xor_si256(v, _mm256_set1_epi8((char) 0x80));
    const __m256i m1 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char) (85 ^ 0x80)));
    const __m256i m2 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char) (170 ^ 0x80)));
    return _mm256_sub_epi8(_mm256_set1_epi8(-1), _mm256_add_epi8(m1, m2));
}

// decode nb blocks of one row into a[nb*4] (one __m256i per q8_0 sub-block) and the row scales d[nb]
static inline void ptq1c_decode_row(const ptq1c_block * x, int nb, __m256i * a, float * d) {
    const __m256i c0 = _mm256_setr_epi16( 1,  1,  1,  1,  1,  1,  1,  1,  3,  3,  3,  3,  3,  3,  3,  3);
    const __m256i c1 = _mm256_setr_epi16( 9,  9,  9,  9,  9,  9,  9,  9, 27, 27, 27, 27, 27, 27, 27, 27);
    const __m256i c2 = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81,  1,  1,  1,  1,  3,  3,  3,  3);
    const __m256i c3 = _mm256_setr_epi16( 9,  9,  9,  9, 27, 27, 27, 27, 81, 81, 81, 81,  1,  3,  9, 27);
    const __m256i sh2 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                         4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
    const __m256i sh3 = _mm256_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11,
                                         4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
    for (int i = 0; i < nb; i++) {
        const uint8_t * xb = (const uint8_t *) &x[i];
        const __m128i lo = _mm_loadu_si128((const __m128i *) xb);
        const __m128i hi = _mm_loadu_si128((const __m128i *) (xb + 12));
        const __m256i aa = _mm256_broadcastsi128_si256(lo);
        const __m256i ab = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1), sh2);
        const __m256i bb = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(hi), sh3);
        _mm256_store_si256(&a[4*i + 0], ptq1c_trit_s(ptq1c_mul_u8(aa, c0)));
        _mm256_store_si256(&a[4*i + 1], ptq1c_trit_s(ptq1c_mul_u8(aa, c1)));
        _mm256_store_si256(&a[4*i + 2], ptq1c_trit_s(ptq1c_mul_u8(ab, c2)));
        _mm256_store_si256(&a[4*i + 3], ptq1c_trit_s(ptq1c_mul_u8(bb, c3)));
        d[i] = ptq1c_h2f(x[i].d);
    }
}

static inline float ptq1c_hsum(const __m256 x) {        // = ggml hsum_float_8
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

static inline __m256i ptq1c_dot32(__m256i a, __m256i y) {  // 8 int32 lanes of sum(a*y), lane k = bytes 4k..4k+3
    const __m256i s16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), _mm256_sign_epi8(y, a));
    return _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
}

// One decoded row against NC (1..4) columns. y[c] = q8_0 blocks of column c (nb*4 of them), yd[c] = their scales
// as floats (nb*4). out[c] = dot.
#define PTQ1C_ROW_COLS(NC)                                                                                      \
static inline void ptq1c_row_cols##NC(const __m256i * a, const float * d, int nb, const ptq1c_q8 * const * y,   \
                                      const float * const * yd, float * out) {                                  \
    __m256 acc[NC];                                                                                             \
    for (int c = 0; c < NC; c++) acc[c] = _mm256_setzero_ps();                                                  \
    for (int i = 0; i < nb; i++) {                                                                              \
        const float dx = d[i];                                                                                  \
        for (int s = 0; s < 4; s++) {                                                                           \
            const __m256i av = _mm256_load_si256(&a[4*i + s]);                                                  \
            for (int c = 0; c < NC; c++) {                                                                      \
                const __m256i p = ptq1c_dot32(av, _mm256_loadu_si256((const __m256i *) y[c][4*i + s].qs));     \
                acc[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(dx * yd[c][4*i + s]), acc[c]);   \
            }                                                                                                   \
        }                                                                                                       \
    }                                                                                                           \
    for (int c = 0; c < NC; c++) out[c] = ptq1c_hsum(acc[c]);                                                   \
}
PTQ1C_ROW_COLS(1)
PTQ1C_ROW_COLS(2)
PTQ1C_ROW_COLS(3)
PTQ1C_ROW_COLS(4)

// Rows [r0, r1) of a PTQ1_0 matrix (row stride xs bytes, k = row length) times ncol q8_0 columns (column j at
// y + j*ys bytes). dst[j*dstride + r] (floats). Scratch: a (k/32 * 32 B, 32-byte aligned), d (k/128 floats),
// yd (ncol_tile * k/32 floats). Columns are processed in tiles of PTQ1C_CT so their q8 data stays in cache while
// a tile of PTQ1C_RT decoded rows is reused against them.
#ifndef PTQ1C_RT
#define PTQ1C_RT 4
#endif
#ifndef PTQ1C_CT
#define PTQ1C_CT 64
#endif
static inline size_t ptq1c_scratch_bytes(int64_t k) {
    return (size_t) PTQ1C_RT * (k / 32) * 32 + (size_t) PTQ1C_RT * (k / 128) * sizeof(float)
         + (size_t) PTQ1C_CT * (k / 32) * sizeof(float) + 64;
}
static void ptq1c_gemm(int64_t k, const void * x, size_t xs, int64_t r0, int64_t r1,
                       const void * y, size_t ys, int64_t ncol, float * dst, int64_t dstride, void * scratch) {
    const int nb = (int) (k / 128), nq = (int) (k / 32);
    __m256i * A = (__m256i *) (((uintptr_t) scratch + 31) & ~(uintptr_t) 31);
    float * D = (float *) (A + (size_t) PTQ1C_RT * nq);
    float * YD = D + (size_t) PTQ1C_RT * nb;
    for (int64_t c0 = 0; c0 < ncol; c0 += PTQ1C_CT) {
        const int64_t cn = ncol - c0 < PTQ1C_CT ? ncol - c0 : PTQ1C_CT;
        for (int64_t j = 0; j < cn; j++) {
            const ptq1c_q8 * yc = (const ptq1c_q8 *) ((const char *) y + (c0 + j) * ys);
            for (int q = 0; q < nq; q++) YD[j * nq + q] = ptq1c_h2f(yc[q].d);
        }
        for (int64_t rt = r0; rt < r1; rt += PTQ1C_RT) {
            const int rn = (int) (r1 - rt < PTQ1C_RT ? r1 - rt : PTQ1C_RT);
            for (int r = 0; r < rn; r++)
                ptq1c_decode_row((const ptq1c_block *) ((const char *) x + (rt + r) * xs), nb, A + (size_t) r * nq, D + r * nb);
            for (int64_t j = 0; j < cn; j += 4) {
                const int jn = (int) (cn - j < 4 ? cn - j : 4);
                const ptq1c_q8 * yc[4]; const float * ydc[4];
                for (int c = 0; c < jn; c++) {
                    yc[c] = (const ptq1c_q8 *) ((const char *) y + (c0 + j + c) * ys);
                    ydc[c] = YD + (j + c) * nq;
                }
                for (int r = 0; r < rn; r++) {
                    float o[4];
                    const __m256i * ar = A + (size_t) r * nq; const float * dr = D + r * nb;
                    switch (jn) {
                        case 4: ptq1c_row_cols4(ar, dr, nb, yc, ydc, o); break;
                        case 3: ptq1c_row_cols3(ar, dr, nb, yc, ydc, o); break;
                        case 2: ptq1c_row_cols2(ar, dr, nb, yc, ydc, o); break;
                        default: ptq1c_row_cols1(ar, dr, nb, yc, ydc, o); break;
                    }
                    for (int c = 0; c < jn; c++) dst[(c0 + j + c) * dstride + rt + r] = o[c];
                }
            }
        }
    }
}
