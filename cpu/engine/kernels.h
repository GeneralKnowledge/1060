// AVX2 mat-vec / small-GEMM kernels for ternary weights (CPU track, experiment 1).
//
// Weights are stored in 8-row tiles, one tile-block per 8 rows x 128 columns:
//   Q2T (2.125 bpw): 8 x 32 B of 2-bit codes (byte j, bits 2s -> column 4j+s; same as PQ2_0), then 8 fp16 scales
//                    = 272 B.  Value = (code - 1) * scale.  Codes 0..3 (3 = +2 is allowed).
//   T1  (1.75 bpw):  32 groups g = 4*row + k (k = 32-column sub-block).  Groups 0..29 live in six 32 B vectors,
//                    base-3 packed (group 5v+p = trit p of vector v, byte m = column m of the group; TQ1_0 trit
//                    coding: trit p of byte q = ((q*3^p mod 256)*3)>>8).  Groups 30, 31 (row 7, k = 2, 3) are
//                    16 B of 2-bit codes in the Q2 plane order.  Then 8 fp16 scales.  = 224 B.  Value = (t-1)*scale.
//
// Activations are int8 with one float scale per 128 (QAct).  Per 128-block the kernel computes the exact integer
// sum  S = sum(code*x) - sum(x)  and then, per row, in block order:
//        acc = fmaf((float)S, w_scale * x_scale, acc)
// That order is fixed, so the SIMD kernels are bit-identical to the scalar reference (ref_dot_*), whatever the
// thread count, tile split or number of columns.  sum(x) is computed once per activation and shared by all rows.
#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define QB 128             // weights per scale block
#define TROWS 8            // rows per tile
#define Q2T_TB 272         // bytes per tile-block
#define T1_TB 224
#define NC_MAX 4

enum { FMT_Q2T = 1, FMT_T1 = 2 };

typedef struct __attribute__((aligned(32))) {
    int16_t xe[4][16];     // T1: xe[k][i] = q[32k+2i]
    int16_t xo[4][16];     //     xo[k][i] = q[32k+2i+1]
    int8_t xp[4][32];      // Q2 planes: xp[s][j] = q[4j+s]
    float d;               // x ~= q * d
    int32_t bsum;          // sum of q over the block
    int8_t q[QB];          // natural order
} QBlock;

static inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
static inline uint16_t f32_to_f16(float f) { return _cvtss_sh(f, 0); }

// Quantize n floats (n % 128 == 0) into n/128 blocks.  Scalar on purpose: deterministic, shared by every path.
static inline void quantize_act(const float *x, int n, QBlock *out) {
    for (int b = 0; b < n / QB; b++) {
        const float *xb = x + b * QB;
        QBlock *o = &out[b];
        float amax = 0.f;
        for (int i = 0; i < QB; i++) { float a = xb[i] < 0 ? -xb[i] : xb[i]; if (a > amax) amax = a; }
        const float d = amax / 127.f;
        const float id = d > 0.f ? 1.f / d : 0.f;
        int32_t s = 0;
        for (int i = 0; i < QB; i++) {
            float v = xb[i] * id;
            int qi = (int)(v + (v >= 0 ? 0.5f : -0.5f));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            o->q[i] = (int8_t)qi; s += qi;
        }
        o->d = d; o->bsum = s;
        for (int j = 0; j < 32; j++) for (int t = 0; t < 4; t++) o->xp[t][j] = o->q[4 * j + t];
        for (int k = 0; k < 4; k++) for (int i = 0; i < 16; i++) {
            o->xe[k][i] = o->q[32 * k + 2 * i]; o->xo[k][i] = o->q[32 * k + 2 * i + 1];
        }
    }
}

// ---- reduction: 8 vectors of 8 int32 -> one vector, lane r = sum of a[r] ----
static inline __m256i hsum8x8(const __m256i a[8]) {
    __m256i h0 = _mm256_hadd_epi32(a[0], a[1]), h1 = _mm256_hadd_epi32(a[2], a[3]);
    __m256i h2 = _mm256_hadd_epi32(a[4], a[5]), h3 = _mm256_hadd_epi32(a[6], a[7]);
    __m256i g0 = _mm256_hadd_epi32(h0, h1), g1 = _mm256_hadd_epi32(h2, h3);
    return _mm256_add_epi32(_mm256_permute2x128_si256(g0, g1, 0x20), _mm256_permute2x128_si256(g0, g1, 0x31));
}

// ---- Q2T kernel: tiles [t0,t1), NC activation columns, out[c][row] ----
static inline __attribute__((always_inline)) void mv_q2t_nc(const uint8_t *W, int nb, const QBlock *const *act, int NC,
                             float *const *out, int t0, int t1) {
    const __m256i m3 = _mm256_set1_epi8(3), one16 = _mm256_set1_epi16(1);
    for (int t = t0; t < t1; t++) {
        __m256 accf[NC_MAX];
        for (int c = 0; c < NC; c++) accf[c] = _mm256_setzero_ps();
        const uint8_t *tb = W + (size_t)t * nb * Q2T_TB;
        for (int b = 0; b < nb; b++, tb += Q2T_TB) {
            _mm_prefetch((const char *)(tb + 4 * Q2T_TB), _MM_HINT_T0);
            _mm_prefetch((const char *)(tb + 4 * Q2T_TB + 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(tb + 4 * Q2T_TB + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(tb + 4 * Q2T_TB + 192), _MM_HINT_T0);
            _mm_prefetch((const char *)(tb + 4 * Q2T_TB + 256), _MM_HINT_T0);
            const __m256 ws = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(tb + 256)));
            for (int c = 0; c < NC; c++) {
                const QBlock *x = &act[c][b];
                const __m256i x0 = _mm256_loadu_si256((const __m256i *)x->xp[0]);
                const __m256i x1 = _mm256_loadu_si256((const __m256i *)x->xp[1]);
                const __m256i x2 = _mm256_loadu_si256((const __m256i *)x->xp[2]);
                const __m256i x3 = _mm256_loadu_si256((const __m256i *)x->xp[3]);
                __m256i a[8];
                for (int r = 0; r < 8; r++) {
                    const __m256i cw = _mm256_loadu_si256((const __m256i *)(tb + 32 * r));
                    const __m256i c0 = _mm256_and_si256(cw, m3);
                    const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(cw, 2), m3);
                    const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(cw, 4), m3);
                    const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(cw, 6), m3);
                    __m256i p = _mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(c0, x0), _mm256_maddubs_epi16(c1, x1)),
                                                 _mm256_add_epi16(_mm256_maddubs_epi16(c2, x2), _mm256_maddubs_epi16(c3, x3)));
                    a[r] = _mm256_madd_epi16(p, one16);
                }
                __m256i s = _mm256_sub_epi32(hsum8x8(a), _mm256_set1_epi32(x->bsum));
                accf[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(ws, _mm256_set1_ps(x->d)), accf[c]);
            }
        }
        for (int c = 0; c < NC; c++) _mm256_storeu_ps(out[c] + (size_t)t * 8, accf[c]);
    }
}

// ---- T1 kernel ----
// For NC > 1 the trits are decoded once per tile-block and reused for every column.
static inline __attribute__((always_inline)) void mv_t1_nc(const uint8_t *W, int nb, const QBlock *const *act, int NC,
                            float *const *out, int t0, int t1) {
    const __m256i hi = _mm256_set1_epi16((short)0xFF00), three = _mm256_set1_epi16(3);
    const __m128i m3 = _mm_set1_epi8(3), one16 = _mm_set1_epi16(1);
    for (int t = t0; t < t1; t++) {
        __m256 accf[NC_MAX];
        for (int c = 0; c < NC; c++) accf[c] = _mm256_setzero_ps();
        const uint8_t *tb = W + (size_t)t * nb * T1_TB;
        for (int b = 0; b < nb; b++, tb += T1_TB) {
            _mm_prefetch((const char *)(tb + 4 * T1_TB), _MM_HINT_T0);
            _mm_prefetch((const char *)(tb + 4 * T1_TB + 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(tb + 4 * T1_TB + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(tb + 4 * T1_TB + 192), _MM_HINT_T0);
            const __m256 ws = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(tb + 208)));
            const QBlock *xb[NC_MAX];
            for (int c = 0; c < NC; c++) xb[c] = &act[c][b];
            __m256i a[8][NC_MAX];   // [row][col]
            for (int r = 0; r < 8; r++) for (int c = 0; c < NC; c++) a[r][c] = _mm256_setzero_si256();
#pragma GCC unroll 6
            for (int v = 0; v < 6; v++) {
                const __m256i raw = _mm256_loadu_si256((const __m256i *)(tb + 32 * v));
                __m256i ev = _mm256_slli_epi16(raw, 8), od = _mm256_and_si256(raw, hi);
#pragma GCC unroll 5
                for (int p = 0; p < 5; p++) {
                    if (p) { ev = _mm256_mullo_epi16(ev, three); od = _mm256_mullo_epi16(od, three); }
                    const __m256i te = _mm256_mulhi_epu16(ev, three), to = _mm256_mulhi_epu16(od, three);
                    const int g = 5 * v + p, r = g >> 2, k = g & 3;
#pragma GCC unroll 4
                    for (int c = 0; c < NC; c++) {
                        const QBlock *x = xb[c];
                        const __m256i d = _mm256_add_epi32(
                            _mm256_madd_epi16(te, _mm256_load_si256((const __m256i *)x->xe[k])),
                            _mm256_madd_epi16(to, _mm256_load_si256((const __m256i *)x->xo[k])));
                        a[r][c] = _mm256_add_epi32(a[r][c], d);
                    }
                }
            }
            const __m128i cw = _mm_loadu_si128((const __m128i *)(tb + 192));
            const __m128i c0 = _mm_and_si128(cw, m3), c1 = _mm_and_si128(_mm_srli_epi16(cw, 2), m3);
            const __m128i c2 = _mm_and_si128(_mm_srli_epi16(cw, 4), m3), c3 = _mm_and_si128(_mm_srli_epi16(cw, 6), m3);
            for (int c = 0; c < NC; c++) {
                const QBlock *x = &act[c][b];
                __m128i p = _mm_add_epi16(
                    _mm_add_epi16(_mm_maddubs_epi16(c0, _mm_loadu_si128((const __m128i *)(x->xp[0] + 16))),
                                  _mm_maddubs_epi16(c1, _mm_loadu_si128((const __m128i *)(x->xp[1] + 16)))),
                    _mm_add_epi16(_mm_maddubs_epi16(c2, _mm_loadu_si128((const __m128i *)(x->xp[2] + 16))),
                                  _mm_maddubs_epi16(c3, _mm_loadu_si128((const __m128i *)(x->xp[3] + 16)))));
                a[7][c] = _mm256_add_epi32(a[7][c], _mm256_zextsi128_si256(_mm_madd_epi16(p, one16)));
                __m256i rows[8];
                for (int r = 0; r < 8; r++) rows[r] = a[r][c];
                __m256i s = _mm256_sub_epi32(hsum8x8(rows), _mm256_set1_epi32(x->bsum));
                accf[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(ws, _mm256_set1_ps(x->d)), accf[c]);
            }
        }
        for (int c = 0; c < NC; c++) _mm256_storeu_ps(out[c] + (size_t)t * 8, accf[c]);
    }
}

// Dispatch with compile-time NC so the column loops unroll.
#define MV_DISPATCH(FN)                                                                                   \
    static inline void FN##_any(const uint8_t *W, int nb, const QBlock *const *act, int nc, float *const *out, \
                                int t0, int t1) {                                                         \
        while (nc > 0) {                                                                                  \
            int n = nc >= 4 ? 4 : nc;                                                                     \
            switch (n) {                                                                                  \
            case 4: FN##_nc(W, nb, act, 4, out, t0, t1); break;                                           \
            case 3: FN##_nc(W, nb, act, 3, out, t0, t1); break;                                           \
            case 2: FN##_nc(W, nb, act, 2, out, t0, t1); break;                                           \
            default: FN##_nc(W, nb, act, 1, out, t0, t1); break;                                          \
            }                                                                                             \
            act += n; out += n; nc -= n;                                                                  \
        }                                                                                                 \
    }
MV_DISPATCH(mv_q2t)
MV_DISPATCH(mv_t1)

// ---- tile packing from PQ2_0 rows (34 B per 128: fp16 d, 32 B codes) ----
// Rows beyond nrows are padding: code 1 (value 0), scale 0.
static inline void pack_q2t_tile(const uint8_t *pq2, size_t row_bytes, int nrows, int t, int nb, uint8_t *dst) {
    for (int b = 0; b < nb; b++) {
        uint8_t *tb = dst + (size_t)b * Q2T_TB;
        uint16_t sc[8];
        for (int r = 0; r < 8; r++) {
            int row = t * 8 + r;
            if (row < nrows) {
                const uint8_t *blk = pq2 + (size_t)row * row_bytes + (size_t)b * 34;
                memcpy(&sc[r], blk, 2); memcpy(tb + 32 * r, blk + 2, 32);
            } else { sc[r] = 0; memset(tb + 32 * r, 0x55, 32); }
        }
        memcpy(tb + 256, sc, 16);
    }
}

static inline int pq2_code(const uint8_t *codes32, int col) { return (codes32[col >> 2] >> (2 * (col & 3))) & 3; }

// returns 0 on success, -1 if a code is 3 (+2, not ternary)
static inline int pack_t1_tile(const uint8_t *pq2, size_t row_bytes, int nrows, int t, int nb, uint8_t *dst) {
    for (int b = 0; b < nb; b++) {
        uint8_t *tb = dst + (size_t)b * T1_TB;
        uint8_t tr[8][128]; uint16_t sc[8];
        for (int r = 0; r < 8; r++) {
            int row = t * 8 + r;
            if (row < nrows) {
                const uint8_t *blk = pq2 + (size_t)row * row_bytes + (size_t)b * 34;
                memcpy(&sc[r], blk, 2);
                for (int e = 0; e < 128; e++) { int c = pq2_code(blk + 2, e); if (c == 3) return -1; tr[r][e] = (uint8_t)c; }
            } else { sc[r] = 0; memset(tr[r], 1, 128); }
        }
        for (int v = 0; v < 6; v++) for (int m = 0; m < 32; m++) {
            unsigned q = 0;
            for (int p = 0; p < 5; p++) { int g = 5 * v + p; q = q * 3 + tr[g >> 2][32 * (g & 3) + m]; }
            tb[32 * v + m] = (uint8_t)((q * 256 + 242) / 243);
        }
        for (int i = 0; i < 16; i++) {
            uint8_t by = 0;
            for (int s = 0; s < 4; s++) by |= (uint8_t)(tr[7][64 + 4 * i + s] << (2 * s));
            tb[192 + i] = by;
        }
        memcpy(tb + 208, sc, 16);
    }
    return 0;
}

// ---- scalar reference straight from PQ2_0 rows (defines the exact result) ----
static inline float ref_dot_pq2(const uint8_t *row, int nb, const QBlock *x) {
    float acc = 0.f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 34;
        uint16_t h; memcpy(&h, blk, 2);
        int32_t s = 0;
        for (int e = 0; e < 128; e++) s += pq2_code(blk + 2, e) * x[b].q[e];
        s -= x[b].bsum;
        acc = __builtin_fmaf((float)s, f16_to_f32(h) * x[b].d, acc);
    }
    return acc;
}
