// q4_requant.h - host side of the MTP layer's 4-bit path (bonsai_serve BONSAI_MTP_Q4, tune_kernels.cuh section 7).
// Needs h2f (fp16 -> float) and u8/u32 from the includer.
#pragma once
#include <math.h>
#include <string.h>
static uint16_t f2h(float f) {   // round to nearest even
    u32 x; memcpy(&x, &f, 4);
    u32 s = (x >> 16) & 0x8000, m = x & 0x7fffff; int e = (int)((x >> 23) & 255) - 127 + 15;
    if (e >= 31) return (uint16_t)(s | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000; int sh = 14 - e; u32 h = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return (uint16_t)(s | h);
    }
    u32 h = ((u32)e << 10) | (m >> 13), rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return (uint16_t)(s | h);
}
// one Q8_0 block (fp16 d + 32 int8) -> Q4_0 (llama.cpp quantize_row_q4_0 rule) in the section-7 nibble layout
static void q8_block_to_q4(const u8 *blk, u8 *out16, uint16_t *d4) {
    float d8 = h2f(*(const uint16_t *)blk), w[32], amax = 0, mx = 0;
    for (int i = 0; i < 32; i++) { w[i] = d8 * (float)(int8_t)blk[2 + i]; if (fabsf(w[i]) > amax) { amax = fabsf(w[i]); mx = w[i]; } }
    float d = mx / -8, id = d ? 1.0f / d : 0.0f;
    u8 q[32];
    for (int i = 0; i < 32; i++) { int v = (int)(int8_t)(w[i] * id + 8.5f); q[i] = (u8)(v > 15 ? 15 : v < 0 ? 0 : v); }
    for (int k = 0; k < 4; k++) for (int j = 0; j < 4; j++) out16[4 * k + j] = (u8)(q[4 * k + j] | (q[16 + 4 * k + j] << 4));
    *d4 = f2h(d);
}
