// ptq1_repack.h - host side of the PTQ1_0 mat-vec (ptq1_kernels.cuh): decode a 28-byte PTQ1_0
// block into its 128 trits (natural element order), and repack it so that the trit at kernel
// position P is the weight of the engine's permuted activation slot P (slot 4s+p of each 16-group
// holds element 4p+s). Same 28 bytes per block, same fp16 d; only trit positions move.
// Byte encodings come from inverting the decode itself (v *= 3; trit = v >> 8; v &= 0xff) over all
// 256 byte values, so encode(decode(b)) round-trips by construction.
#pragma once
#include <stdint.h>
#include <string.h>

#define PTQ1_TYPE 143
#define PTQ1_BLOCK_BYTES 28

static uint8_t PTQ1_ENC5[243], PTQ1_ENC4[81];
static uint8_t PTQ1_DEC5[256][5], PTQ1_DEC4[256][4];   // byte -> trits (2026-12-06: table decode, the 27B upload was repack-bound)
static int ptq1_tables_ok;

static void ptq1_dec_byte(uint8_t b, int n, uint8_t *t) {
    uint32_t v = b;
    for (int s = 0; s < n; s++) { v *= 3; t[s] = (uint8_t)(v >> 8); v &= 0xff; }
}
static int ptq1_init_tables(void) {
    if (ptq1_tables_ok) return 1;
    uint8_t seen5[243] = {0}, seen4[81] = {0}, t[5];
    for (int b = 0; b < 256; b++) {
        ptq1_dec_byte((uint8_t)b, 5, t);
        int i5 = (((t[0] * 3 + t[1]) * 3 + t[2]) * 3 + t[3]) * 3 + t[4];
        if (!seen5[i5]) { seen5[i5] = 1; PTQ1_ENC5[i5] = (uint8_t)b; }
        ptq1_dec_byte((uint8_t)b, 4, t);
        int i4 = ((t[0] * 3 + t[1]) * 3 + t[2]) * 3 + t[3];
        if (!seen4[i4]) { seen4[i4] = 1; PTQ1_ENC4[i4] = (uint8_t)b; }
    }
    for (int b = 0; b < 256; b++) { ptq1_dec_byte((uint8_t)b, 5, PTQ1_DEC5[b]); ptq1_dec_byte((uint8_t)b, 4, PTQ1_DEC4[b]); }
    for (int i = 0; i < 243; i++) if (!seen5[i]) return 0;
    for (int i = 0; i < 81; i++) if (!seen4[i]) return 0;
    ptq1_tables_ok = 1;
    return 1;
}

// tr[pos] in {0,1,2} for the 128 positions of the kernel's layout (natural order for a GGUF block)
static void ptq1_block_trits(const uint8_t *blk, uint8_t tr[128]) {   // needs ptq1_init_tables()
    for (int j = 0; j < 16; j++) { const uint8_t *t = PTQ1_DEC5[blk[j]]; for (int s = 0; s < 5; s++) tr[s * 16 + j] = t[s]; }
    for (int j = 0; j < 8; j++) { const uint8_t *t = PTQ1_DEC5[blk[16 + j]]; for (int s = 0; s < 5; s++) tr[80 + s * 8 + j] = t[s]; }
    for (int k = 0; k < 2; k++) { const uint8_t *t = PTQ1_DEC4[blk[24 + k]]; for (int s = 0; s < 4; s++) tr[120 + 2 * s + k] = t[s]; }
}
static void ptq1_block_encode(const uint8_t tr[128], uint8_t *blk) {
    for (int g = 0; g < 4; g++) for (int k = 0; k < 4; k++) {
        int i = 0; for (int s = 0; s < 5; s++) i = i * 3 + tr[s * 16 + 4 * g + k];
        blk[4 * g + k] = PTQ1_ENC5[i];
    }
    for (int g = 0; g < 2; g++) for (int k = 0; k < 4; k++) {
        int i = 0; for (int s = 0; s < 5; s++) i = i * 3 + tr[80 + s * 8 + 4 * g + k];
        blk[16 + 4 * g + k] = PTQ1_ENC5[i];
    }
    for (int k = 0; k < 2; k++) {
        int i = 0; for (int s = 0; s < 4; s++) i = i * 3 + tr[120 + 2 * s + k];
        blk[24 + k] = PTQ1_ENC4[i];
    }
}
// element of permuted slot p (within a 128-block; 16-groups are aligned)
static inline int ptq1_slot_elem(int p) { return (p & ~15) + (p & 3) * 4 + ((p & 15) >> 2); }

// GGUF block -> kernel block (call ptq1_init_tables() first)
static void ptq1_repack_block(const uint8_t *src, uint8_t *dst) {
    uint8_t tr[128], pt[128];
    ptq1_block_trits(src, tr);
    for (int p = 0; p < 128; p++) pt[p] = tr[ptq1_slot_elem(p)];
    ptq1_block_encode(pt, dst);
    dst[26] = src[26]; dst[27] = src[27];
}
