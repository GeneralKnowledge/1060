// SPDX-License-Identifier: GPL-3.0-or-later (written from Stockfish 18; see LICENSING.md)
// nnue_body.h - one NNUE evaluation (Stockfish 18 small-net layout, L1 = 128) as a sequence of
// barrier-separated phases. The GPU kernel (nnue_kernels.cu) runs one 128-thread CTA per position
// and puts __syncthreads() between the phases; the CPU emulation (nnue_emu.c) runs each phase for
// tid = 0..127 in turn. Same source, so the emulation checks the kernel's arithmetic without a GPU.
//
// Integer arithmetic only, matching Stockfish's integer path (and the chess lab's
// SmallNet.forward_int). No local arrays: per-thread local frames fault on the no-CUDA Pascal path
// (PORTING_NOTES.md pain point 14), so all scratch lives in the shared struct.
//
// Position record (int32 x 66): white-perspective features [32], black [32] (-1 = none), stm (1 =
// white), bucket. Output (int32 x 2): psqt / 16, positional / 16 (both truncated, as Stockfish).
#ifndef NNUE_BODY_H
#define NNUE_BODY_H

#ifdef NNUE_HOST
#define NNUE_DEV static inline
#else
#define NNUE_DEV __device__ __forceinline__
#endif

#define NNUE_L1 128
#define NNUE_H (NNUE_L1 / 2)
#define NNUE_THREADS 128
#define NNUE_MAXF 32
#define NNUE_REC 66
#define NNUE_STACKS 8

typedef struct {
    const short *ft;          // [F][L1]
    const short *ftb;         // [L1]
    const int *psqt;          // [F][8]
    const signed char *w0;    // [8][16][L1]
    const int *b0;            // [8][16]
    const signed char *w1;    // [8][32][32]
    const int *b1;            // [8][32]
    const signed char *w2;    // [8][32]
    const int *b2;            // [8]
} nnue_net;

typedef struct {
    int us[NNUE_L1], them[NNUE_L1];
    int x[NNUE_L1];
    int part[NNUE_THREADS];
    int o[16];
    int h[32];
    int h1[32];
    int psq, bucket;
} nnue_shared;

NNUE_DEV int nnue_clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// phase 1: feature transformer (both perspectives) + PSQT
NNUE_DEV void nnue_p1(const nnue_net *n, nnue_shared *s, const int *rec, int tid) {
    const int stm = rec[64], bk = rec[65];
    for (int j = tid; j < NNUE_L1; j += NNUE_THREADS) {
        int aw = 2 * n->ftb[j], ab = aw;
        for (int k = 0; k < NNUE_MAXF; k++) {
            int fw = rec[k], fb = rec[NNUE_MAXF + k];
            if (fw >= 0) aw += 2 * n->ft[fw * NNUE_L1 + j];
            if (fb >= 0) ab += 2 * n->ft[fb * NNUE_L1 + j];
        }
        s->us[j] = stm ? aw : ab;
        s->them[j] = stm ? ab : aw;
    }
    if (tid == 0) {
        int pw = 0, pb = 0;
        for (int k = 0; k < NNUE_MAXF; k++) {
            int fw = rec[k], fb = rec[NNUE_MAXF + k];
            if (fw >= 0) pw += n->psqt[fw * NNUE_STACKS + bk];
            if (fb >= 0) pb += n->psqt[fb * NNUE_STACKS + bk];
        }
        int pus = stm ? pw : pb, pthem = stm ? pb : pw;
        s->psq = (pus - pthem) / 2;          // C division truncates, as Stockfish
        s->bucket = bk;
    }
}

// phase 2: pairwise clipped product -> x[0..127] in 0..126
NNUE_DEV void nnue_p2(nnue_shared *s, int tid) {
    for (int j = tid; j < NNUE_H; j += NNUE_THREADS) {
        s->x[j] = nnue_clamp(s->us[j], 0, 254) * nnue_clamp(s->us[j + NNUE_H], 0, 254) / 512;
        s->x[NNUE_H + j] = nnue_clamp(s->them[j], 0, 254) * nnue_clamp(s->them[j + NNUE_H], 0, 254) / 512;
    }
}

// phase 3: fc0 partial sums, 8 threads per output (16 outputs x 16 inputs each)
NNUE_DEV void nnue_p3(const nnue_net *n, nnue_shared *s, int tid) {
    const int out = tid >> 3, part = tid & 7, bk = s->bucket;
    const signed char *w = n->w0 + (bk * 16 + out) * NNUE_L1 + part * 16;
    const int *x = s->x + part * 16;
    int acc = 0;
    for (int i = 0; i < 16; i++) acc += w[i] * x[i];
    s->part[tid] = acc;
}

// phase 4: fc0 outputs, squared and clipped ReLU -> h[32]
NNUE_DEV void nnue_p4(const nnue_net *n, nnue_shared *s, int tid) {
    if (tid < 16) {
        int o = n->b0[s->bucket * 16 + tid];
        for (int p = 0; p < 8; p++) o += s->part[tid * 8 + p];
        s->o[tid] = o;
        if (tid < 15) {
            long long q = ((long long)o * o) >> 19;
            s->h[tid] = q > 127 ? 127 : (int)q;
            s->h[15 + tid] = nnue_clamp(o >> 6, 0, 127);   // arithmetic shift = floor division
        } else {
            s->h[30] = 0; s->h[31] = 0;
        }
    }
}

// phase 5: fc1 -> h1[32]
NNUE_DEV void nnue_p5(const nnue_net *n, nnue_shared *s, int tid) {
    if (tid < 32) {
        const int r = s->bucket * 32 + tid;
        int acc = n->b1[r];
        const signed char *w = n->w1 + r * 32;
        for (int k = 0; k < 32; k++) acc += w[k] * s->h[k];
        s->h1[tid] = nnue_clamp(acc >> 6, 0, 127);
    }
}

// phase 6: fc2 + skip connection -> output
NNUE_DEV void nnue_p6(const nnue_net *n, nnue_shared *s, int *out, int tid) {
    if (tid == 0) {
        const int bk = s->bucket;
        int acc = n->b2[bk];
        const signed char *w = n->w2 + bk * 32;
        for (int k = 0; k < 32; k++) acc += w[k] * s->h1[k];
        long long fwd = (long long)s->o[15] * (600 * 16) / (127 * 64);   // truncates
        out[0] = s->psq / 16;
        out[1] = (int)((acc + fwd) / 16);
    }
}

#endif
