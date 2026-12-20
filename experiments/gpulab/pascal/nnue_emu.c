// SPDX-License-Identifier: GPL-3.0-or-later (written from Stockfish 18; see LICENSING.md)
// nnue_emu.c - CPU emulation of k_nnue_eval: the same phases (nnue_body.h), run for tid = 0..127 in
// turn between the barriers. Checks the kernel's arithmetic against expected outputs with no GPU.
//   gcc -O2 -o nnue_emu nnue_emu.c && ./nnue_emu weights.gnue inputs.bin expected.bin
#define NNUE_HOST
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "nnue_body.h"
#include "nnue_io.h"

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s weights.gnue inputs.bin expected.bin [packed.gpk]\n", argv[0]); return 2; }
    gnue_t g; gnue_load(&g, argv[1]);
    int n_pos, n_exp; int *in = read_i32(argv[2], NNUE_REC, &n_pos); int *exp = read_i32(argv[3], 2, &n_exp);
    if (n_pos != n_exp) { fprintf(stderr, "inputs %d != expected %d\n", n_pos, n_exp); return 2; }
    nnue_net n = {g.ft, g.ftb, g.psqt, g.w0, g.b0, g.w1, g.b1, g.w2, g.b2};
    // optional 4th argument: a GPK1 file -> emulate k_nnue_eval_pk (packed ft / PSQT rows) instead
    gpk_t pk = {0}; nnue_ptab pt[2]; const int packed = argc > 4;
    if (packed) { gpk_load(&pk, argv[4]); gpk_tables(&pk, (uint64_t)(uintptr_t)pk.blob, pt, (int)g.nf); }
    static nnue_shared s;
    int out[2], bad = 0;
    for (int b = 0; b < n_pos; b++) {
        const int *rec = in + (long)b * NNUE_REC;
        memset(&s, 0x5a, sizeof s);   // garbage, as uninitialised shared memory would be
        for (int t = 0; t < NNUE_THREADS; t++) {
            if (packed) nnue_p1_packed(&n, &pt[0], pk.ntab > 1 ? &pt[1] : 0, &s, rec, t);
            else nnue_p1(&n, &s, rec, t);
        }
        for (int t = 0; t < NNUE_THREADS; t++) nnue_p2(&s, t);
        for (int t = 0; t < NNUE_THREADS; t++) nnue_p3(&n, &s, t);
        for (int t = 0; t < NNUE_THREADS; t++) nnue_p4(&n, &s, t);
        for (int t = 0; t < NNUE_THREADS; t++) nnue_p5(&n, &s, t);
        for (int t = 0; t < NNUE_THREADS; t++) nnue_p6(&n, &s, out, t);
        if (out[0] != exp[2 * b] || out[1] != exp[2 * b + 1]) {
            if (bad < 5) printf("mismatch pos %d: got %d %d want %d %d\n", b, out[0], out[1], exp[2 * b], exp[2 * b + 1]);
            bad++;
        }
    }
    printf("{\"emulation\": \"%s phases on CPU\", \"positions\": %d, \"mismatches\": %d}\n",
           packed ? "k_nnue_eval_pk" : "k_nnue_eval", n_pos, bad);
    return bad != 0;
}
