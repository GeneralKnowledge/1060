// SPDX-License-Identifier: GPL-3.0-or-later (feature indexing written from Stockfish 18; see LICENSING.md)
// chess_mini.h - a small, self-contained legal move generator and HalfKAv2_hm featuriser for the R3
// batched self-play driver (selfplay.c). Copy-make on a 64-square mailbox; legality by "is my king
// attacked after the move". Checked by perft (tests) and by comparing features with the chess lab's
// nnuec/sf18.halfka_indices on random positions. Squares: a1 = 0 ... h8 = 63 (as Stockfish/python-chess).
// Pieces: 0 empty, 1..6 = white P N B R Q K, 9..14 = black P N B R Q K (colour bit 8).
#ifndef CHESS_MINI_H
#define CHESS_MINI_H
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

enum { CM_P = 1, CM_N, CM_B, CM_R, CM_Q, CM_K };
#define CM_BLACK 8
#define CM_TYPE(p) ((p) & 7)
#define CM_COLOR(p) ((p) >> 3)          // 0 white, 1 black

typedef struct {
    uint8_t sq[64];
    uint8_t side;        // 0 white to move, 1 black
    uint8_t castle;      // 1 K, 2 Q, 4 k, 8 q
    int8_t ep;           // en-passant target square or -1
    uint8_t ksq[2];
    uint16_t halfmove, ply;
    uint8_t npieces;
} cm_board;

typedef struct { uint8_t from, to, promo, flags; } cm_move;   // flags: 1 ep capture, 2 castle, 4 double push

static const int CM_NDIR[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
static const int CM_KDIR[8][2] = {{1,0},{1,1},{0,1},{-1,1},{-1,0},{-1,-1},{0,-1},{1,-1}};

static inline int cm_on(int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; }

static void cm_startpos(cm_board *b) {
    static const uint8_t back[8] = {CM_R, CM_N, CM_B, CM_Q, CM_K, CM_B, CM_N, CM_R};
    memset(b, 0, sizeof *b);
    for (int f = 0; f < 8; f++) {
        b->sq[f] = back[f]; b->sq[8 + f] = CM_P;
        b->sq[48 + f] = CM_P | CM_BLACK; b->sq[56 + f] = back[f] | CM_BLACK;
    }
    b->castle = 15; b->ep = -1; b->ksq[0] = 4; b->ksq[1] = 60; b->npieces = 32;
}

// is square s attacked by colour c?
static int cm_attacked(const cm_board *b, int s, int c) {
    const int f = s & 7, r = s >> 3, cb = c ? CM_BLACK : 0;
    const int pr = c ? r + 1 : r - 1;                      // pawn of colour c attacking s sits on rank pr
    for (int df = -1; df <= 1; df += 2)
        if (cm_on(f + df, pr) && b->sq[pr * 8 + f + df] == (CM_P | cb)) return 1;
    for (int i = 0; i < 8; i++) {
        int ff = f + CM_NDIR[i][0], rr = r + CM_NDIR[i][1];
        if (cm_on(ff, rr) && b->sq[rr * 8 + ff] == (CM_N | cb)) return 1;
        ff = f + CM_KDIR[i][0]; rr = r + CM_KDIR[i][1];
        if (cm_on(ff, rr) && b->sq[rr * 8 + ff] == (CM_K | cb)) return 1;
    }
    for (int i = 0; i < 8; i++) {
        const int df = CM_KDIR[i][0], dr = CM_KDIR[i][1], diag = df && dr;
        int ff = f + df, rr = r + dr;
        while (cm_on(ff, rr)) {
            const int p = b->sq[rr * 8 + ff];
            if (p) {
                if (CM_COLOR(p) == c && (CM_TYPE(p) == CM_Q || CM_TYPE(p) == (diag ? CM_B : CM_R))) return 1;
                break;
            }
            ff += df; rr += dr;
        }
    }
    return 0;
}

static void cm_make(const cm_board *b, cm_move m, cm_board *o) {
    *o = *b;
    const int p = o->sq[m.from], t = CM_TYPE(p), us = b->side;
    int captured = o->sq[m.to] != 0;
    o->sq[m.to] = m.promo ? (uint8_t)(m.promo | (us ? CM_BLACK : 0)) : (uint8_t)p;
    o->sq[m.from] = 0;
    if (m.flags & 1) { o->sq[us ? m.to + 8 : m.to - 8] = 0; captured = 1; }
    if (m.flags & 2) {
        const int rank = us ? 56 : 0;
        if ((m.to & 7) == 6) { o->sq[rank + 5] = o->sq[rank + 7]; o->sq[rank + 7] = 0; }
        else { o->sq[rank + 3] = o->sq[rank + 0]; o->sq[rank + 0] = 0; }
    }
    if (t == CM_K) { o->ksq[us] = m.to; o->castle &= us ? ~12 : ~3; }
    if (m.from == 0 || m.to == 0) o->castle &= ~2;
    if (m.from == 7 || m.to == 7) o->castle &= ~1;
    if (m.from == 56 || m.to == 56) o->castle &= ~8;
    if (m.from == 63 || m.to == 63) o->castle &= ~4;
    o->ep = (m.flags & 4) ? (int8_t)(us ? m.from - 8 : m.from + 8) : -1;
    o->halfmove = (t == CM_P || captured) ? 0 : b->halfmove + 1;
    if (captured) o->npieces--;
    o->side ^= 1; o->ply++;
}

// legal moves; returns count (<= 256)
static int cm_legal(const cm_board *b, cm_move *out) {
    cm_move ps[256]; int n = 0;
    const int us = b->side, them = us ^ 1;
    #define CM_ADD(F, T, PR, FL) do { ps[n].from = (uint8_t)(F); ps[n].to = (uint8_t)(T); ps[n].promo = (uint8_t)(PR); ps[n].flags = (uint8_t)(FL); n++; } while (0)
    for (int s = 0; s < 64; s++) {
        const int p = b->sq[s];
        if (!p || CM_COLOR(p) != us) continue;
        const int f = s & 7, r = s >> 3, t = CM_TYPE(p);
        if (t == CM_P) {
            const int dr = us ? -1 : 1, start = us ? 6 : 1, last = us ? 0 : 7;
            const int r1 = r + dr;
            if (cm_on(f, r1) && !b->sq[r1 * 8 + f]) {
                if (r1 == last) for (int pr = CM_Q; pr >= CM_N; pr--) CM_ADD(s, r1 * 8 + f, pr, 0);
                else {
                    CM_ADD(s, r1 * 8 + f, 0, 0);
                    if (r == start && !b->sq[(r + 2 * dr) * 8 + f]) CM_ADD(s, (r + 2 * dr) * 8 + f, 0, 4);
                }
            }
            for (int df = -1; df <= 1; df += 2) {
                if (!cm_on(f + df, r1)) continue;
                const int to = r1 * 8 + f + df, q = b->sq[to];
                if (q && CM_COLOR(q) == them) {
                    if (r1 == last) for (int pr = CM_Q; pr >= CM_N; pr--) CM_ADD(s, to, pr, 0);
                    else CM_ADD(s, to, 0, 0);
                } else if (to == b->ep) CM_ADD(s, to, 0, 1);
            }
        } else if (t == CM_N || t == CM_K) {
            const int (*d)[2] = t == CM_N ? CM_NDIR : CM_KDIR;
            for (int i = 0; i < 8; i++) {
                const int ff = f + d[i][0], rr = r + d[i][1];
                if (!cm_on(ff, rr)) continue;
                const int q = b->sq[rr * 8 + ff];
                if (!q || CM_COLOR(q) == them) CM_ADD(s, rr * 8 + ff, 0, 0);
            }
            if (t == CM_K && s == (us ? 60 : 4) && !cm_attacked(b, s, them)) {
                const int base = us ? 56 : 0, rk = us ? (CM_R | CM_BLACK) : CM_R;
                if ((b->castle & (us ? 4 : 1)) && b->sq[base + 7] == rk && !b->sq[base + 5] && !b->sq[base + 6] &&
                    !cm_attacked(b, base + 5, them) && !cm_attacked(b, base + 6, them)) CM_ADD(s, base + 6, 0, 2);
                if ((b->castle & (us ? 8 : 2)) && b->sq[base] == rk && !b->sq[base + 1] && !b->sq[base + 2] &&
                    !b->sq[base + 3] && !cm_attacked(b, base + 3, them) && !cm_attacked(b, base + 2, them))
                    CM_ADD(s, base + 2, 0, 2);
            }
        } else {
            for (int i = 0; i < 8; i++) {
                const int df = CM_KDIR[i][0], dr = CM_KDIR[i][1], diag = df && dr;
                if ((t == CM_B && !diag) || (t == CM_R && diag)) continue;
                int ff = f + df, rr = r + dr;
                while (cm_on(ff, rr)) {
                    const int q = b->sq[rr * 8 + ff];
                    if (q && CM_COLOR(q) == us) break;
                    CM_ADD(s, rr * 8 + ff, 0, 0);
                    if (q) break;
                    ff += df; rr += dr;
                }
            }
        }
    }
    #undef CM_ADD
    int k = 0;
    for (int i = 0; i < n; i++) {
        cm_board o; cm_make(b, ps[i], &o);
        if (!cm_attacked(&o, o.ksq[us], them)) out[k++] = ps[i];
    }
    return k;
}

static uint64_t cm_perft(const cm_board *b, int d) {
    cm_move m[256]; const int n = cm_legal(b, m);
    if (d == 1) return (uint64_t)n;
    uint64_t t = 0;
    for (int i = 0; i < n; i++) { cm_board o; cm_make(b, m[i], &o); t += cm_perft(&o, d - 1); }
    return t;
}

static int cm_from_fen(cm_board *b, const char *fen) {
    memset(b, 0, sizeof *b); b->ep = -1;
    int s = 56; const char *c = fen;
    static const char *pcs = " PNBRQK  pnbrqk";
    for (; *c && *c != ' '; c++) {
        if (*c == '/') { s -= 16; continue; }
        if (*c >= '1' && *c <= '8') { s += *c - '0'; continue; }
        const char *q = strchr(pcs, *c); if (!q || q == pcs) return -1;
        const int p = (int)(q - pcs);
        b->sq[s] = (uint8_t)p; if (CM_TYPE(p) == CM_K) b->ksq[CM_COLOR(p)] = (uint8_t)s;
        b->npieces++; s++;
    }
    if (*c) c++;
    b->side = *c == 'b'; while (*c && *c != ' ') c++; if (*c) c++;
    for (; *c && *c != ' '; c++) b->castle |= *c == 'K' ? 1 : *c == 'Q' ? 2 : *c == 'k' ? 4 : *c == 'q' ? 8 : 0;
    if (*c) c++;
    if (*c && *c != '-') { b->ep = (int8_t)((c[0] - 'a') + 8 * (c[1] - '1')); }
    return 0;
}

// HalfKAv2_hm features (Stockfish 18 src/nnue/features/half_ka_v2_hm.cpp, as nnuec/sf18.halfka_indices):
// rec[0..31] white perspective, rec[32..63] black (-1 = none), rec[64] stm (1 = white), rec[65] bucket
static const int CM_KB[64] = {28, 29, 30, 31, 31, 30, 29, 28, 24, 25, 26, 27, 27, 26, 25, 24,
                              20, 21, 22, 23, 23, 22, 21, 20, 16, 17, 18, 19, 19, 18, 17, 16,
                              12, 13, 14, 15, 15, 14, 13, 12, 8, 9, 10, 11, 11, 10, 9, 8,
                              4, 5, 6, 7, 7, 6, 5, 4, 0, 1, 2, 3, 3, 2, 1, 0};
static void cm_features(const cm_board *b, int *rec) {
    for (int p = 0; p < 2; p++) {
        const int flip = p ? 56 : 0, ksq = b->ksq[p], orient = (ksq & 7) < 4 ? 7 : 0;
        const int kb = CM_KB[ksq ^ flip] * 704;
        int k = 0;
        for (int s = 0; s < 64; s++) {
            const int pc = b->sq[s];
            if (!pc) continue;
            const int base = CM_TYPE(pc) == CM_K ? 640 : (2 * (CM_TYPE(pc) - 1) + (CM_COLOR(pc) != p)) * 64;
            if (k < 32) rec[32 * p + k++] = (s ^ orient ^ flip) + base + kb;
        }
        for (; k < 32; k++) rec[32 * p + k] = -1;
    }
    rec[64] = b->side == 0;
    rec[65] = (b->npieces - 1) / 4;
}
#endif
