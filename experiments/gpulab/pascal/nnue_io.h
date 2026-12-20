// nnue_io.h - read the files written by export_nnue.py (host side, CPU emulation and GPU host).
//   weights.gnue: "GNUE" u32 version=1, u32 L1, u32 F, u32 stacks, then the arrays in nnue_net
//                 order, each preceded by a u64 byte count and padded to 256 bytes.
//   inputs.bin / expected.bin: u32 count, u32 ints per record, then count x record int32.
#ifndef NNUE_IO_H
#define NNUE_IO_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t l1, nf, stacks;
    short *ft, *ftb; int *psqt; signed char *w0; int *b0; signed char *w1; int *b1; signed char *w2; int *b2;
    unsigned char *blob; uint64_t blob_size;   // whole file, arrays point into it (256-byte aligned offsets)
    uint64_t off[9], len[9];                   // array offsets/lengths within blob
} gnue_t;

static void io_die(const char *m, const char *p) { fprintf(stderr, "nnue_io: %s %s\n", m, p); exit(2); }

static void gnue_load(gnue_t *g, const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) io_die("open", path);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    g->blob = aligned_alloc(256, (n + 255) & ~255l); g->blob_size = n;
    if (!g->blob || fread(g->blob, 1, n, f) != (size_t)n) io_die("read", path);
    fclose(f);
    uint32_t *h = (uint32_t *)g->blob;
    if (memcmp(h, "GNUE", 4) || h[1] != 1) io_die("bad magic/version", path);
    g->l1 = h[2]; g->nf = h[3]; g->stacks = h[4];
    if (g->l1 != 128 || g->stacks != 8) io_die("kernel supports L1 128 and 8 stacks only", path);
    uint64_t o = 256;
    void **dst[9] = {(void **)&g->ft, (void **)&g->ftb, (void **)&g->psqt, (void **)&g->w0, (void **)&g->b0,
                     (void **)&g->w1, (void **)&g->b1, (void **)&g->w2, (void **)&g->b2};
    for (int i = 0; i < 9; i++) {
        uint64_t len; memcpy(&len, g->blob + o, 8); o += 256;
        if (o + len > (uint64_t)n) io_die("truncated", path);
        g->off[i] = o; g->len[i] = len; *dst[i] = g->blob + o;
        o += (len + 255) & ~255ull;
    }
}

static int *read_i32(const char *path, uint32_t per, int *count) {
    FILE *f = fopen(path, "rb"); if (!f) io_die("open", path);
    uint32_t hdr[2];
    if (fread(hdr, 4, 2, f) != 2 || hdr[1] != per) io_die("bad header", path);
    int *d = malloc((size_t)hdr[0] * per * 4 + 16);
    if (fread(d, 4, (size_t)hdr[0] * per, f) != (size_t)hdr[0] * per) io_die("truncated", path);
    fclose(f);
    *count = (int)hdr[0];
    return d;
}
// GPK1 packed row tables (pascal/gpk.py). The blob is loaded as is; gpk_tables() fills nnue_ptab
// descriptors whose addresses are `base` + section offsets (base = host copy for the emulation, the
// blob's GPU address for the kernel). Needs nnue_body.h first.
typedef struct { unsigned char *blob; uint64_t size; int ntab; } gpk_t;

static void gpk_load(gpk_t *g, const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) io_die("open", path);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    g->blob = aligned_alloc(256, (n + 255) & ~255l); g->size = n;
    if (!g->blob || fread(g->blob, 1, n, f) != (size_t)n) io_die("read", path);
    fclose(f);
    if (n < 1024 || memcmp(g->blob, "GPK1", 4)) io_die("bad magic", path);
    uint64_t *h = (uint64_t *)g->blob;
    g->ntab = (int)h[1];
    if (g->ntab < 1 || g->ntab > 2) io_die("table count", path);
}

static void gpk_tables(const gpk_t *g, uint64_t base, nnue_ptab *t, int expect_rows) {
    const uint64_t *h = (const uint64_t *)g->blob;
    for (int k = 0; k < g->ntab; k++) {
        const uint64_t *d = h + 2 + 40 * k;
        memset(&t[k], 0, sizeof t[k]);
        if ((int)d[0] != expect_rows || d[2] < 1 || d[2] > NNUE_MAXSEG) io_die("table shape", "gpk");
        if (d[1] != (k == 0 ? NNUE_L1 : NNUE_STACKS)) io_die("table cols", "gpk");
        t[k].row_seg = base + d[3]; t[k].row_slot = base + d[4];
        t[k].nseg = (int)d[2]; t[k].cols = (int)d[1];
        for (int s = 0; s < t[k].nseg; s++) {
            const uint64_t *e = d + 5 + 8 * s;
            if (e[0] > 3 || e[5] >= g->size || e[6] >= g->size) io_die("segment", "gpk");
            t[k].seg[s].fmt = (int)e[0]; t[k].seg[s].stride = (int)e[1];
            t[k].seg[s].rg = (int)e[2]; t[k].seg[s].cg = (int)e[3]; t[k].seg[s].scols = (int)e[4];
            t[k].seg[s].rows = base + e[5]; t[k].seg[s].scales = e[6] ? base + e[6] : 0;
        }
    }
}
#endif
