// Minimal read-only GGUF (v2/v3) parser over mmap. Only what the CPU engine needs.
#pragma once
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { GG_U8, GG_I8, GG_U16, GG_I16, GG_U32, GG_I32, GG_F32, GG_BOOL, GG_STR, GG_ARR, GG_U64, GG_I64, GG_F64 };

typedef struct { char name[96]; uint32_t type; int nd; uint64_t ne[4]; uint64_t off; const uint8_t *data; } GTensor;
typedef struct { char key[96]; uint32_t type; const uint8_t *val; uint32_t atype; uint64_t alen; } GKV;
typedef struct {
    const uint8_t *map; size_t size;
    int n_kv, n_t; GKV *kv; GTensor *t;
} GGUF;

static size_t gg_tsize(uint32_t vt) {
    static const size_t s[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return vt < 13 ? s[vt] : 0;
}

static const uint8_t *gg_skip(const uint8_t *p, uint32_t vt) {
    if (vt == GG_STR) { uint64_t n; memcpy(&n, p, 8); return p + 8 + n; }
    if (vt == GG_ARR) {
        uint32_t at; uint64_t n; memcpy(&at, p, 4); memcpy(&n, p + 4, 8); p += 12;
        if (at == GG_STR || at == GG_ARR) { for (uint64_t i = 0; i < n; i++) p = gg_skip(p, at); return p; }
        return p + n * gg_tsize(at);
    }
    return p + gg_tsize(vt);
}

static int gguf_open(GGUF *g, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st; fstat(fd, &st);
    g->size = st.st_size;
    g->map = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g->map == MAP_FAILED) { perror("mmap"); return -1; }
    const uint8_t *p = g->map;
    if (memcmp(p, "GGUF", 4)) { fprintf(stderr, "not GGUF\n"); return -1; }
    uint64_t nt, nkv; memcpy(&nt, p + 8, 8); memcpy(&nkv, p + 16, 8); p += 24;
    g->n_t = (int)nt; g->n_kv = (int)nkv;
    g->kv = calloc(nkv, sizeof(GKV)); g->t = calloc(nt, sizeof(GTensor));
    uint32_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl; memcpy(&kl, p, 8); p += 8;
        GKV *k = &g->kv[i];
        memcpy(k->key, p, kl < 95 ? kl : 95); p += kl;
        memcpy(&k->type, p, 4); p += 4;
        k->val = p;
        if (k->type == GG_ARR) { memcpy(&k->atype, p, 4); memcpy(&k->alen, p + 4, 8); }
        if (!strcmp(k->key, "general.alignment")) memcpy(&align, p, 4);
        p = gg_skip(p, k->type);
    }
    for (uint64_t i = 0; i < nt; i++) {
        GTensor *t = &g->t[i];
        uint64_t nl; memcpy(&nl, p, 8); p += 8;
        memcpy(t->name, p, nl < 95 ? nl : 95); p += nl;
        uint32_t nd; memcpy(&nd, p, 4); p += 4; t->nd = nd;
        for (uint32_t d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < nd; d++) { memcpy(&t->ne[d], p, 8); p += 8; }
        memcpy(&t->type, p, 4); p += 4;
        memcpy(&t->off, p, 8); p += 8;
    }
    size_t base = ((size_t)(p - g->map) + align - 1) / align * align;
    for (int i = 0; i < g->n_t; i++) g->t[i].data = g->map + base + g->t[i].off;
    return 0;
}

static const GKV *gguf_kv(const GGUF *g, const char *key) {
    for (int i = 0; i < g->n_kv; i++) if (!strcmp(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}
static double gguf_num(const GGUF *g, const char *key, double def) {
    const GKV *k = gguf_kv(g, key);
    if (!k) return def;
    switch (k->type) {
    case GG_U32: { uint32_t v; memcpy(&v, k->val, 4); return v; }
    case GG_I32: { int32_t v; memcpy(&v, k->val, 4); return v; }
    case GG_F32: { float v; memcpy(&v, k->val, 4); return v; }
    case GG_U64: { uint64_t v; memcpy(&v, k->val, 8); return (double)v; }
    case GG_BOOL: return k->val[0];
    default: return def;
    }
}
static int gguf_str(const GGUF *g, const char *key, char *out, size_t n) {
    const GKV *k = gguf_kv(g, key);
    if (!k || k->type != GG_STR) return -1;
    uint64_t l; memcpy(&l, k->val, 8);
    if (l >= n) l = n - 1;
    memcpy(out, k->val + 8, l); out[l] = 0; return 0;
}
static const GTensor *gguf_tensor(const GGUF *g, const char *name) {
    for (int i = 0; i < g->n_t; i++) if (!strcmp(g->t[i].name, name)) return &g->t[i];
    return NULL;
}
