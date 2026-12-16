// gguf_min.h - small bounds-checked GGUF reader for the no-CUDA engines (include after nvp.h).
// Every read is checked against the mapped file; metadata/array counts, tensor dimensions and the
// tensor data ranges are validated before anything uses them, so a truncated or hostile file stops
// with a message instead of reading out of bounds.
#ifndef GGUF_MIN_H
#define GGUF_MIN_H
#include <sys/mman.h>
#include <sys/stat.h>

typedef struct { char name[96]; u32 type; u64 ne[4]; u32 nd; u64 off, bytes; } gt_t;
typedef struct { char key[128]; u32 type; u64 at; } kv_t;   // at = file offset of the value
#define GGUF_MAX_TENSORS 4096
#define GGUF_MAX_KV 1024
static u8 *G; static u64 G_size, G_data; static gt_t GT[GGUF_MAX_TENSORS]; static int GN;
static kv_t KV_[GGUF_MAX_KV]; static int KVN;
static const int GGUF_TSZ[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

static void g_need(u64 p, u64 n, const char *what) { if (p > G_size || n > G_size - p) DIE("GGUF truncated or corrupt reading %s at %llu", what, (unsigned long long)p); }
static u64 rd_u64(u64 *p) { g_need(*p, 8, "u64"); u64 v; memcpy(&v, G + *p, 8); *p += 8; return v; }
static u32 rd_u32(u64 *p) { g_need(*p, 4, "u32"); u32 v; memcpy(&v, G + *p, 4); *p += 4; return v; }
static void skip_val(u64 *p, u32 t, int depth) {
    if (t > 12) DIE("GGUF: bad value type %u", t);
    if (t == 8) { u64 n = rd_u64(p); g_need(*p, n, "string"); *p += n; }
    else if (t == 9) {
        if (depth > 2) DIE("GGUF: nested arrays too deep");
        u32 et = rd_u32(p); u64 n = rd_u64(p);
        if (et > 12) DIE("GGUF: bad array type %u", et);
        if (et != 8 && et != 9) { if (n > G_size / GGUF_TSZ[et]) DIE("GGUF: array of %llu too long", (unsigned long long)n); g_need(*p, n * GGUF_TSZ[et], "array"); *p += n * GGUF_TSZ[et]; }
        else { if (n > G_size / 8) DIE("GGUF: array of %llu too long", (unsigned long long)n); for (u64 i = 0; i < n; i++) skip_val(p, et, depth + 1); }
    } else { g_need(*p, GGUF_TSZ[t], "scalar"); *p += GGUF_TSZ[t]; }
}
static kv_t *kv(const char *k) { for (int i = 0; i < KVN; i++) if (!strcmp(KV_[i].key, k)) return &KV_[i]; return NULL; }
static double kv_num(const char *k, double def) {
    kv_t *e = kv(k); if (!e) return def;
    if (e->type == 8 || e->type == 9) DIE("%s: not a number", k);
    u8 b[8] = {0}; memcpy(b, G + e->at, GGUF_TSZ[e->type]);
    switch (e->type) {
        case 0: return *(u8 *)b; case 1: return *(int8_t *)b; case 2: return *(uint16_t *)b; case 3: return *(int16_t *)b;
        case 4: return *(u32 *)b; case 5: return *(int32_t *)b; case 6: return *(float *)b; case 7: return b[0];
        case 10: return (double)*(u64 *)b; case 11: return (double)*(int64_t *)b; default: return *(double *)b;
    }
}
static int kv_str_eq(const char *k, const char *s) {
    kv_t *e = kv(k); if (!e || e->type != 8) return 0;
    u64 p = e->at; u64 n = rd_u64(&p); g_need(p, n, k); return n == strlen(s) && !memcmp(G + p, s, n);
}
// numeric array -> doubles (caller frees); returns the count
static u64 kv_arr(const char *k, double **out) {
    kv_t *e = kv(k); *out = NULL; if (!e) return 0;
    if (e->type != 9) DIE("%s: not an array", k);
    u64 p = e->at; u32 et = rd_u32(&p); u64 n = rd_u64(&p);
    if (et == 8 || et == 9) DIE("%s: not numeric", k);
    g_need(p, n * GGUF_TSZ[et], k);   // skip_val already bounded n
    double *v = malloc(n * sizeof(double) + 8); if (!v) DIE("%s: alloc", k);
    for (u64 i = 0; i < n; i++, p += GGUF_TSZ[et]) {
        u8 b[8] = {0}; memcpy(b, G + p, GGUF_TSZ[et]);
        switch (et) { case 0: v[i] = *(u8 *)b; break; case 1: v[i] = *(int8_t *)b; break; case 2: v[i] = *(uint16_t *)b; break;
            case 3: v[i] = *(int16_t *)b; break; case 4: v[i] = *(u32 *)b; break; case 5: v[i] = *(int32_t *)b; break;
            case 6: v[i] = *(float *)b; break; case 7: v[i] = b[0]; break; case 10: v[i] = (double)*(u64 *)b; break;
            case 11: v[i] = (double)*(int64_t *)b; break; default: v[i] = *(double *)b; break; }
    }
    *out = v; return n;
}
static int kv_str_in(const char *k, const char *s) {   // is s in string array k?
    kv_t *e = kv(k); if (!e || e->type != 9) return 0;
    u64 p = e->at; u32 et = rd_u32(&p); u64 n = rd_u64(&p); if (et != 8) return 0;
    for (u64 i = 0; i < n; i++) { u64 l = rd_u64(&p); g_need(p, l, k); if (l == strlen(s) && !memcmp(G + p, s, l)) return 1; p += l; }
    return 0;
}
// bytes of a tensor of a known type, 0 if the type has no size rule here
static u64 gguf_tensor_bytes(const gt_t *t) {
    u64 n = 1; for (u32 d = 0; d < t->nd; d++) { if (t->ne[d] == 0 || n > (1ull << 40) / t->ne[d]) DIE("%s: bad shape", t->name); n *= t->ne[d]; }
    switch (t->type) {
        case 0: return n * 4; case 1: return n * 2;
        case 8:  if (t->ne[0] % 32) DIE("%s: Q8_0 row not a multiple of 32", t->name); return n / 32 * 34;
        case 42: if (t->ne[0] % 64) DIE("%s: Q2_0 row not a multiple of 64", t->name); return n / 64 * 18;
        case 30: return n * 2;   // BF16
        case 12: if (t->ne[0] % 256) DIE("%s: Q4_K row not a multiple of 256", t->name); return n / 256 * 144;
        case 14: if (t->ne[0] % 256) DIE("%s: Q6_K row not a multiple of 256", t->name); return n / 256 * 210;
        case 143: if (t->ne[0] % 128) DIE("%s: PTQ1_0 row not a multiple of 128", t->name); return n / 128 * 28;   // PrismML PTQ1_0
        default: return 0;
    }
}
static void gguf_open(const char *path) {
    int fd = open(path, O_RDONLY); if (fd < 0) DIE("open %s", path);
    struct stat st; if (fstat(fd, &st) || st.st_size < 24) DIE("%s: too small for a GGUF", path);
    G_size = st.st_size;
    G = mmap(NULL, G_size, PROT_READ, MAP_PRIVATE, fd, 0); if (G == MAP_FAILED) DIE("mmap gguf");
    if (memcmp(G, "GGUF", 4)) DIE("%s: not a GGUF file", path);
    u64 p = 4; u32 ver = rd_u32(&p); if (ver < 2 || ver > 3) DIE("%s: GGUF version %u unsupported", path, ver);
    u64 nt = rd_u64(&p), nkv = rd_u64(&p);
    if (nt > GGUF_MAX_TENSORS || nkv > GGUF_MAX_KV) DIE("%s: %llu tensors / %llu keys exceed the limits", path, (unsigned long long)nt, (unsigned long long)nkv);
    for (u64 i = 0; i < nkv; i++) {
        u64 kl = rd_u64(&p); g_need(p, kl, "key");
        kv_t *e = &KV_[KVN++];
        memset(e->key, 0, sizeof e->key); memcpy(e->key, G + p, kl < 127 ? kl : 127); p += kl;
        e->type = rd_u32(&p); e->at = p;
        skip_val(&p, e->type, 0);
    }
    for (u64 i = 0; i < nt; i++) {
        gt_t *t = &GT[GN++];
        u64 nl = rd_u64(&p); g_need(p, nl, "tensor name");
        memset(t->name, 0, sizeof t->name); memcpy(t->name, G + p, nl < 95 ? nl : 95); p += nl;
        t->nd = rd_u32(&p); if (t->nd == 0 || t->nd > 4) DIE("%s: %u dimensions", t->name, t->nd);
        for (u32 d = 0; d < 4; d++) t->ne[d] = 1;
        for (u32 d = 0; d < t->nd; d++) t->ne[d] = rd_u64(&p);
        t->type = rd_u32(&p); t->off = rd_u64(&p);
    }
    u32 align = (u32)kv_num("general.alignment", 32);
    if (align == 0 || (align & (align - 1)) || align > 65536) DIE("bad general.alignment %u", align);
    G_data = (p + align - 1) / align * align;
    for (int i = 0; i < GN; i++) {   // tensor data must lie inside the file
        gt_t *t = &GT[i]; t->bytes = gguf_tensor_bytes(t);
        if (G_data > G_size || t->off > G_size - G_data || t->bytes > G_size - G_data - t->off)
            DIE("%s: data (%llu bytes at %llu) runs past the end of the file", t->name, (unsigned long long)t->bytes, (unsigned long long)t->off);
    }
}
static gt_t *gt(const char *fmt, int l) {
    char n[96]; snprintf(n, sizeof n, fmt, l);
    for (int i = 0; i < GN; i++) if (!strcmp(GT[i].name, n)) return &GT[i];
    return NULL;
}
#endif
