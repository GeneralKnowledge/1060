// tweaks.h - easy, reversible speed toggles for the Bonsai engines (bonsai_pascal.c, bonsai_serve.c).
// Every toggle is an environment variable and is off by default; the model files are never changed.
//
//   BONSAI_SKIP_LAYERS=a,b,..  trunk layers to skip entirely (attention/DeltaNet + FFN); the residual stream
//                              passes through unchanged. Each skipped layer saves ~1/32 of the weight reads.
//   BONSAI_HEAD_VOCAB=N        the output head scores only token ids < N plus the special tokens at the end
//                              of the vocabulary (<|im_end|>, <think>, tool tokens...), so stopping still
//                              works. Greedy picks only; a token outside the kept set can never be produced.
//   BONSAI_DRAFT_VOCAB=N       the same for the MTP draft head (only drafts change; the trunk verifies).
//
// Include after gguf_min.h. Call tweaks_init(L, V) while the main model GGUF is still open.
#ifndef BONSAI_TWEAKS_H
#define BONSAI_TWEAKS_H

typedef struct { u32 split, tail0, rows; } head_trim_t;   // rows = logical rows; split = V, rows = V: no trim
static u8 TW_SKIP[512]; static u32 TW_NSKIP;
static head_trim_t TW_HEAD, TW_DRAFT;
static u32 TW_TAIL0;   // first id of the trailing run of non-normal tokens (specials, padding)

static head_trim_t tw_trim(const char *env, u32 V) {
    head_trim_t h = { V, V, V };
    const char *e = getenv(env); if (!e || !*e) return h;
    u32 n = (u32)strtoul(e, NULL, 10);
    if (n == 0 || n >= TW_TAIL0) return h;
    h.split = n; h.tail0 = TW_TAIL0; h.rows = n + (V - TW_TAIL0);
    return h;
}
static void tweaks_init(u32 L, u32 V) {
    TW_NSKIP = 0; memset(TW_SKIP, 0, sizeof TW_SKIP);
    const char *s = getenv("BONSAI_SKIP_LAYERS");
    if (s && *s) {
        if (L > sizeof TW_SKIP) DIE("too many layers for BONSAI_SKIP_LAYERS");
        for (const char *p = s; *p; ) {
            char *end; long l = strtol(p, &end, 10);
            if (end == p) DIE("BONSAI_SKIP_LAYERS=%s: expected comma-separated layer numbers", s);
            if (l < 0 || l >= (long)L) DIE("BONSAI_SKIP_LAYERS: layer %ld out of range 0..%u", l, L - 1);
            if (l == 0 || l == (long)L - 1) fprintf(stderr, "[tweaks] warning: skipping layer %ld (first/last layers usually matter most)\n", l);
            if (!TW_SKIP[l]) TW_NSKIP++;
            TW_SKIP[l] = 1; p = end; while (*p == ',' || *p == ' ') p++;
        }
        printf("[tweaks] skipping %u of %u layers:", TW_NSKIP, L);
        for (u32 l = 0; l < L; l++) if (TW_SKIP[l]) printf(" %u", l);
        printf("\n");
    }
    // special tokens: the trailing run of ids whose token_type is not 1 (normal); ids past the token
    // list (head padding) count as special too
    double *tt = NULL; u64 nt = kv_arr("tokenizer.ggml.token_type", &tt);
    u32 last_normal = 0; int any = 0;
    for (u64 i = 0; i < nt && i < V; i++) if ((int)tt[i] == 1) { last_normal = (u32)i; any = 1; }
    free(tt);
    TW_TAIL0 = any ? last_normal + 1 : V;
    if (getenv("BONSAI_HEAD_TAIL0")) TW_TAIL0 = (u32)strtoul(getenv("BONSAI_HEAD_TAIL0"), NULL, 10);
    if (TW_TAIL0 > V) TW_TAIL0 = V;
    TW_HEAD = tw_trim("BONSAI_HEAD_VOCAB", V);
    TW_DRAFT = tw_trim("BONSAI_DRAFT_VOCAB", V);
    if (TW_HEAD.split < TW_DRAFT.split) TW_DRAFT = TW_HEAD;   // a draft the trunk can never pick is wasted
    if (TW_HEAD.rows != V)
        printf("[tweaks] output head: ids < %u plus %u special ids from %u (%u of %u rows, %.0f%% of the head read)\n",
               TW_HEAD.split, V - TW_TAIL0, TW_TAIL0, TW_HEAD.rows, V, 100.0 * TW_HEAD.rows / V);
    if (TW_DRAFT.rows != V)
        printf("[tweaks] MTP draft head: ids < %u plus %u special ids (%u of %u rows)\n", TW_DRAFT.split, V - TW_TAIL0, TW_DRAFT.rows, V);
}
#endif
