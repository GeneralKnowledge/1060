// hetero_opts.h - kernel choices from the hetero GPU audit (hetero/GPU_AUDIT.md), selected by env so
// each can be A/B tested against the original launches with identical-token checks:
//   BONSAI_PREP2=G   k_prep2 with G CTAs per 4096-wide chunk instead of k_prep on 1 CTA (0 = off)
//   BONSAI_ADD_R=R   rows per warp for the y += Wx projections: 4 (k_q2_add, original), 2 or 1
// Defaults are the measured winners (hetero/GPU_AUDIT.md, 2026-12-05 A/B). BONSAI_PREP2=0 restores k_prep.
// BONSAI_ADD_R=2/1 were slower (-5.7%, -13%), so 4 stays.
#pragma once
static int opt_env(const char *k, int def) { const char *e = getenv(k); return e && *e ? atoi(e) : def; }
// G for k_prep2, or 0 to use k_prep. k_prep2 needs the Hadamard block to be the whole chunk.
static u32 opt_prep2_g(u32 chunk, u32 B) {
    u32 g = (u32)opt_env("BONSAI_PREP2", 8);   // validated 2026-12-05: +3.5%, same 64 ids, layers OK
    if (!g || !B || B != chunk || B < 1024 || B > 4096 || (B & (B - 1))) return 0;
    u32 R = B / 64;
    if (R % g || (chunk / g) % 32) return 0;
    return g;
}
static const char *opt_add_kernel(u32 *rows_per_cta) {
    int r = opt_env("BONSAI_ADD_R", 4);
    if (r == 2) { *rows_per_cta = 8; return "k_q2_add_r2"; }
    if (r == 1) { *rows_per_cta = 4; return "k_q2_add_r1"; }
    *rows_per_cta = 16; return "k_q2_add";
}
