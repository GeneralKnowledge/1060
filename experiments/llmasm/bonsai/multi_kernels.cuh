// multi_kernels.cuh - several independent sequences ("agents") decoded in lockstep over one copy of the
// weights (bonsai_serve BONSAI_AGENTS=N, multi_agent.h). Each agent has its own State, conv/DeltaNet ring
// slots and KV cache; agent a's token is column j of the shared mat-vecs, so one weight read serves all
// of them. The head's argmax of column j lands in bst->bestc[j] of a scratch State.

// after a lockstep pass: agent `st` takes the argmax of column `col` (one token, no drafts). The same
// bookkeeping as k_spec_amax + k_sv_accept with T = 1, nd = 0 (the server's one-token path), into this
// agent's info block: [0] pos before, [1] 1, [2] new pos, [3] ring before, [4] argmax, [8..12) next vtok,
// [12] sequence number.
__device__ __forceinline__ void mb_accept(State *st, uint32_t a, uint32_t *info) {
    uint32_t pos = st->pos, np = st->n_prompt;
    st->amax[0] = a;
    st->nxt[0] = pos + 1 < np ? st->prompt[pos + 1] : a;
    for (int c = 0; c < 4; c++) { st->bestc[c] = 0; st->bestm[c] = 0; }
    info[0] = pos; info[1] = 1; info[3] = st->ring; info[4] = a;
    st->out[pos] = a;
    pos += 1;
    st->pos = pos; st->nacc = 1;
    st->ring = (st->ring + 1) % NRING;
    for (int c = 0; c < 4; c++) st->vtok[c] = pos + c < np ? st->prompt[pos + c] : (c == 0 ? a : 0);
    st->token = st->vtok[0];
    info[2] = pos;
    for (int c = 0; c < 4; c++) info[8 + c] = st->vtok[c];
    __threadfence_system();
    info[12]++;
}
extern "C" __global__ void k_mb_accept(State *st, State *bst, int col, uint32_t *info) {
    if (threadIdx.x != 0) return;
    uint32_t a = key_idx(bst->bestc[col]); bst->bestc[col] = 0;
    mb_accept(st, a, info);
}

// host-picked agent (AGEN ... S: sampling / JSON schema): after k_mb_accept took the argmax, the host chose
// token t instead. Replaces it as the token emitted at pos - 1 and as the input of the agent's next pass.
extern "C" __global__ void k_mb_pick(State *st, uint32_t t, uint32_t *info) {
    if (threadIdx.x != 0) return;
    uint32_t pos = st->pos;
    st->amax[0] = t; st->nxt[0] = t; st->out[pos - 1] = t;
    st->vtok[0] = t; st->token = t;
    info[4] = t; info[8] = t;
    __threadfence_system();
}

// k_cdelta_cols with ONE DeltaNet state slot, updated in place (agent mode without MTP: nothing is ever
// rolled back, so the 4 extra ring slots, ~200 MB per agent for 9B, are not needed). Every thread
// reads its own S elements into registers before it writes them, and only CTA h touches head h, so
// in place is safe. The conv state is shared between CTAs (heads with the same key head read the same
// q/k channels), so it keeps 2 slots chosen by position parity: read pos & 1, write the other.
// Only T = 1 (the host checks). The arithmetic is a copy of k_cdelta_cols (tune_kernels.cuh): keep them in step.
__device__ __forceinline__ void cdelta_ip(const State *st, const float *in, int in_stride, float *cslots,
        const float *cw, int CC, const float *hn, const float *wb, const float *wa, const float *dt_bias, const float *ssm_a,
        float *Sslots, const float *nw, float *out, int D, int nk, int grouped, float eps, int T) {
    __shared__ float cvs[CD_TMAX][384];
    __shared__ float sq[128], sk[128], red[4][128], r32[32], sb[2];
    const int HK = 128;
    int h = blockIdx.x, t = threadIdx.x, nvh = gridDim.x;
    int kh = h % nk, j = t & 127, g = t >> 7;
    int DIN = nvh * HK;
    uint32_t cur = st->pos & 1;   // conv: 2 slots by position parity (other CTAs read the shared q/k channels)
    // conv of this head's 384 channels: t < 128 q of key head kh, < 256 k of kh, < 384 v of head h
    if (t < 384) {
        int ch = t < 128 ? kh * HK + t : t < 256 ? nk * HK + kh * HK + (t - 128) : 2 * nk * HK + h * HK + (t - 256);
        bool writer = t >= 256 || h < nk;
        const float *sp = cslots + (size_t)cur * 3 * CC;
        float4 w = ((const float4 *)cw)[ch];
        float s0 = sp[ch], s1 = sp[CC + ch], s2 = sp[2 * CC + ch];
        for (int c = 0; c < T; c++) {
            float v = in[(size_t)c * in_stride + ch];
            float a = s0 * w.x + s1 * w.y + s2 * w.z + v * w.w;
            cvs[c][t] = a / (1.f + __expf(-a));
            s0 = s1; s1 = s2; s2 = v;
            if (writer) {
                float *dp = cslots + (size_t)((cur + 1 + c) & 1) * 3 * CC;
                dp[ch] = s0; dp[CC + ch] = s1; dp[2 * CC + ch] = s2;
            }
        }
    }
    __syncthreads();
    size_t slot_sz = (size_t)nvh * HK * HK;
    const float *S0 = Sslots + (size_t)h * HK * HK;
    float sr[32];
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) sr[ii] = S0[(g * 32 + ii) * HK + j];
    for (int c = 0; c < T; c++) {
        const float *hc = hn + (size_t)c * D, *z = in + (size_t)c * in_stride + CC;
        float pb = 0.f, pa = 0.f;
        for (int i = t; i < D; i += blockDim.x) { float v = hc[i]; pb += v * wb[(size_t)h * D + i]; pa += v * wa[(size_t)h * D + i]; }
        pb = block_sum(pb, r32);
        pa = block_sum(pa, r32);
        if (t == 0) {
            float a = pa + dt_bias[h];
            float sp = a > 20.f ? a : log1pf(__expf(a));
            sb[0] = 1.f / (1.f + __expf(-pb)); sb[1] = __expf(sp * ssm_a[h]);
        }
        float qv = 0.f, kv = 0.f;
        if (t < HK) { qv = cvs[c][t]; kv = cvs[c][128 + t]; }
        float qs2 = block_sum(qv * qv, r32);
        float ks2 = block_sum(kv * kv, r32);
        if (t < HK) { sq[t] = qv * rsqrtf(qs2 + eps) * rsqrtf((float)HK); sk[t] = kv * rsqrtf(ks2 + eps); }
        __syncthreads();
        float beta = sb[0], eg = sb[1];
        float part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { sr[ii] *= eg; part += sk[g * 32 + ii] * sr[ii]; }
        red[g][j] = part;
        __syncthreads();
        float vj = cvs[c][256 + j];
        float delta = (vj - (red[0][j] + red[1][j] + red[2][j] + red[3][j])) * beta;
        __syncthreads();
        float *Sd = Sslots + (size_t)h * HK * HK;
        part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { int i = g * 32 + ii; sr[ii] += sk[i] * delta; Sd[i * HK + j] = sr[ii]; part += sq[i] * sr[ii]; }
        red[g][j] = part;
        __syncthreads();
        float o = (t < HK) ? red[0][j] + red[1][j] + red[2][j] + red[3][j] : 0.f;
        float os2 = block_sum(o * o, r32);
        if (t < HK) {
            float zz = z[h * HK + j];
            float r = o * rsqrtf(os2 / HK + eps) * nw[j] * (zz / (1.f + __expf(-zz)));
            int dst = grouped ? kh * (nvh / nk) + h / nk : h;
            out[(size_t)c * DIN + dst * HK + j] = r;
        }
        __syncthreads();   // sq/sk/red/sb are rewritten by the next column
    }
}
extern "C" __global__ void __launch_bounds__(512) k_cdelta_ip(const State *st, const float *in, int in_stride, float *cslots,
        const float *cw, int CC, const float *hn, const float *wb, const float *wa, const float *dt_bias, const float *ssm_a,
        float *Sslots, const float *nw, float *out, int D, int nk, int grouped, float eps, int T)
{ cdelta_ip(st, in, in_stride, cslots, cw, CC, hn, wb, wa, dt_bias, ssm_a, Sslots, nw, out, D, nk, grouped, eps, T); }

// wider mat-vec candidates for more than 4 agents per weight read (measured by q2_bench WIDTH=1 against
// k_q2c4 and the prefill GEMMs k_q2g8 / k_q2g16w4, which also take 5..16 columns; not used by the engine yet).
// R rows per warp: fewer rows keep the accumulators (NC x R) in registers.
// spill-free ones only (sm_61, kernel_audit.py): k_q2c5_set_r2 (14 LDL/STL), _r4 (8) and k_q2c6_set_r2 (4) spill,
// and spilling kernels fault on this driver path (nvp.h refuses them)
GEMV_Q2C(k_q2c5_set_r1, 1, 5, 0) GEMV_Q2C(k_q2c6_set_r1, 1, 6, 0) GEMV_Q2C(k_q2c8_set_r1, 1, 8, 0)
GEMV_Q2C(k_q2c6_set_r4, 4, 6, 0) GEMV_Q2C(k_q2c8_set_r2, 2, 8, 0) GEMV_Q2C(k_q2c8_set_r4, 4, 8, 0)

// ------------------------------------------------------------------------------------------------
// Agent table (BONSAI_AGENTS up to 16): one pushbuffer segment per pass WIDTH instead of one per subset of
// agents. Column j of a pass belongs to agent tab->st[j] etc.; the host rewrites the table (in VRAM, through
// the BAR) before each pass. The per-agent kernels below run every column in one launch (grid y = column)
// and call the same device code as their one-agent versions. Columns >= tab->W are padding (a GEMM pass of
// width 8 may carry 5 agents): they compute nothing per agent and accept nothing.
#define MT_MAX 16
struct MaTab {
    uint32_t W, pad;
    State *st[MT_MAX];
    float *cs[MT_MAX];     // conv state: 2 parity slots per recurrent layer
    float *ss[MT_MAX];     // DeltaNet state: 1 slot per recurrent layer
    __half *kv[MT_MAX];    // K/V of attention layer i: kv + i * 2 * kvl (K) and + kvl (V)
    uint32_t *info[MT_MAX];
    uint32_t *bt[MT_MAX];  // paged K/V (BONSAI_AGENT_PAGED): each column's block table (kv[] unused)
    // shared-tile attention (BONSAI_AGENT_SHATT, paged only): columns [sc0, sc0 + snc) hold the same pool blocks
    // for the first sP splits of ATT_S positions, all full for each of them; smin = the column of least position.
    // k_attn_tps computes those splits for all snc columns in one CTA per (KV head, split); k_attn_tpx skips the
    // splits s < sk[j] that k_attn_tps already wrote for column j. sP = 0: nothing shared (k_attn_tpx = k_attn_tp).
    uint32_t sk[MT_MAX];
    uint32_t sc0, snc, sP, smin;
    uint32_t sv16, sv32;   // BONSAI_AGENT_SHATT_VW: the shared splits for k_attn_tps16 / k_attn_tps32 (sP = 0 then)
};

// the column tokens (each agent's next input) for k_embed_cols
extern "C" __global__ void k_mt_tokens(const MaTab *tab, uint32_t *tok) {
    int j = threadIdx.x;
    if (j < MT_MAX) tok[j] = j < (int)tab->W ? tab->st[j]->vtok[0] : 0;
}

// fused conv + DeltaNet of recurrent layer r for every column: grid (NVH, width)
extern "C" __global__ void __launch_bounds__(512) k_cdelta_ip_t(const MaTab *tab, int r, size_t conv_layer, size_t s_layer,
        const float *in, int in_stride, const float *cw, int CC, const float *hn, const float *wb, const float *wa,
        const float *dt_bias, const float *ssm_a, const float *nw, float *out, int D, int nk, int grouped, float eps) {
    int j = blockIdx.y;
    if (j >= (int)tab->W) return;
    int DIN = gridDim.x * 128;
    cdelta_ip(tab->st[j], in + (size_t)j * in_stride, in_stride, tab->cs[j] + r * conv_layer, cw, CC, hn + (size_t)j * D, wb, wa,
              dt_bias, ssm_a, tab->ss[j] + r * s_layer, nw, out + (size_t)j * DIN, D, nk, grouped, eps, 1);
}

// q/k norm + rope of attention layer i, K/V into each column's own cache: grid (H + KV, width)
extern "C" __global__ void __launch_bounds__(256) k_qk_rope_t(const MaTab *tab, int i, size_t kvl, const float *qkv, int qkv_stride,
        const float *qn, const float *kn, float *q, int H, int KV, int n_rot, float eps, float theta) {
    int j = blockIdx.y;
    if (j >= (int)tab->W) return;
    __half *kc = tab->kv[j] + (size_t)i * 2 * kvl;
    qk_rope_cols<__half>(tab->st[j], qkv + (size_t)j * qkv_stride, qkv_stride, qn, kn, q + (size_t)j * H * 256, kc, kc + kvl,
                         H, KV, n_rot, eps, theta, 0);
}

// tiled split attention (k_attn_fl16_h, one column per agent): grid (KV, NS * width)
extern "C" __global__ void FL_LB k_attn_t(const MaTab *tab, int i, size_t kvl, const float *q, float2 *pml, float *pacc,
        int H, int KV, int NS) {
    int j = blockIdx.y / NS;
    if (j >= (int)tab->W) return;
    const __half *kc = tab->kv[j] + (size_t)i * 2 * kvl;
    attn_fl<__half, 16>(tab->st[j], q + (size_t)j * H * 256, kc, kc + kvl, pml + (size_t)j * H * NS, pacc + (size_t)j * H * NS * 256,
                        H, KV, 1, NS, blockIdx.y % NS);
}

// combine of the split attention (k_attn_combine with one column per agent): grid (H, width)
extern "C" __global__ void __launch_bounds__(256) k_attn_combine_t(const MaTab *tab, const float2 *pml, const float *pacc,
        const float *qkv, int qkv_stride, float *out, int H, int NS) {
    const int HD = 256;
    int h = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    if (j >= (int)tab->W) return;
    int n = tab->st[j]->pos + 1, ns = (n + ATT_S - 1) / ATT_S;
    const float2 *ml = pml + ((size_t)j * H + h) * NS;
    float M = -1e30f;
    for (int s = 0; s < ns; s++) M = fmaxf(M, ml[s].x);
    float L = 0.f, acc = 0.f;
    for (int s = 0; s < ns; s++) {
        float f = __expf(ml[s].x - M);
        L += ml[s].y * f;
        acc += pacc[(((size_t)j * H + h) * NS + s) * HD + t] * f;
    }
    float gt = qkv[(size_t)j * qkv_stride + h * 2 * HD + HD + t];
    out[(size_t)j * H * HD + h * HD + t] = acc / L / (1.f + __expf(-gt));
}

// accept every column: argmax from the mat-vec head (bst->bestc[j], gemm == 0) or from the GEMM head's
// per-chunk candidates (cand[(j * NB + b) * K], best of each 4096-row chunk first; ties to the lower id, as
// the argmax key). One thread per column.
extern "C" __global__ void k_mb_accept_t(const MaTab *tab, State *bst, const float2 *cand, int NB, int K, int gemm) {
    int j = threadIdx.x;
    if (j >= (int)tab->W) { if (!gemm && j < 4) bst->bestc[j] = 0; return; }
    uint32_t a;
    if (gemm) {
        float best = -3e38f; uint32_t bi = 0xffffffffu;
        for (int b = 0; b < NB; b++) {
            float2 c = cand[((size_t)j * NB + b) * K];
            uint32_t id = __float_as_uint(c.y);
            if (c.x > best || (c.x == best && id < bi)) { best = c.x; bi = id; }
        }
        a = bi;
    } else { a = key_idx(bst->bestc[j]); bst->bestc[j] = 0; }
    mb_accept(tab->st[j], a, tab->info[j]);
}

// paged K/V versions of k_qk_rope_t / k_attn_t: K/V of attention layer i in the shared block pool,
// kc / vc = pool + this layer's K / V offset inside a block (blocks of blk rows = all layers x K/V x 32 positions x KV heads)
extern "C" __global__ void __launch_bounds__(256) k_qk_rope_tp(const MaTab *tab, __half *kc, __half *vc, size_t blk, const float *qkv,
        int qkv_stride, const float *qn, const float *kn, float *q, int H, int KV, int n_rot, float eps, float theta) {
    int j = blockIdx.y;
    if (j >= (int)tab->W) return;
    qk_rope_cols<__half>(tab->st[j], qkv + (size_t)j * qkv_stride, qkv_stride, qn, kn, q + (size_t)j * H * 256, kc, vc,
                         H, KV, n_rot, eps, theta, 0, tab->bt[j], blk);
}
extern "C" __global__ void FL_LB k_attn_tp(const MaTab *tab, const __half *kc, const __half *vc, size_t blk, const float *q,
        float2 *pml, float *pacc, int H, int KV, int NS) {
    int j = blockIdx.y / NS;
    if (j >= (int)tab->W) return;
    attn_fl<__half, 16, 1>(tab->st[j], q + (size_t)j * H * 256, kc, vc, pml + (size_t)j * H * NS, pacc + (size_t)j * H * NS * 256,
                           H, KV, 1, NS, blockIdx.y % NS, tab->bt[j], blk);
}

// ------------------------------------------------------------------------------------------------
// Shared-tile attention for agents on one shared context (BONSAI_AGENT_SHATT=1, paged K/V, opt-in).
// A decode column of k_attn_tp fills 4 of the 16 query rows of attn_fl<__half, 16> (1 column x 4 query heads
// per KV head), and every column reads its whole context from the pool even where the block tables of several
// columns name the same blocks. Here the splits whose blocks the run of columns [sc0, sc0 + snc) share go
// through attn_fl<__half, 64> (the same template as k_attn_fl64_hp: up to 16 columns x 4 heads = 64 rows), so a
// shared K / V tile is read once per pass for all of them instead of once per column.
// Exactness: a split's partials (max, sum, acc) per (column, head) depend only on that row's q, the split's
// K / V and its fixed position range [s * ATT_S, (s + 1) * ATT_S): split boundaries do not depend on the column
// or its length, and attn_fl does each row's arithmetic in the same order whatever MR (dot products over the
// same FL_DK slices and float4 steps, softmax over the same 64-position sub-tiles one warp per row, V
// accumulation over positions in order). Only full splits are shared (the causal mask is all true there), so the
// partials written here are meant to be bit-identical to k_attn_tp's, and k_attn_combine_t is unchanged.
// grid (KV, NS): split s = blockIdx.y; s >= sP returns at once.
extern "C" __global__ void FL_LB k_attn_tps(const MaTab *tab, const __half *kc, const __half *vc, size_t blk, const float *q,
        float2 *pml, float *pacc, int H, int KV, int NS) {
    int s = blockIdx.y, c0 = (int)tab->sc0;
    if (s >= (int)tab->sP) return;
    attn_fl<__half, 64, 1>(tab->st[tab->smin], q + (size_t)c0 * H * 256, kc, vc, pml + (size_t)c0 * H * NS,
                           pacc + (size_t)c0 * H * NS * 256, H, KV, (int)tab->snc, NS, s, tab->bt[c0], blk);
}
// variable-width shared tiles (BONSAI_AGENT_SHATT_VW, default with STA since 2026-12-15; =0 reverts): the 64-row tile above computes
// all 64 query rows even when the run has 1-4 columns (4-16 useful rows); at 64K and 4 agents that padding is most of
// the shared kernel's arithmetic. k_attn_tps16 / 32 are the same code through attn_fl<__half, 16 / 32, 1>
// (16 = the per-agent k_attn_tp tile). The choice is data-driven, like the plan: all three are recorded in every
// pass segment, and the host gives the plan's shared split count to exactly one of them (MaTab sv16 for runs of 1-4
// columns, sv32 for 5-8, sP = the unchanged 64-row k_attn_tps above 8); the others see 0 splits and return at
// once. So the narrowest tile is used whatever the pass width (the exactness benchmark pads every pass to the 16-column GEMM,
// where a width-based choice never engaged: laptop run vw-20261214T182711Z). k_attn_tps itself is unchanged.
// Exactness: as k_attn_tps (each row's arithmetic does not depend on MR; attn_fl's QK sums, softmax and V
// accumulation run per row in the same order), checked bit for bit by shatt_test. grid (KV, NS): split s = blockIdx.y.
#define SH_TPS_VW(NAME, MR, FIELD) \
extern "C" __global__ void FL_LB NAME(const MaTab *tab, const __half *kc, const __half *vc, size_t blk, const float *q, \
        float2 *pml, float *pacc, int H, int KV, int NS) { \
    int s = blockIdx.y, c0 = (int)tab->sc0; \
    if (s >= (int)tab->FIELD) return; \
    attn_fl<__half, MR, 1>(tab->st[tab->smin], q + (size_t)c0 * H * 256, kc, vc, pml + (size_t)c0 * H * NS, \
                           pacc + (size_t)c0 * H * NS * 256, H, KV, (int)tab->snc, NS, s, tab->bt[c0], blk); \
}
SH_TPS_VW(k_attn_tps16, 16, sv16)
SH_TPS_VW(k_attn_tps32, 32, sv32)
// k_attn_tp without the splits k_attn_tps wrote: grid (KV, NS * width)
extern "C" __global__ void FL_LB k_attn_tpx(const MaTab *tab, const __half *kc, const __half *vc, size_t blk, const float *q,
        float2 *pml, float *pacc, int H, int KV, int NS) {
    int j = blockIdx.y / NS, s = blockIdx.y % NS;
    if (j >= (int)tab->W || s < (int)tab->sk[j]) return;
    attn_fl<__half, 16, 1>(tab->st[j], q + (size_t)j * H * 256, kc, vc, pml + (size_t)j * H * NS, pacc + (size_t)j * H * NS * 256,
                           H, KV, 1, NS, s, tab->bt[j], blk);
}
