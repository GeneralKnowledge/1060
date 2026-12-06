// multi_kernels.cuh - several independent sequences ("agents") decoded in lockstep over one copy of the
// weights (bonsai_serve BONSAI_AGENTS=N, multi_agent.h). Each agent has its own State, conv/DeltaNet ring
// slots and KV cache; agent a's token is column j of the shared mat-vecs, so one weight read serves all
// of them. The head's argmax of column j lands in bst->bestc[j] of a scratch State.

// after a lockstep pass: agent `st` takes the argmax of column `col` (one token, no drafts). The same
// bookkeeping as k_spec_amax + k_sv_accept with T = 1, nd = 0 (the server's one-token path), into this
// agent's info block: [0] pos before, [1] 1, [2] new pos, [3] ring before, [4] argmax, [8..12) next vtok,
// [12] sequence number.
extern "C" __global__ void k_mb_accept(State *st, State *bst, int col, uint32_t *info) {
    if (threadIdx.x != 0) return;
    uint32_t a = key_idx(bst->bestc[col]); bst->bestc[col] = 0;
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
extern "C" __global__ void __launch_bounds__(512) k_cdelta_ip(const State *st, const float *in, int in_stride, float *cslots,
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

// wider mat-vec candidates for more than 4 agents per weight read (measured by q2_bench WIDTH=1 against
// k_q2c4 and the prefill GEMMs k_q2g8 / k_q2g16w4, which also take 5..16 columns; not used by the engine yet).
// R rows per warp: fewer rows keep the accumulators (NC x R) in registers.
// spill-free ones only (sm_61, kernel_audit.py): k_q2c5_set_r2 (14 LDL/STL), _r4 (8) and k_q2c6_set_r2 (4) spill,
// and spilling kernels fault on this driver path (nvp.h refuses them)
GEMV_Q2C(k_q2c5_set_r1, 1, 5, 0) GEMV_Q2C(k_q2c6_set_r1, 1, 6, 0) GEMV_Q2C(k_q2c8_set_r1, 1, 8, 0)
GEMV_Q2C(k_q2c6_set_r4, 4, 6, 0) GEMV_Q2C(k_q2c8_set_r2, 2, 8, 0) GEMV_Q2C(k_q2c8_set_r4, 4, 8, 0)
