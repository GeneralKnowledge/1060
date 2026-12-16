// mtp27_kernels.cuh - MTP speculative decoding for the 27B (PTQ1_0) in bonsai_serve with ONE DeltaNet slot.
//
// The ring layout the 9B uses for MTP keeps NRING DeltaNet slots so a rejected draft column is rolled back by
// moving st->ring; for the 27B a slot is 150 MiB, which the 6 GB card does not have. Here (BONSAI_MTP with a
// PTQ1_0 model, one draft per pass, T = 2):
//   - conv state: 4 slots by position (pos & 3); column c reads its predecessor's window and writes slot
//     (pos + 1 + c) & 3, so a pass never overwrites the slot it (or another CTA) started from;
//   - DeltaNet state: the one slot is updated in place by column 0 only. Column 1 (the draft) computes its
//     output from the updated state in registers but does NOT write it back: its update inputs (normalized k,
//     v, beta, decay; 258 floats per head) go to a small pending buffer instead (2.4 MB for 48 layers).
//     If the draft is accepted (st->pend = 1, k_sv_setpend), the next pass applies the pending update first,
//     with exactly the arithmetic the column would have used (pm_supdate is shared by both), so the state is
//     bit-identical to writing it immediately. If it is rejected, the pending update is simply dropped.
//   - batched prefill passes update the state with other kernels, so they start with k_delta_commit.
// The arithmetic is a copy of cdelta_ip (multi_kernels.cuh) / k_cdelta_cols (tune_kernels.cuh): keep them in step.

#define PM_PEND 260   // floats per head in the pending buffer: k[128], v[128], beta, decay (+2 pad)

// S (registers sr[32] of thread (g, j)) <- decay * S + k (v - (decay * S)^T k) beta; sk in shared memory,
// vj this thread's v element. Two __syncthreads (red is reused by the caller afterwards).
__device__ __forceinline__ void pm_supdate(float *sr, const float *sk, float vj, float beta, float eg, float (*red)[128], int g, int j) {
    float part = 0.f;
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) { sr[ii] *= eg; part += sk[g * 32 + ii] * sr[ii]; }
    red[g][j] = part;
    __syncthreads();
    float delta = (vj - (red[0][j] + red[1][j] + red[2][j] + red[3][j])) * beta;
    __syncthreads();
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) sr[ii] += sk[g * 32 + ii] * delta;
}

// apply head h's pending update (if st->pend) to sr; uses sk / pv / sb as scratch
__device__ __forceinline__ void pm_replay(const State *st, const float *pend, float *sr, float *sk, float *pv, float *sb, float (*red)[128], int h, int t, int g, int j) {
    if (!st->pend) return;
    const float *pp = pend + (size_t)h * PM_PEND;
    if (t < 128) { sk[t] = pp[t]; pv[t] = pp[128 + t]; }
    if (t == 0) { sb[0] = pp[256]; sb[1] = pp[257]; }
    __syncthreads();
    pm_supdate(sr, sk, pv[j], sb[0], sb[1], red, g, j);
    __syncthreads();
}

// fused conv + Gated DeltaNet of T <= 2 columns; defer = 1: column T-1's state update goes to the pending
// buffer (decode pass with a draft column), 0: every column updates the slot (prompt pass, T = 1).
// grid NVH, block 512.
extern "C" __global__ void __launch_bounds__(512, 2) k_cdelta_pm(const State *st, const float *in, int in_stride, float *cslots,
        const float *cw, int CC, const float *hn, const float *wb, const float *wa, const float *dt_bias, const float *ssm_a,
        float *Sslots, float *pend, const float *nw, float *out, int D, int nk, int grouped, float eps, int T, int defer) {
    __shared__ float cvs[2][384];
    __shared__ float sq[128], sk[128], pv[128], red[4][128], r32[32], sb[2];
    const int HK = 128;
    int h = blockIdx.x, t = threadIdx.x, nvh = gridDim.x;
    int kh = h % nk, j = t & 127, g = t >> 7;
    int DIN = nvh * HK;
    uint32_t cur = st->pos & 3u;   // conv: 4 slots by position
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
                float *dp = cslots + (size_t)((cur + 1 + c) & 3u) * 3 * CC;
                dp[ch] = s0; dp[CC + ch] = s1; dp[2 * CC + ch] = s2;
            }
        }
    }
    __syncthreads();
    float *Sd = Sslots + (size_t)h * HK * HK;
    float sr[32];
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) sr[ii] = Sd[(g * 32 + ii) * HK + j];
    pm_replay(st, pend, sr, sk, pv, sb, red, h, t, g, j);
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
        float vj = cvs[c][256 + j];
        bool keep = defer && c == T - 1;
        if (keep) {   // the draft column: inputs of its update to the pending buffer, the slot keeps column T-2's state
            float *pp = pend + (size_t)h * PM_PEND;
            if (t < HK) { pp[t] = sk[t]; pp[128 + t] = vj; }
            if (t == 0) { pp[256] = beta; pp[257] = eg; }
        }
        pm_supdate(sr, sk, vj, beta, eg, red, g, j);
        float part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { int i = g * 32 + ii; if (!keep) Sd[i * HK + j] = sr[ii]; part += sq[i] * sr[ii]; }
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

// before a batched prefill pass: apply every layer's pending update (if st->pend) to the slot.
// grid (NVH, recurrent layers), block 512; layer r's slot at S0 + r * s_layer floats, pending at P0 + r * p_layer.
extern "C" __global__ void __launch_bounds__(512) k_delta_commit(const State *st, float *S0, unsigned long long s_layer, float *P0, unsigned long long p_layer) {
    if (!st->pend) return;
    __shared__ float sk[128], pv[128], red[4][128], sb[2];
    const int HK = 128;
    int h = blockIdx.x, t = threadIdx.x, j = t & 127, g = t >> 7;
    float *Sd = S0 + blockIdx.y * s_layer + (size_t)h * HK * HK;
    float sr[32];
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) sr[ii] = Sd[(g * 32 + ii) * HK + j];
    pm_replay(st, P0 + blockIdx.y * p_layer, sr, sk, pv, sb, red, h, t, g, j);
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) Sd[(g * 32 + ii) * HK + j] = sr[ii];
}

// v >= 0: st->pend = v; v < 0: pend = the last pass accepted its draft column (nacc == 2)
extern "C" __global__ void k_sv_setpend(State *st, int v) { if (threadIdx.x == 0) st->pend = v >= 0 ? (uint32_t)v : (st->nacc >= 2u ? 1u : 0u); }

// k_sv_ring_par for m conv slots by position (m a power of two): ring = pos & (m - 1)
extern "C" __global__ void k_sv_ring_mod(State *st, int m) { if (threadIdx.x == 0) st->ring = st->pos & (uint32_t)(m - 1); }
