// prefill_kernels.cuh - batched prefill for the one-token engine (hetero thread, after the PR #23
// review): the prompt runs through the layers TT tokens per pass with a Q2_0 dp4a GEMM, and the
// pass writes straight into the one-token path's conv state, DeltaNet state and KV cache, so decode
// continues from it unchanged. Included at the end of bonsai_kernels.cu.

// ---- Q2_0 GEMM: y[c][row] (+)= W[row,:] . x_c for c < nc <= TT -------------------------------
// CTA = 64 rows x all columns, 8 warps split K. Lane owns 2 rows and reads 2 consecutive 64-blocks
// (32 bytes = one full sector) of each per step, decodes each 32-weight half once into 8 dp4a
// operands per row, and reuses them for every column. Activations (permuted int8 + {d, d*sum}, column
// c at xq + c*K / xf + c*K/32, as k_prep_cols2 writes them) are warp-uniform loads through L1.
// Partials meet in shared memory (float atomics), then one write per output.
// Needs K % 128 == 0. grid = ceil(rows / 64), block 256.
#define GEMM_ROWS 64
template <int TT, int MODE>   // MODE 0: y = Wx, 1: y += Wx
__device__ __forceinline__ void gemm_q2(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf,
                                        float *y, int rows, int K, int nc) {
    const int R = 2, NW = 8;   // block = 256 threads
    __shared__ float red[NW][R * TT][32];   // per-warp partials, lane fastest: conflict-free (TT 16: 32 KB)
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = NW;
    int nb = K >> 6, np2 = nb >> 1;
    int p0 = warp * np2 / nw, p1 = (warp + 1) * np2 / nw;
    int rbase = blockIdx.x * GEMM_ROWS + lane * R;
    int rowc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) rowc[r] = min(rbase + r, rows - 1);   // clamp; results of clamped rows are dropped
    float acc[R][TT];
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int c = 0; c < TT; c++) acc[r][c] = 0.f;
    for (int pp = p0; pp < p1; pp++) {
        uint4 w[R][2]; float dw[R][2];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const uint4 *wp = qs + (size_t)rowc[r] * nb + 2 * pp;
            w[r][0] = __ldg(wp); w[r][1] = __ldg(wp + 1);
            __half2 dd = __ldg((const __half2 *)(d + (size_t)rowc[r] * nb + 2 * pp));
            dw[r][0] = __low2float(dd); dw[r][1] = __high2float(dd);
        }
        #pragma unroll
        for (int h = 0; h < 4; h++) {   // 32-weight quarter h of the 128: block h/2, half h%2
            int m[R][8];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                uint32_t a = (h & 1) ? w[r][h >> 1].z : w[r][h >> 1].x, b = (h & 1) ? w[r][h >> 1].w : w[r][h >> 1].y;
                #pragma unroll
                for (int s = 0; s < 4; s++) { m[r][s] = (int)((a >> (2 * s)) & 0x03030303u); m[r][4 + s] = (int)((b >> (2 * s)) & 0x03030303u); }
            }
            int kb = pp * 128 + h * 32;   // first weight of this quarter
            #pragma unroll
            for (int c = 0; c < TT; c++) {
                if (c < nc) {
                    const int4 *xp = (const int4 *)(xq + (size_t)c * K + kb);
                    int4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    float2 f = __ldg(xf + (size_t)c * (K >> 5) + (kb >> 5));
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        int s = __dp4a(m[r][0], x0.x, 0);
                        s = __dp4a(m[r][1], x0.y, s); s = __dp4a(m[r][2], x0.z, s); s = __dp4a(m[r][3], x0.w, s);
                        s = __dp4a(m[r][4], x1.x, s); s = __dp4a(m[r][5], x1.y, s); s = __dp4a(m[r][6], x1.z, s); s = __dp4a(m[r][7], x1.w, s);
                        acc[r][c] += dw[r][h >> 1] * (f.x * (float)s - f.y);
                    }
                }
            }
        }
    }
    // (the first version added the partials with shared-memory float atomics, all 32 lanes on one
    //  bank: correct but 10-20x slower than the GEMV)
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int c = 0; c < TT; c++)
            red[warp][r * TT + c][lane] = acc[r][c];
    __syncthreads();
    for (int i = threadIdx.x; i < R * TT * 32; i += blockDim.x) {
        int ln = i & 31, rc = i >> 5, r = rc / TT, c = rc % TT;
        int row = blockIdx.x * GEMM_ROWS + ln * R + r;
        if (row < rows && c < nc) {
            float v = 0.f;
            #pragma unroll
            for (int w = 0; w < NW; w++) v += red[w][rc][ln];
            if (MODE == 0) y[(size_t)c * rows + row] = v;
            else y[(size_t)c * rows + row] += v;
        }
    }
}
#define GEMM_Q2(NAME, TT, MODE) \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint4 *qs, const __half *d, const int8_t *xq, const float2 *xf, float *y, int rows, int K, int nc) \
{ gemm_q2<TT, MODE>(qs, d, xq, xf, y, rows, K, nc); }
GEMM_Q2(k_q2g16_set, 16, 0) GEMM_Q2(k_q2g16_add, 16, 1)
GEMM_Q2(k_q2g8_set, 8, 0)   GEMM_Q2(k_q2g8_add, 8, 1)

// ---- prompt plumbing -------------------------------------------------------------------------
// toks[c] = prompt[pos + c] for c < T (feeds k_embed_cols)
extern "C" __global__ void k_pf_tokens(const State *st, uint32_t *toks, int T) {
    int c = threadIdx.x;
    if (c < T) toks[c] = st->prompt[st->pos + c];
}
// after a pass of T prompt tokens: the one-token path continues at pos + T
extern "C" __global__ void k_pf_advance(State *st, int T) {
    if (threadIdx.x) return;
    uint32_t pos = st->pos + T;
    st->pos = pos; st->token = st->prompt[pos]; st->best = 0;
}

// causal conv over T columns, state [3][C] of the one-token path read once and written once
extern "C" __global__ void __launch_bounds__(256) k_conv_pf(const float *in, int in_stride, float *stc,
        const float *cw, float *out, int C, int T) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float4 w = ((const float4 *)cw)[ch];
    float s0 = stc[ch], s1 = stc[C + ch], s2 = stc[2 * C + ch];
    for (int t = 0; t < T; t++) {
        float v = in[(size_t)t * in_stride + ch];
        float a = s0 * w.x + s1 * w.y + s2 * w.z + v * w.w;
        out[(size_t)t * C + ch] = a / (1.f + __expf(-a));
        s0 = s1; s1 = s2; s2 = v;
    }
    stc[ch] = s0; stc[C + ch] = s1; stc[2 * C + ch] = s2;
}

// DeltaNet over T columns (k_delta_cols' math, same order of operations per column), on the
// one-token path's state S [nvh][128][128]: read once, kept in registers, written once at the end
extern "C" __global__ void __launch_bounds__(512) k_delta_pf(const float *conv, int CC, const float *hn,
        const float *wb, const float *wa, const float *dt_bias, const float *ssm_a, float *S, const float *zbase,
        int z_stride, const float *nw, float *out, int D, int nk, int grouped, float eps, int T) {
    __shared__ float sq[128], sk[128], red[4][128], r32[32], sb[2];
    const int HK = 128;
    int h = blockIdx.x, t = threadIdx.x, nvh = gridDim.x;
    int kh = h % nk, j = t & 127, g = t >> 7;
    int DIN = nvh * HK;
    float *Sh = S + (size_t)h * HK * HK;
    float sr[32];
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) sr[ii] = Sh[(g * 32 + ii) * HK + j];
    for (int c = 0; c < T; c++) {
        const float *cv = conv + (size_t)c * CC, *hc = hn + (size_t)c * D, *z = zbase + (size_t)c * z_stride;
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
        if (t < HK) { qv = cv[kh * HK + t]; kv = cv[nk * HK + kh * HK + t]; }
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
        float vj = cv[2 * nk * HK + h * HK + j];
        float delta = (vj - (red[0][j] + red[1][j] + red[2][j] + red[3][j])) * beta;
        __syncthreads();
        part = 0.f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) { int i = g * 32 + ii; sr[ii] += sk[i] * delta; part += sq[i] * sr[ii]; }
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
        __syncthreads();
    }
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) Sh[(g * 32 + ii) * HK + j] = sr[ii];
}
