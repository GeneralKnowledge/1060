// Image input for Bonsai-9B (thread "Add image input to Bonsai-9B", 2026-12-15). Opt-in: bonsai_serve emits
// these only when started with BONSAI_IMG_ROWS > 0; otherwise the engine's segments and kernels are the
// text engine's, unchanged.
//
// vis (device u32 array, bonsai_serve.c vis_*):
//   vis[0]                    1 when the current sequence holds image rows (else everything below is ignored)
//   vis[VIS_HDR + 3 * s + j]  M-RoPE position of slot s: j = 0 time, 1 row, 2 column (text: all three equal)
//   vis[VIS_HDR + 3 * VIS_MAXS + s]  image row + 1 whose embedding replaces slot s's token embedding (0 = none)
// The model's rope is Qwen3-VL's interleaved M-RoPE (llama.cpp LLAMA_ROPE_TYPE_IMROPE, sections [11, 11, 10]):
// rotary pair i takes the time position when i % 3 == 0, the row when i % 3 == 1, the column when i % 3 == 2
// (ggml_mrope_cache_init with is_imrope; every pair < 32 falls in one of the three sections). With equal
// positions that is the ordinary rope, so text slots compute exactly what qk_rope_cols computes.
#define VIS_HDR 4

// = qk_rope_cols, with the rotary position of each pair from vis when vis[0] is set
template <typename KT>
__device__ __forceinline__ void qk_rope_cols_v(const State *st, const float *qkv, int qkv_stride, const float *qn,
        const float *kn, float *q, KT *kc, KT *vc, int H, int KV, int n_rot, float eps, float theta, int c,
        const uint32_t *vis) {
    __shared__ float buf[256], r32[32];
    const int HD = 256;
    int h = blockIdx.x, t = threadIdx.x;
    uint32_t pos = st->pos + c;
    qkv += (size_t)c * qkv_stride;
    bool isq = h < H;
    int kh = h - H;
    const float *src = isq ? qkv + h * 2 * HD : qkv + H * 2 * HD + kh * HD;
    float v = src[t];
    float ss = block_sum(v * v, r32);
    v = v * rsqrtf(ss / HD + eps) * (isq ? qn[t] : kn[t]);
    buf[t] = v;
    __syncthreads();
    int half = n_rot / 2;
    float o = v;
    if (t < n_rot) {
        int i = t % half;
        uint32_t rp = vis[0] ? vis[VIS_HDR + 3 * pos + i % 3] : pos;
        float ang = (float)rp * powf(theta, -2.f * i / n_rot), cs, sn;
        sincosf(ang, &sn, &cs);
        o = t < half ? buf[t] * cs - buf[t + half] * sn : buf[t] * cs + buf[t - half] * sn;
    }
    if (isq) q[(size_t)c * H * HD + h * HD + t] = o;
    else {
        size_t base = ((size_t)pos * KV + kh) * HD;
        kv_put(kc + base + t, o);
        kv_put(vc + base + t, qkv[H * 2 * HD + KV * HD + kh * HD + t]);
    }
}
extern "C" __global__ void __launch_bounds__(256) k_qk_rope_cols_v(const State *st, const float *qkv, int qkv_stride, const float *qn,
        const float *kn, float *q, float *kc, float *vc, int H, int KV, int n_rot, float eps, float theta, const uint32_t *vis)
{ qk_rope_cols_v<float>(st, qkv, qkv_stride, qn, kn, q, kc, vc, H, KV, n_rot, eps, theta, blockIdx.y, vis); }
extern "C" __global__ void __launch_bounds__(256) k_qk_rope_cols_hv(const State *st, const float *qkv, int qkv_stride, const float *qn,
        const float *kn, float *q, __half *kc, __half *vc, int H, int KV, int n_rot, float eps, float theta, const uint32_t *vis)
{ qk_rope_cols_v<__half>(st, qkv, qkv_stride, qn, kn, q, kc, vc, H, KV, n_rot, eps, theta, blockIdx.y, vis); }

// after the token embedding of Tc columns (slots st->pos + c): columns whose slot carries an image row get that
// row of the image pool (n floats each, the mmproj's output, already in the trunk's residual basis) instead.
// grid (1, Tc), block 256
extern "C" __global__ void __launch_bounds__(256) k_embed_img_cols(const State *st, const uint32_t *vis, int maxs,
        const float *pool, float *x, int n) {
    if (!vis[0]) return;
    int c = blockIdx.y;
    uint32_t r = vis[VIS_HDR + 3 * maxs + st->pos + c];
    if (!r) return;
    const float4 *src = (const float4 *)(pool + (size_t)(r - 1) * n);
    float4 *dst = (float4 *)(x + (size_t)c * n);
    for (int e = threadIdx.x; e < n / 4; e += blockDim.x) dst[e] = src[e];
}
