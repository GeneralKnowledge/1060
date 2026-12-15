// dump_attn: run a prompt through llama.cpp (CPU) and save the post-RoPE Q, K and V of every full-attention layer.
// Usage: dump_attn MODEL TOKENS.txt OUTDIR [n_threads]
//   TOKENS.txt: comma-separated token ids. OUTDIR gets L<il>_{q,k,v}.f16 (row-major [tokens][heads][dim]) + meta.txt.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>

#include <algorithm>
#include <cmath>
static std::string method; static int budget = 0; static bool active = false; static int pos = 0; static int warned = 0;
static std::vector<float> kqs; static long kq_nkv = 0;
static long n_selected_total = 0, n_steps = 0;

static bool sparse_cb(ggml_tensor * t, bool ask) {
    if (!active) return false;
    const char * n = t->name;
    bool is_kq = !strncmp(n, "kq-", 3) && !strchr(n, ' ');
    bool is_sm = !strncmp(n, "kq_soft_max-", 12) && !strchr(n, ' ');
    if (!is_kq && !is_sm) return false;
    if (t->ne[1] != 1) return false;   // decode steps only
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_backend_buffer_is_host(t->buffer)) { fprintf(stderr, "unexpected tensor %s\n", n); exit(1); }
    const long nkv = t->ne[0], nh = t->ne[2];
    float * d = (float *) t->data;
    if (is_kq) { kqs.assign(d, d + nkv * nh); kq_nkv = nkv; return true; }
    const long nv = pos + 1;            // cells 0..pos hold positions 0..pos (one fresh sequence)
    if (!warned) { double s = 0, z = 0; for (long j = 0; j < nkv; j++) { if (j < nv) s += d[j]; else z += d[j]; }
        if (std::fabs(s - 1) > 1e-3 || z > 1e-6) { fprintf(stderr, "warning: cell layout assumption off (sum valid %.4f, beyond %.4g)\n", s, z); } warned = 1; }
    const long nb = nv / 4, kb = std::min<long>(nb, budget / 4);
    if (kb >= nb) return true;           // budget covers everything
    // per-group variants ("_g"): each KV head (4 query heads) gets its own selection; "_s": block 0 (sink) and the last
    // 64 tokens are always kept, inside the budget
    const bool per_group = method.size() > 2 && method.find("_g") != std::string::npos;
    const bool sinkloc = method.find("_gs") != std::string::npos || method.find("_s") == method.size() - 2;
    const std::string base = method.substr(0, method.find('_'));
    const long ng = per_group ? 4 : 1, hpg = nh / ng;
    std::vector<char> keep((size_t) ng * nv, 0);
    for (long g = 0; g < ng; g++) {
        std::vector<double> sc(nb, 0.0);
        for (long h = g * hpg; h < (g + 1) * hpg; h++) {
            if (base == "oracle") { const float * p = d + h * nkv; for (long b = 0; b < nb; b++) sc[b] += p[b*4] + p[b*4+1] + p[b*4+2] + p[b*4+3]; }
            else if (base == "meansm" || base == "meank") {
                if (kq_nkv != nkv) { fprintf(stderr, "kq stash mismatch\n"); exit(1); }
                const float * sv = kqs.data() + h * nkv; double mx = -1e30; std::vector<double> m(nb);
                for (long b = 0; b < nb; b++) { m[b] = (sv[b*4] + sv[b*4+1] + sv[b*4+2] + sv[b*4+3]) / 4.0 / 16.0; mx = std::max(mx, m[b]); }
                if (base == "meank") { for (long b = 0; b < nb; b++) sc[b] += std::max(0.0, m[b]); }
                else { double z = 0; for (long b = 0; b < nb; b++) z += std::exp(m[b] - mx); for (long b = 0; b < nb; b++) sc[b] += std::exp(m[b] - mx) / z; }
            } else if (base == "recent") { for (long b = 0; b < nb; b++) sc[b] = b; }
            else { fprintf(stderr, "unknown method %s\n", method.c_str()); exit(1); }
        }
        long kbg = kb;
        if (sinkloc) { sc[0] = 1e300; long loc = std::min<long>(16, nb); for (long b = nb - loc; b < nb; b++) sc[b] = 1e300; }
        std::vector<long> idx(nb); for (long b = 0; b < nb; b++) idx[b] = b;
        std::nth_element(idx.begin(), idx.begin() + kbg, idx.end(), [&](long x, long y) { return sc[x] > sc[y]; });
        char * kp = keep.data() + g * nv;
        for (long i = 0; i < kbg; i++) for (int j = 0; j < 4; j++) kp[idx[i] * 4 + j] = 1;
        for (long j = nb * 4; j < nv; j++) kp[j] = 1;
    }
    for (long h = 0; h < nh; h++) {
        const char * kp = keep.data() + (h / hpg) * nv;
        float * p = d + h * nkv; double s = 0;
        for (long j = 0; j < nv; j++) { if (!kp[j]) p[j] = 0; s += p[j]; }
        if (s > 0) for (long j = 0; j < nv; j++) p[j] /= s;
    }
    n_selected_total += kb * 4; n_steps++;
    return true;
}


static bool dumping = true;
static std::string outdir;
static std::map<std::string, FILE*> files;
static std::map<std::string, std::vector<long>> shapes;
static std::vector<uint8_t> buf;

static bool want(const ggml_tensor * t, std::string & key) {
    const char * n = t->name;
    if (strchr(n, ' ')) return false;   // views/reshapes carry a suffix
    // post-RoPE Q = "Qcur-il" (ROPE), post-RoPE K = "k_cache_in-il" (ROPE), V = "Vcur-il" (3-D RESHAPE)
    if (!strncmp(n, "Qcur-", 5) && t->op == GGML_OP_ROPE) { key = std::string("L") + (n + 5) + "_q"; return true; }
    if (!strncmp(n, "k_cache_in-", 11) && t->op == GGML_OP_ROPE) { key = std::string("L") + (n + 11) + "_k"; return true; }
    if (!strncmp(n, "Vcur-", 5) && t->op == GGML_OP_RESHAPE && t->ne[0] == 256) { key = std::string("L") + (n + 5) + "_v"; return true; }
    if (getenv("DUMP_KQV") && !strncmp(n, "kqv-", 4) && t->op == GGML_OP_MUL_MAT) { key = std::string("L") + (n + 4) + "_o"; return true; }
    return false;
}

static bool cb(ggml_tensor * t, bool ask, void *) {
    if (active) return sparse_cb(t, ask);
    std::string key;
    if (!dumping || !want(t, key)) return false;
    if (ask) return true;
    const long n = ggml_nelements(t);
    std::vector<float> f(n);
    if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_backend_buffer_is_host(t->buffer)) {
        memcpy(f.data(), t->data, n * 4);
    } else {
        // generic: copy raw then convert row by row (handles non-contiguous views via nb strides)
        buf.resize(ggml_nbytes(t)); ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        long i = 0;
        for (long i3 = 0; i3 < t->ne[3]; i3++) for (long i2 = 0; i2 < t->ne[2]; i2++) for (long i1 = 0; i1 < t->ne[1]; i1++)
            for (long i0 = 0; i0 < t->ne[0]; i0++) {
                const uint8_t * p = buf.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                if (t->type == GGML_TYPE_F32) f[i++] = *(const float *) p;
                else if (t->type == GGML_TYPE_F16) f[i++] = ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
                else { fprintf(stderr, "type %d unsupported for %s\n", t->type, t->name); exit(1); }
            }
    }
    std::vector<ggml_fp16_t> h(n);
    for (long i = 0; i < n; i++) h[i] = ggml_fp32_to_fp16(f[i]);
    FILE *& fp = files[key];
    if (!fp) { fp = fopen((outdir + "/" + key + ".f16").c_str(), "wb"); shapes[key] = {t->ne[0], t->ne[1]}; }
    fwrite(h.data(), 2, n, fp);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: dump_attn MODEL TOKENS.txt OUTDIR [threads]\n"); return 1; }
    outdir = argv[3];
    int nth = argc > 4 ? atoi(argv[4]) : 4;
    int ngen = argc > 5 ? atoi(argv[5]) : 0;   // greedy dense continuation, its steps dumped too
    std::ifstream in(argv[2]); std::stringstream ss; ss << in.rdbuf();
    std::vector<llama_token> toks; std::string s; std::stringstream ts(ss.str());
    while (std::getline(ts, s, ',')) if (!s.empty()) toks.push_back(atoi(s.c_str()));
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = toks.size() + ngen + 16; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = nth; cp.n_threads_batch = nth;
    cp.cb_eval = cb; cp.cb_eval_user_data = nullptr;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    // SPARSE_FROM=q: dense prefill up to q, state saved there; sparse configs then feed toks[q..] one token at a time
    const size_t qs = getenv("SPARSE_FROM") ? (size_t) atoi(getenv("SPARSE_FROM")) : toks.size();
    if (getenv("SKIP_DUMP") && *getenv("SKIP_DUMP")) dumping = false;
    std::vector<uint8_t> st;
    for (size_t i = 0; i < toks.size(); ) {
        size_t lim = i < qs ? qs : toks.size();
        int n = std::min<size_t>(512, lim - i);
        llama_batch b = llama_batch_get_one(toks.data() + i, n);
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at %zu\n", i); return 1; }
        i += n;
        if (i == qs) { st.resize(llama_state_seq_get_size(ctx, 0)); llama_state_seq_get_data(ctx, st.data(), st.size(), 0); }
        fprintf(stderr, "\r%zu/%zu", i, toks.size());
    }
    fprintf(stderr, "\n");
    const llama_vocab * vocab0 = llama_model_get_vocab(model);
    std::vector<float> last(llama_get_logits_ith(ctx, -1), llama_get_logits_ith(ctx, -1) + llama_vocab_n_tokens(vocab0));
    std::vector<llama_token> gen;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    for (int g = 0; g < ngen; g++) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        int best = 0; for (int j = 1; j < nv; j++) if (lg[j] > lg[best]) best = j;
        gen.push_back(best);
        if (llama_vocab_is_eog(vocab, best)) break;
        llama_batch b = llama_batch_get_one(&gen.back(), 1);
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed (gen)\n"); return 1; }
    }
    { FILE * gf = fopen((outdir + "/gen.txt").c_str(), "w"); for (size_t i = 0; i < gen.size(); i++) fprintf(gf, i ? ",%d" : "%d", gen[i]); fclose(gf); }
    // sparse decode configs (no dumping): SPARSE_CFGS="oracle:512 meansm:2048 ..."
    if (getenv("SPARSE_CFGS")) {
        dumping = false;
        FILE * so = fopen((outdir + "/sparse.jsonl").c_str(), "w");
        std::stringstream cs(getenv("SPARSE_CFGS")); std::string cfg;
        while (cs >> cfg) {
            if (cfg == "dense") { method = "dense"; budget = 0; } else { auto k = cfg.find(':'); method = cfg.substr(0, k); budget = atoi(cfg.c_str() + k + 1); }
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
            llama_state_seq_set_data(ctx, st.data(), st.size(), 0);
            n_steps = 0; warned = 0;
            std::vector<llama_token> g2; const float * lg = last.data();
            active = method != "dense";
            for (size_t i = qs; i < toks.size(); i++) {   // question tail, one token at a time (sparse when active)
                pos = i;
                if (llama_decode(ctx, llama_batch_get_one(&toks[i], 1))) { fprintf(stderr, "tail decode failed\n"); return 1; }
                lg = llama_get_logits_ith(ctx, -1);
            }
            for (int g = 0; g < ngen; g++) {
                int best = 0; for (int j = 1; j < nv; j++) if (lg[j] > lg[best]) best = j;
                g2.push_back(best);
                if (llama_vocab_is_eog(vocab, best)) break;
                pos = toks.size() + g;   // position of the token being fed
                if (llama_decode(ctx, llama_batch_get_one(&g2.back(), 1))) { fprintf(stderr, "decode failed\n"); return 1; }
                lg = llama_get_logits_ith(ctx, -1);
            }
            active = false;
            fprintf(so, "{\"cfg\": \"%s\", \"ids\": [", cfg.c_str());
            for (size_t i = 0; i < g2.size(); i++) fprintf(so, i ? ",%d" : "%d", g2[i]);
            fprintf(so, "], \"sparse_layer_steps\": %ld}\n", n_steps); fflush(so);
            fprintf(stderr, "sparse %s: %zu tokens\n", cfg.c_str(), g2.size());
        }
        fclose(so);
    }
    FILE * m = fopen((outdir + "/meta.txt").c_str(), "w");
    fprintf(m, "tokens %zu\ngen %zu\n", toks.size(), gen.size());
    for (auto & kv : shapes) { fprintf(m, "%s %ld %ld\n", kv.first.c_str(), kv.second[0], kv.second[1]); fclose(files[kv.first]); }
    fclose(m);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
