// moestat: activation statistics of a MoE model for training-free compression (C1c, 1060 repo, experiments/distil-q4/direct)
// usage: llama-moestat -m model.gguf -f samples.txt -c 2048 -o out.bin [--cov-layers 0,2,3,...]
//   samples.txt: samples separated by a line "<<<END>>>"; each sample is tokenized and evaluated alone (memory cleared).
// Per layer it accumulates (double): routed counts, sum of normalised gate g, REAP sum g*||f||, sum ||f||, sum softmax prob,
// co-selection counts and summed output cosine of co-selected expert pairs, layer in/out cosine of the stream mean,
// and the FFN-input second moment X^T X for the chosen layers.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static const int NE = 256, NL = 40, H = 2048;

struct LayerAcc {
    std::vector<double> cnt, gsum, reap, fnorm, psum, co, cocos;
    double ntok = 0, lcos = 0, lrel = 0, lcnt = 0;
    std::vector<double> cov; double covn = 0;
    std::vector<float> w;   // gate weights of the current ubatch [n_used * n_tokens]
    std::vector<float> lastmean; // stream mean of l_last for the current ubatch
    LayerAcc() : cnt(NE), gsum(NE), reap(NE), fnorm(NE), psum(NE), co(NE*NE), cocos(NE*NE) {}
};

struct State {
    std::vector<LayerAcc> L = std::vector<LayerAcc>(NL);
    std::vector<float> initmean;
    std::set<int> covl;
    std::vector<char> buf;
};

static std::vector<float> to_f32(const ggml_tensor * t, std::vector<char> & buf) {
    size_t nb = ggml_nbytes(t);
    buf.resize(nb);
    ggml_backend_tensor_get(t, buf.data(), 0, nb);
    std::vector<float> out(ggml_nelements(t));
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
    for (int64_t i1 = 0; i1 < t->ne[1]; i1++) for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
        const char * p = buf.data() + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
        if (t->type == GGML_TYPE_F32) out[k++] = *(const float *)p;
        else if (t->type == GGML_TYPE_I32) out[k++] = (float)*(const int32_t *)p;
        else if (t->type == GGML_TYPE_F16) out[k++] = ggml_fp16_to_fp32(*(const ggml_fp16_t *)p);
        else { fprintf(stderr, "unsupported type %s for %s\n", ggml_type_name(t->type), t->name); exit(1); }
    }
    return out;
}

static int layer_of(const std::string & name, const std::string & prefix) {
    if (name.rfind(prefix, 0) != 0) return -2;
    return atoi(name.c_str() + prefix.size());
}
static int blk_of(const char * wname) { // blk.N.xxx
    if (strncmp(wname, "blk.", 4) != 0) return -1;
    return atoi(wname + 4);
}

static void stream_mean(const std::vector<float> & x, int64_t hc, int64_t nt, std::vector<float> & m) {
    m.assign(H * nt, 0.f);
    for (int64_t t = 0; t < nt; t++) for (int64_t c = 0; c < hc; c++) for (int64_t i = 0; i < H; i++)
        m[t*H + i] += x[(t*hc + c)*H + i] / hc;
}

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    State & S = *(State *) ud;
    std::string name = t->name;
    const bool mmid = t->op == GGML_OP_MUL_MAT_ID;
    if (ask) {
        if (mmid) return true;
        return name.rfind("ffn_moe_weights_norm-", 0) == 0 ||
               name.rfind("l_last-", 0) == 0 || name == "hc_init";
    }
    if (name == "hc_init") {
        auto x = to_f32(t, S.buf); stream_mean(x, t->ne[1], t->ne[2], S.initmean); return true;
    }
    int il;
    if ((il = layer_of(name, "l_last-")) >= 0 && il < NL) {
        auto x = to_f32(t, S.buf); std::vector<float> m; stream_mean(x, t->ne[1], t->ne[2], m);
        const std::vector<float> & prev = il == 0 ? S.initmean : S.L[il-1].lastmean;
        if (prev.size() == m.size()) {
            int64_t nt = t->ne[2];
            for (int64_t k = 0; k < nt; k++) {
                double d = 0, a = 0, b = 0, r = 0;
                for (int i = 0; i < H; i++) { double p = prev[k*H+i], q = m[k*H+i]; d += p*q; a += p*p; b += q*q; r += (q-p)*(q-p); }
                S.L[il].lcos += d / (sqrt(a*b) + 1e-30); S.L[il].lrel += sqrt(r / (a + 1e-30)); S.L[il].lcnt += 1;
            }
        }
        S.L[il].lastmean.swap(m);
        return true;
    }
    if ((il = layer_of(name, "ffn_moe_weights_norm-")) >= 0 && il < NL) { S.L[il].w = to_f32(t, S.buf); return true; }
    if ((il = layer_of(name, "ffn_moe_probs-")) >= 0 && il < NL) {
        auto p = to_f32(t, S.buf); int64_t nt = t->ne[1];
        for (int64_t k = 0; k < nt; k++) for (int e = 0; e < NE; e++) S.L[il].psum[e] += p[k*NE + e];
        S.L[il].ntok += nt;
        return true;
    }
    if (mmid) {
        const ggml_tensor * w = t->src[0]; il = blk_of(w->name);
        if (il < 0 || il >= NL) return true;
        std::string wn = w->name;
        LayerAcc & A = S.L[il];
        if (wn.find("ffn_gate_up_exps") != std::string::npos || wn.find("ffn_up_exps") != std::string::npos) {
            if (S.covl.count(il)) {
                const ggml_tensor * x = t->src[1];
                auto X = to_f32(x, S.buf); int64_t nt = x->ne[2];
                if (A.cov.empty()) A.cov.assign((size_t)H*H, 0.0);
                for (int64_t k = 0; k < nt; k++) {
                    const float * v = &X[k * x->ne[0] * x->ne[1]];
                    for (int i = 0; i < H; i++) { double vi = v[i]; double * row = &A.cov[(size_t)i*H]; for (int j = i; j < H; j++) row[j] += vi * v[j]; }
                }
                A.covn += nt;
            }
            return true;
        }
        if (wn.find("ffn_down_exps") == std::string::npos) return true;
        auto ids = to_f32(t->src[2], S.buf);
        auto F = to_f32(t, S.buf); // [H, n_used, nt]
        int64_t nu = t->ne[1], nt = t->ne[2];
        if ((int64_t)A.w.size() != nu * nt) { fprintf(stderr, "layer %d: weights %zu vs %lld\n", il, A.w.size(), (long long)(nu*nt)); return true; }
        std::vector<double> nrm(nu);
        for (int64_t k = 0; k < nt; k++) {
            for (int64_t j = 0; j < nu; j++) {
                const float * f = &F[(k*nu + j)*H]; double s = 0; for (int i = 0; i < H; i++) s += (double)f[i]*f[i];
                nrm[j] = sqrt(s); int e = (int) ids[k*nu + j]; double g = A.w[k*nu + j];
                A.cnt[e] += 1; A.gsum[e] += g; A.reap[e] += g * nrm[j]; A.fnorm[e] += nrm[j];
            }
            for (int64_t a = 0; a < nu; a++) for (int64_t b = a+1; b < nu; b++) {
                const float * fa = &F[(k*nu + a)*H]; const float * fb = &F[(k*nu + b)*H]; double d = 0;
                for (int i = 0; i < H; i++) d += (double)fa[i]*fb[i];
                double c = d / (nrm[a]*nrm[b] + 1e-30);
                int ea = (int) ids[k*nu + a], eb = (int) ids[k*nu + b];
                A.co[ea*NE + eb] += 1; A.co[eb*NE + ea] += 1; A.cocos[ea*NE + eb] += c; A.cocos[eb*NE + ea] += c;
            }
        }
        return true;
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    State S;
    std::string outp = "moestat.bin", covs = "0,2,3,10,19,20,30,39";
    // strip our own args before common parsing
    std::vector<char *> av;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--out-stats") && i + 1 < argc) { outp = argv[++i]; continue; }
        if (!strcmp(argv[i], "--cov-layers") && i + 1 < argc) { covs = argv[++i]; continue; }
        av.push_back(argv[i]);
    }
    { std::stringstream ss(covs); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) S.covl.insert(atoi(x.c_str())); }
    common_params params;
    common_init();
    if (!common_params_parse((int)av.size(), av.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    params.cb_eval = cb; params.cb_eval_user_data = &S; params.warmup = false;
    auto init = common_init_from_params(params);
    auto * model = init->model(); auto * ctx = init->context();
    if (!model || !ctx) { LOG_ERR("init failed\n"); return 1; }
    std::ifstream in(params.prompt_file);
    std::stringstream all; all << in.rdbuf();
    std::string text = all.str(), sep = "\n<<<END>>>\n";
    std::vector<std::string> samples; size_t p = 0;
    while (p < text.size()) { size_t q = text.find(sep, p); if (q == std::string::npos) q = text.size(); if (q > p) samples.push_back(text.substr(p, q - p)); p = q + sep.size(); }
    const int nctx = llama_n_ctx(ctx);
    double total = 0; int done = 0;
    auto t0 = ggml_time_us();
    for (auto & s : samples) {
        auto toks = common_tokenize(ctx, s, true, true);
        if ((int)toks.size() > nctx) toks.resize(nctx);
        if (toks.size() < 8) continue;
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t i = 0; i < toks.size(); i += params.n_batch) {
            size_t n = std::min((size_t)params.n_batch, toks.size() - i);
            common_batch b = common_batch_get_one(ctx, toks.data() + i, (int32_t)n);
            for (int32_t j = 0; j < b.size(); j++) b.set_output(j, true); // all rows, so the last layer sees every token
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { LOG_ERR("decode failed\n"); return 1; }
        }
        total += toks.size(); done++;
        fprintf(stderr, "sample %d/%zu tokens %.0f  %.1f tok/s\n", done, samples.size(), total, total / ((ggml_time_us() - t0) / 1e6));
    }
    FILE * f = fopen(outp.c_str(), "wb");
    int32_t hdr[4] = {NL, NE, H, (int32_t)S.covl.size()}; fwrite(hdr, 4, 4, f);
    for (int l = 0; l < NL; l++) {
        auto & A = S.L[l];
        double sc[6] = {A.ntok, A.lcos, A.lrel, A.lcnt, A.covn, (double)l}; fwrite(sc, 8, 6, f);
        for (auto * v : {&A.cnt, &A.gsum, &A.reap, &A.fnorm, &A.psum, &A.co, &A.cocos}) fwrite(v->data(), 8, v->size(), f);
    }
    for (int l : S.covl) { int32_t li = l; fwrite(&li, 4, 1, f); auto & c = S.L[l].cov; if (c.empty()) c.assign((size_t)H*H, 0.0); fwrite(c.data(), 8, c.size(), f); }
    fclose(f);
    fprintf(stderr, "wrote %s (%d samples, %.0f tokens)\n", outp.c_str(), done, total);
    return 0;
}
