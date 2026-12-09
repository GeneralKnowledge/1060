// Time one PTQ1_0 tensor through the llama.cpp fork's own mul_mat, on the GPU.
//
// Loads the tensor's bytes from the GGUF, uploads them unchanged, and runs
// ggml_mul_mat(W, X) for each batch size: batch 1 is decode (MMVQ in the
// CUDA backend), larger batches are prefill (MMQ). Activations are quantised
// to Q8_1 inside the kernel, so the output is compared with an fp64 CPU
// product of the dequantised weights to show the kernel's own error.
//
// Build against the fork's build tree (see README.md):
//   g++ -O2 -std=c++17 ptq1_0_bench.cpp -I$LLAMA/ggml/include
//       -L$LLAMA/build/bin -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o ptq1_0_bench

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::vector<int> parse_list(const std::string & s) {
    std::vector<int> v;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        v.push_back(std::stoi(s.substr(p, q - p)));
        p = q + 1;
    }
    return v;
}

int main(int argc, char ** argv) {
    std::string model, tensor;
    std::vector<int> batches = {1, 4, 8, 512};
    int iters = 200;
    bool cpu = false, check = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--model") model = next();
        else if (a == "--tensor") tensor = next();
        else if (a == "--batch") batches = parse_list(next());
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--cpu") cpu = true;
        else if (a == "--no-check") check = false;
        else { fprintf(stderr, "usage: %s --model m.gguf --tensor name [--batch 1,4,8,512] [--iters N] [--cpu] [--no-check]\n", argv[0]); return 2; }
    }
    if (model.empty() || tensor.empty()) { fprintf(stderr, "--model and --tensor are required\n"); return 2; }

    // Metadata only; the fork translates the public PTQ1_0 id to its runtime type.
    ggml_context * meta = nullptr;
    gguf_init_params gp = {/*no_alloc*/ true, /*ctx*/ &meta};
    gguf_context * g = gguf_init_from_file(model.c_str(), gp);
    if (!g) { fprintf(stderr, "cannot read %s\n", model.c_str()); return 1; }
    const int64_t tid = gguf_find_tensor(g, tensor.c_str());
    if (tid < 0) { fprintf(stderr, "tensor %s not found\n", tensor.c_str()); return 1; }
    ggml_tensor * src = ggml_get_tensor(meta, tensor.c_str());
    const ggml_type type = src->type;
    const int64_t K = src->ne[0], M = src->ne[1];
    const size_t nbytes = ggml_nbytes(src);
    if (std::string(ggml_type_name(type)).find("ptq1") == std::string::npos)
        fprintf(stderr, "warning: %s is %s, not PTQ1_0\n", tensor.c_str(), ggml_type_name(type));

    std::vector<uint8_t> wdata(nbytes);
    {
        FILE * f = fopen(model.c_str(), "rb");
        if (!f) { perror(model.c_str()); return 1; }
        const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tid);
        if (fseeko(f, (off_t)off, SEEK_SET) != 0 || fread(wdata.data(), 1, nbytes, f) != nbytes) {
            fprintf(stderr, "short read\n");
            return 1;
        }
        fclose(f);
    }
    fprintf(stderr, "%s: %s, %lld x %lld (out x in), %.2f MB, %.3f BPW\n", tensor.c_str(), ggml_type_name(type),
            (long long)M, (long long)K, nbytes / 1e6, nbytes * 8.0 / (double)(M * K));

    ggml_backend_load_all();
    ggml_backend_t be = cpu ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)
                            : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!be) { fprintf(stderr, "no %s backend\n", cpu ? "CPU" : "GPU"); return 1; }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    const std::string devname = dev ? ggml_backend_dev_description(dev) : ggml_backend_name(be);
    fprintf(stderr, "backend %s (%s)\n", ggml_backend_name(be), devname.c_str());

    // fp64 reference needs dequantised weights.
    std::vector<float> wf;
    if (check) {
        const auto * tr = ggml_get_type_traits(type);
        if (!tr->to_float) { fprintf(stderr, "no to_float for %s\n", ggml_type_name(type)); return 1; }
        wf.resize((size_t)M * K);
        for (int64_t r = 0; r < M; ++r) tr->to_float(wdata.data() + r * ggml_row_size(type, K), wf.data() + r * K, K);
    }

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int nb : batches) {
        ggml_init_params ip = {/*mem_size*/ 4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, /*no_alloc*/ true};
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * W = ggml_new_tensor_2d(ctx, type, K, M);
        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, nb);
        ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, Y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) { fprintf(stderr, "allocation failed for batch %d\n", nb); return 1; }
        ggml_backend_tensor_set(W, wdata.data(), 0, nbytes);
        std::vector<float> hx((size_t)K * nb);
        for (auto & v : hx) v = nd(rng);
        ggml_backend_tensor_set(X, hx.data(), 0, hx.size() * 4);

        for (int i = 0; i < 10; ++i) ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        const int n = nb >= 256 ? std::max(10, iters / 10) : iters;
        std::vector<double> runs;
        for (int rep = 0; rep < 5; ++rep) {
            const int per = std::max(1, n / 5);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < per; ++i) ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
            auto t1 = std::chrono::steady_clock::now();
            runs.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / per);
        }
        std::sort(runs.begin(), runs.end());

        double err = NAN;
        if (check) {
            std::vector<float> hy((size_t)M * nb);
            ggml_backend_tensor_get(Y, hy.data(), 0, hy.size() * 4);
            double num = 0, den = 0;
            const int cols = std::min(nb, 8);  // fp64 reference on up to 8 columns
            for (int b = 0; b < cols; ++b)
                for (int64_t r = 0; r < M; ++r) {
                    double acc = 0;
                    const float * wr = wf.data() + r * K;
                    const float * xb = hx.data() + (size_t)b * K;
                    for (int64_t k = 0; k < K; ++k) acc += (double)wr[k] * xb[k];
                    const double d = hy[(size_t)b * M + r] - acc;
                    num += d * d;
                    den += acc * acc;
                }
            err = std::sqrt(num / std::max(den, 1e-300));
        }
        printf("{\"tool\": \"ptq1_0_bench\", \"kernel\": \"ptq1_0-%s\", \"source\": \"%s\", \"out\": %lld, \"in\": %lld, "
               "\"batch\": %d, \"us_median\": %.2f, \"weight_bytes\": %zu, \"buffer_bytes\": %zu, \"rel_err\": %.3e, "
               "\"device\": \"%s\"}\n",
               ggml_backend_name(be), tensor.c_str(), (long long)M, (long long)K, nb, runs[2], nbytes,
               ggml_backend_buffer_get_size(buf), err, devname.c_str());
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
    gguf_free(g);
    ggml_free(meta);
    return 0;
}
