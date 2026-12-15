// mmproj_embed: image -> vision-tower embeddings for the no-CUDA Bonsai engine (bonsai_serve IMG rows).
// Runs Prism's mmproj (qwen3vl_merger) through llama.cpp's libmtmd, CPU by default (no VRAM next to
// the engine), and writes the projected rows (n_tokens x n_embd float32, row-major) to a file.
//
//   mmproj_embed TEXT_MODEL.gguf MMPROJ.gguf [--gpu] [--threads N] [--min-tokens N] [--max-tokens N]
//
// The text model is opened mmapped on the CPU and never run (it gives mtmd the embedding width, the M-RoPE position type and
// the image marker tokens; no weights are loaded). Then one request per stdin line:
//   ENC <image path> <output path>
// answered with one line:
//   OK <n_tokens> <nx> <ny> <n_pos> <encode ms> <pre ids|-> <post ids|->
// pre/post: the text tokens mtmd puts around the image chunk (e.g. <|vision_start|> ... <|vision_end|>),
// comma-separated; nx/ny: the merged grid (token i sits at row i / nx, column i % nx).
// Errors: "ERR <message>". QUIT ends. Built against a pinned llama.cpp (build_embed.sh): the mtmd helper API
// changes between releases.
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void quiet_log(enum ggml_log_level level, const char *text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

static std::string ids_str(const llama_token *t, size_t n) {
    if (!n) return "-";
    std::string s;
    for (size_t i = 0; i < n; i++) { if (i) s += ","; s += std::to_string(t[i]); }
    return s;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s TEXT_MODEL.gguf MMPROJ.gguf [--gpu] [--threads N] [--min-tokens N] [--max-tokens N]\n", argv[0]); return 2; }
    bool gpu = false; int threads = 4, min_tok = -1, max_tok = -1;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu")) gpu = true;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--min-tokens") && i + 1 < argc) min_tok = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tok = atoi(argv[++i]);
        else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    llama_log_set(quiet_log, nullptr);
    mtmd_log_set(quiet_log, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    // weights stay mmapped on CPU and are never read (mtmd only needs hparams + vocab)
    mp.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { printf("ERR cannot open text model %s\n", argv[1]); return 1; }
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.n_threads = threads;
    cp.print_timings = false;
    cp.warmup = false;
    if (min_tok > 0) cp.image_min_tokens = min_tok;
    if (max_tok > 0) cp.image_max_tokens = max_tok;
    mtmd_context *ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) { printf("ERR cannot load mmproj %s\n", argv[2]); return 1; }
    if (!mtmd_support_vision(ctx)) { printf("ERR %s has no vision encoder\n", argv[2]); return 1; }
    const int n_embd = llama_model_n_embd_inp(model);
    if (n_embd <= 0) { printf("ERR text model reports no embedding width\n"); return 1; }
    printf("READY n_embd=%d gpu=%d mrope=%d\n", n_embd, gpu ? 1 : 0, mtmd_decode_use_mrope(ctx) ? 1 : 0);
    fflush(stdout);

    char line[8192];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        if (!strncmp(line, "QUIT", 4)) break;
        char in[4096], out[4096];
        if (sscanf(line, "ENC %4095s %4095s", in, out) != 2) { printf("ERR expected: ENC <image> <out>\n"); fflush(stdout); continue; }
        auto t0 = std::chrono::steady_clock::now();
        mtmd_bitmap *bmp = mtmd_helper_bitmap_init_from_file(ctx, in, false, mtmd_helper_init_opt_default()).bitmap;
        if (!bmp) { printf("ERR cannot decode image %s\n", in); fflush(stdout); continue; }
        mtmd_input_chunks *chunks = mtmd_input_chunks_init();
        const char *marker = mtmd_get_marker(ctx);
        mtmd_input_text txt = {};
        txt.text = marker; txt.text_len = strlen(marker); txt.add_special = false; txt.parse_special = true;
        const mtmd_bitmap *bl[1] = { bmp };
        if (mtmd_tokenize(ctx, chunks, &txt, bl, 1) != 0) { printf("ERR tokenize failed\n"); fflush(stdout); mtmd_bitmap_free(bmp); mtmd_input_chunks_free(chunks); continue; }
        std::string pre = "-", post = "-";
        const mtmd_input_chunk *img = nullptr;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
            const mtmd_input_chunk *c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) { img = c; continue; }
            size_t n = 0; const llama_token *t = mtmd_input_chunk_get_tokens_text(c, &n);
            (img ? post : pre) = ids_str(t, n);
        }
        if (!img) { printf("ERR no image chunk\n"); fflush(stdout); mtmd_bitmap_free(bmp); mtmd_input_chunks_free(chunks); continue; }
        if (mtmd_encode_chunk(ctx, img) != 0) { printf("ERR encode failed\n"); fflush(stdout); mtmd_bitmap_free(bmp); mtmd_input_chunks_free(chunks); continue; }
        const size_t nt = mtmd_input_chunk_get_n_tokens(img);
        const mtmd_image_tokens *it = mtmd_input_chunk_get_tokens_image(img);
        // grid from the decoder positions (pos_0 = 0): x = column, y = row
        size_t nx = 0, ny = 0;
        for (size_t i = 0; i < nt; i++) {
            mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(it, 0, i);
            if ((size_t)p.x + 1 > nx) nx = p.x + 1;
            if ((size_t)p.y + 1 > ny) ny = p.y + 1;
        }
        bool grid_ok = nx * ny == nt;
        for (size_t i = 0; grid_ok && i < nt; i++) {
            mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(it, 0, i);
            grid_ok = p.t == 0 && (size_t)p.x == i % nx && (size_t)p.y == i / nx;
        }
        if (!grid_ok) { printf("ERR unexpected image position layout (not a row-major M-RoPE grid)\n"); fflush(stdout); mtmd_bitmap_free(bmp); mtmd_input_chunks_free(chunks); continue; }
        const float *e = mtmd_get_output_embd(ctx);
        FILE *f = fopen(out, "wb");
        bool ok = f && fwrite(e, sizeof(float), nt * (size_t)n_embd, f) == nt * (size_t)n_embd;
        if (f) ok = (fclose(f) == 0) && ok;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) printf("ERR cannot write %s\n", out);
        else printf("OK %zu %zu %zu %d %.1f %s %s\n", nt, nx, ny, (int)mtmd_input_chunk_get_n_pos(img), ms, pre.c_str(), post.c_str());
        fflush(stdout);
        mtmd_bitmap_free(bmp);
        mtmd_input_chunks_free(chunks);
    }
    mtmd_free(ctx);
    llama_model_free(model);
    return 0;
}
