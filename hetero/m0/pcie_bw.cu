// M0 host<->device transfer bandwidth on the GTX 1060 (PCIe), plus on-card copy bandwidth.
//
// Measures, for transfer sizes from 64 KiB to 256 MiB:
//   h2d/d2h with pageable memory (malloc), pinned memory (cudaHostAlloc), and
//   pinned + 2 streams double-buffered (what a layer/expert prefetcher would do),
//   plus device-to-device copy (a proxy for the VRAM bandwidth a weight read can get).
// Uses the CUDA runtime only (no kernels), so it builds with the laptop's CUDA 12.0:
//   /usr/lib/nvidia-cuda-toolkit/bin/nvcc -ccbin g++-12 -O2 -arch=sm_61 -o pcie_bw pcie_bw.cu
// Output: one JSON object per line.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static float time_it(void (*fn)(void *), void *ctx, int reps) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> t;
    fn(ctx);  // warm-up
    CK(cudaDeviceSynchronize());
    for (int r = 0; r < reps; r++) {
        CK(cudaEventRecord(a));
        fn(ctx);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return t[t.size() / 2];
}

struct Ctx { void *dst, *src; size_t n; cudaMemcpyKind kind; cudaStream_t s[2]; };

static void plain(void *p) { Ctx *c = (Ctx *)p; CK(cudaMemcpy(c->dst, c->src, c->n, c->kind)); }
static void dbuf(void *p) {
    // split into 4 MiB chunks alternating over two streams: overlap of submission + DMA
    Ctx *c = (Ctx *)p;
    size_t chunk = 4 << 20, off = 0; int i = 0;
    while (off < c->n) {
        size_t m = std::min(chunk, c->n - off);
        CK(cudaMemcpyAsync((char *)c->dst + off, (char *)c->src + off, m, c->kind, c->s[i++ & 1]));
        off += m;
    }
    CK(cudaStreamSynchronize(c->s[0])); CK(cudaStreamSynchronize(c->s[1]));
}

int main(int argc, char **argv) {
    size_t max_mib = argc > 1 ? atoi(argv[1]) : 256;
    int reps = argc > 2 ? atoi(argv[2]) : 7;
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("{\"bench\":\"device\",\"name\":\"%s\",\"sm\":\"%d.%d\",\"vram_mib\":%zu,\"async_engines\":%d}\n",
           prop.name, prop.major, prop.minor, prop.totalGlobalMem >> 20, prop.asyncEngineCount);
    size_t maxn = max_mib << 20;
    void *dev, *dev2, *pinned, *pageable;
    CK(cudaMalloc(&dev, maxn)); CK(cudaMalloc(&dev2, maxn));
    CK(cudaHostAlloc(&pinned, maxn, cudaHostAllocDefault));
    pageable = malloc(maxn); memset(pageable, 1, maxn); memset(pinned, 1, maxn);
    Ctx c; CK(cudaStreamCreate(&c.s[0])); CK(cudaStreamCreate(&c.s[1]));
    for (size_t n = 64 << 10; n <= maxn; n *= 4) {
        struct { const char *name; void *dst, *src; cudaMemcpyKind k; void (*fn)(void *); } cases[] = {
            {"h2d_pageable", dev, pageable, cudaMemcpyHostToDevice, plain},
            {"h2d_pinned", dev, pinned, cudaMemcpyHostToDevice, plain},
            {"h2d_pinned_2stream", dev, pinned, cudaMemcpyHostToDevice, dbuf},
            {"d2h_pageable", pageable, dev, cudaMemcpyDeviceToHost, plain},
            {"d2h_pinned", pinned, dev, cudaMemcpyDeviceToHost, plain},
            {"d2d", dev2, dev, cudaMemcpyDeviceToDevice, plain},
        };
        for (auto &k : cases) {
            c.dst = k.dst; c.src = k.src; c.n = n; c.kind = k.k;
            float ms = time_it(k.fn, &c, reps);
            double gbs = (k.k == cudaMemcpyDeviceToDevice ? 2.0 : 1.0) * n / (ms * 1e-3) / 1e9;
            printf("{\"bench\":\"pcie\",\"case\":\"%s\",\"bytes\":%zu,\"median_ms\":%.4f,\"gbs\":%.2f}\n",
                   k.name, n, ms, gbs);
            fflush(stdout);
        }
    }
    // Full-duplex: H2D and D2H at once on separate streams (only helps with 2 copy engines).
    {
        size_t n = std::min(maxn / 2, (size_t)64 << 20);
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a));
        for (int r = 0; r < reps; r++) {
            CK(cudaMemcpyAsync(dev, pinned, n, cudaMemcpyHostToDevice, c.s[0]));
            CK(cudaMemcpyAsync((char *)pinned + n, dev2, n, cudaMemcpyDeviceToHost, c.s[1]));
        }
        CK(cudaDeviceSynchronize()); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        printf("{\"bench\":\"pcie\",\"case\":\"duplex_total\",\"bytes\":%zu,\"median_ms\":%.4f,\"gbs\":%.2f}\n",
               n * 2 * reps, ms, 2.0 * n * reps / (ms * 1e-3) / 1e9);
    }
    return 0;
}
