// ptq1_upload.h - PTQ1_0 (27B) weight upload shared by bonsai_pascal.c and bonsai_serve.c: packed VRAM arenas
// sized by a plan of the model's PTQ1_0 matrices, the host repack (ptq1_repack.h), the embedding table in host
// RAM, and the VRAM reconciliation table (user rule 2026-12-06: every 27B report ends with it).
// Include after mat_t, BYTES, STG_SIZE, copy_to_gpu, light_upload.h and ptq1_repack.h.
#pragma once
static u32 WT __attribute__((unused)) = 42;   // the model's matmul weight type: 42 = Q2_0, 143 = PTQ1_0
#define ARENA_MAX 64
static struct { u64 va, size, used; } ARENA[ARENA_MAX]; static int NARENA;
// ARENA_PLAN: bytes the arenas will hold in total (sum of the model's PTQ1_0 matrices, set before the upload).
// A new arena is then no bigger than what is still to come (2026-12-06 laptop: fixed 512 MiB arenas left
// 292 MiB unused at the end, which is what made batched prefill and the fork's MTP graft run out of VRAM).
static u64 ARENA_PLAN, ARENA_REQ, ARENA_ALIGN;   // ARENA_ALIGN: bytes lost to the 256-byte rounding of each matrix
static u64 arena_alloc(u64 n) {
    ARENA_ALIGN += ((n + 255) & ~255ull) - n;
    n = (n + 255) & ~255ull;
    ARENA_REQ += n;
    for (int i = 0; i < NARENA; i++) if (ARENA[i].size - ARENA[i].used >= n) { u64 va = ARENA[i].va + ARENA[i].used; ARENA[i].used += n; return va; }
    if (NARENA == ARENA_MAX) DIE("arena: too many chunks");
    u64 mb = getenv("BONSAI_ARENA_MB") ? strtoull(getenv("BONSAI_ARENA_MB"), NULL, 10) : 512, size = mb << 20;
    if (ARENA_PLAN && !getenv("BONSAI_ARENA_MB")) {
        u64 left = ARENA_PLAN > ARENA_REQ - n ? ARENA_PLAN - (ARENA_REQ - n) : 0;   // still to come, this one included
        left += 4u << 20;                                                          // a little room for first-fit gaps
        if (left < size) size = left;
    }
    if (size < n) size = n;
    size = (size + 0x1fffff) & ~0x1fffffull;
    u64 va = gpu_alloc(size, 0, 0, 0, 0, NULL);
    if (!va && size > n) { size = (n + 0x1fffff) & ~0x1fffffull; va = gpu_alloc(size, 0, 0, 0, 0, NULL); }   // the last free VRAM
    if (!va) DIE("vram arena alloc of %llu MiB failed (%d arenas, %llu MiB so far)", (unsigned long long)(size >> 20), NARENA,
                 (unsigned long long)(({ u64 t = 0; for (int i = 0; i < NARENA; i++) t += ARENA[i].size; t; }) >> 20));
    ARENA[NARENA].va = va; ARENA[NARENA].size = size; ARENA[NARENA].used = n; NARENA++;
    return va;
}
static u64 ptq1_alloc(u32 rows, u32 K) {   // a PTQ1_0 matrix in the arenas (mat_t.qs; d unused)
    if (K % 512 || K > 20480) DIE("PTQ1_0 matrix K %u: need a multiple of 512, <= 20480", K);
    BYTES += (u64)rows * (K / 128) * PTQ1_BLOCK_BYTES;
    return arena_alloc((u64)rows * (K / 128) * PTQ1_BLOCK_BYTES);
}
// nvidia-smi query of the GPU this engine runs on: NVP_GPU=n (RM's list, PCI bus order, the same order
// nvidia-smi uses), GPU 0 by default. Before v10 this always read GPU 0, so an engine on the second T4 sized
// its paged K/V pool from GPU 0's free memory and the allocation failed (status 0x51).
static double smi_query_mib(const char *field) {
    const char *g = getenv("NVP_GPU"); char cmd[192];
    snprintf(cmd, sizeof cmd, "nvidia-smi --query-gpu=%s --format=csv,noheader,nounits -i %d 2>/dev/null", field, g ? atoi(g) : 0);
    FILE *f = popen(cmd, "r"); double v = -1;
    if (f) { if (fscanf(f, "%lf", &v) != 1) v = -1; pclose(f); }
    return v;
}
static double smi_used_mib(void) { return smi_query_mib("memory.used"); }    // includes our no-libcuda process; -1 if unavailable
// "total" = used + free, so total - used is what can still be allocated. nvidia-smi's memory.total also
// counts memory the driver reserves (ECC, firmware: hundreds of MiB on a T4), which is neither used nor free;
// sizing from memory.total - memory.used overshot by that much on Kaggle (v10 u_shatt vram alloc failure).
static double smi_total_mib(void) { double u = smi_query_mib("memory.used"), f = u < 0 ? -1 : smi_query_mib("memory.free"); return u < 0 || f < 0 ? -1 : u + f; }
// the host repack on BONSAI_REPACK_THREADS threads (default 4; 1 = the old single-thread loop). Each block is
// repacked on its own, so the bytes are the same whatever the split. ~245 ns per block on one core is ~49 s
// for the 27B's ~200M blocks, most of the warm-cache load time.
#include <pthread.h>
typedef struct { const u8 *src; u8 *dst; u64 n; } ptq1_job_t;
static void *ptq1_repack_job(void *a) {
    ptq1_job_t *j = a;
    for (u64 i = 0; i < j->n; i++) ptq1_repack_block(j->src + i * PTQ1_BLOCK_BYTES, j->dst + i * PTQ1_BLOCK_BYTES);
    return NULL;
}
static int PTQ1_NT = -1;   // repack threads (-1: from BONSAI_REPACK_THREADS on first use)
static void ptq1_repack_par(const u8 *src, u8 *dst, u64 nblk) {
    int nt = PTQ1_NT;
    if (nt < 0) { nt = getenv("BONSAI_REPACK_THREADS") ? atoi(getenv("BONSAI_REPACK_THREADS")) : 4; if (nt < 1) nt = 1; if (nt > 16) nt = 16; PTQ1_NT = nt; }
    if (nt == 1 || nblk < 4096) { ptq1_job_t j = {src, dst, nblk}; ptq1_repack_job(&j); return; }
    pthread_t th[16]; ptq1_job_t jb[16]; u64 per = (nblk + nt - 1) / nt; int k = 0;
    for (int t = 0; t < nt; t++) {
        u64 a = (u64)t * per, b = a + per < nblk ? a + per : nblk;
        if (a >= b) break;
        jb[k] = (ptq1_job_t){src + a * PTQ1_BLOCK_BYTES, dst + a * PTQ1_BLOCK_BYTES, b - a};
        if (pthread_create(&th[k], NULL, ptq1_repack_job, &jb[k])) { ptq1_repack_job(&jb[k]); continue; }
        k++;
    }
    for (int t = 0; t < k; t++) pthread_join(th[t], NULL);
}
// BONSAI_GPU_REPACK=1 (default since 2026-12-06): copy the GGUF's raw blocks into the staging buffer and let the GPU
// repack them (k_ptq1_repack, 14.4 GB/s) instead of the CPU repack. Laptop: same bytes on every path (VRAM hash), server
// ids 48/48 exact vs bonsai_pascal; warm 27B weight upload 23.2 s (4-thread CPU repack) -> 3.5 s. 0 = CPU repack.
static int PTQ1_GPU_REPACK = -1; static u64 PTQ1_TABS_VA;
// BONSAI_UPLOAD_PIPE=1 (with the GPU repack): the 4 MB staging buffer as two 2 MB halves, so the CPU copies chunk i + 1
// into one half while the GPU repacks chunk i from the other (load_bench path H showed 3.5 -> 1.5 s warm with 3 buffers
// in flight). No extra VRAM; the same bytes land in the same places (the kernel and its inputs are unchanged).
// Async launches use their own pushbuffer area (12288 + 1024 h) and QMD slot (QP.used + NVP_QMD_SLOT (1 + h)); every call drains.
static int PTQ1_PIPE = -1; static u32 PTQ1_PIPE_SEQ[2];
static void ptq1_pipe_launch(int h, u64 src_va, u64 dst, u64 nblk) {
    u32 saveq = QP.used, savepb = PB.n;
    if (QP.used + 3 * NVP_QMD_SLOT > QP.cap) DIE("QMD pool full (upload pipe)");
    QP.used = saveq + NVP_QMD_SLOT * (1 + h); PB.n = 12288 + 1024 * h;
    u32 a = PB.n;
    params_t p = {0}; P_u64(&p, src_va); P_u64(&p, dst); P_u64(&p, PTQ1_TABS_VA); P_u64(&p, nblk);
    nvp_launch(&PB, &QP, &M, mod_get(&M, "k_ptq1_repack"), (u32)((nblk + 255) / 256), 1, 256, 0, p.b, p.n);
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, a, PB.n);
    PTQ1_PIPE_SEQ[h] = SEQ;
    PB.n = savepb; QP.used = saveq;
}
static void ptq1_pipe_wait(int h) { if (PTQ1_PIPE_SEQ[h]) nvp_wait(SEM, PTQ1_PIPE_SEQ[h], 10.0, "upload pipe"); PTQ1_PIPE_SEQ[h] = 0; }
static void upload_ptq1(gt_t *t, mat_t *m, u32 row0) {
    if (PTQ1_GPU_REPACK < 0) PTQ1_GPU_REPACK = getenv("BONSAI_GPU_REPACK") ? atoi(getenv("BONSAI_GPU_REPACK")) != 0 : 1;
    if (PTQ1_GPU_REPACK && !PTQ1_TABS_VA) {
        u8 tabs[336] = {0}; memcpy(tabs, PTQ1_ENC5, 243); memcpy(tabs + 243, PTQ1_ENC4, 81);
        PTQ1_TABS_VA = nvp_vram(4096); copy_to_gpu(PTQ1_TABS_VA, tabs, 336);
    }
    if (t->type != PTQ1_TYPE) DIE("%s: type %u, the model's matmuls are PTQ1_0", t->name, t->type);
    u64 K = t->ne[0], rows = t->ne[1], nb = K / 128, rb = nb * PTQ1_BLOCK_BYTES;
    if (K != m->K || row0 + rows > m->rows) DIE("%s: shape mismatch", t->name);
    const u8 *src = G + G_data + t->off;
    if (PTQ1_PIPE < 0) PTQ1_PIPE = getenv("BONSAI_UPLOAD_PIPE") ? atoi(getenv("BONSAI_UPLOAD_PIPE")) != 0 : 1;   // default since laptop 2026-12-07 06:11Z (ids exact, warm upload 2.3 -> 2.1 s)
    if (PTQ1_GPU_REPACK && PTQ1_PIPE) {
        u64 half = STG_SIZE / 2, ch = half / rb; if (ch > rows) ch = rows;
        gg_advise(src, (2 * ch < rows ? 2 * ch : rows) * rb, MADV_WILLNEED);
        int h = 0;
        for (u64 r = 0; r < rows; r += ch, h ^= 1) {
            u64 n = rows - r < ch ? rows - r : ch;
            gg_advise(src + r * rb, PREFETCH, MADV_WILLNEED);
            double t0 = now_s();
            ptq1_pipe_wait(h);   // the GPU is done with this half
            double t1 = now_s();
            memcpy(STG + h * half, src + r * rb, n * rb); wmb();
            double t2 = now_s();
            ptq1_pipe_launch(h, STG_VA + h * half, m->qs + (row0 + r) * rb, n * nb);
            UP_T_CPU += t2 - t1; UP_T_GPU += t1 - t0;
            gg_advise(src + r * rb, n * rb, MADV_DONTNEED);
        }
        double t0 = now_s(); ptq1_pipe_wait(0); ptq1_pipe_wait(1); UP_T_GPU += now_s() - t0;
        return;
    }
    u64 chunk = STG_SIZE / rb; if (chunk > rows) chunk = rows;
    u8 *buf = malloc(chunk * rb);
    gg_advise(src, (2 * chunk < rows ? 2 * chunk : rows) * rb, MADV_WILLNEED);   // the first two chunks
    for (u64 r = 0; r < rows; r += chunk) {   // rb is a multiple of 16 (K % 512 == 0)
        u64 n = rows - r < chunk ? rows - r : chunk;
        gg_advise(src + r * rb, PREFETCH, MADV_WILLNEED);   // the next PREFETCH bytes of the FILE (runs into the following tensors)
        double t0 = now_s();
        if (PTQ1_GPU_REPACK) {   // raw blocks -> staging -> k_ptq1_repack into place
            memcpy(STG, src + r * rb, n * rb); wmb();
            double t1 = now_s();
            params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, m->qs + (row0 + r) * rb); P_u64(&p, PTQ1_TABS_VA); P_u64(&p, n * nb);
            scratch_launch("k_ptq1_repack", (u32)((n * nb + 255) / 256), 256, &p);
            UP_T_CPU += t1 - t0; UP_T_GPU += now_s() - t1;
            gg_advise(src + r * rb, n * rb, MADV_DONTNEED);
            continue;
        }
        ptq1_repack_par(src + r * rb, buf, n * nb);
        double t1 = now_s();
        copy_to_gpu(m->qs + (row0 + r) * rb, buf, n * rb);
        UP_T_CPU += t1 - t0; UP_T_GPU += now_s() - t1;
        gg_advise(src + r * rb, n * rb, MADV_DONTNEED);
    }
    free(buf);
}
// arena plan: every PTQ1_0 matrix of the trunk, the head (a copy of the tied embedding), the embedding if in VRAM
static void ptq1_plan(gt_t *emb, const char *who) {
    u32 nl = kv_num("qwen35.block_count", 0) - kv_num("qwen35.nextn_predict_layers", 0);
    for (int i = 0; i < GN; i++) {
        gt_t *t = &GT[i]; int lay = -1;
        if (t->type != PTQ1_TYPE) continue;
        if (!strncmp(t->name, "blk.", 4)) { lay = atoi(t->name + 4); if (lay >= (int)nl) continue; }   // nextn layer: not in the arenas
        if (!strcmp(t->name, "token_embd.weight") && !getenv("BONSAI_EMB_VRAM")) continue;
        ARENA_PLAN += (t->ne[1] * (t->ne[0] / 128) * PTQ1_BLOCK_BYTES + 255) & ~255ull;
    }
    if (!gt("output.weight", 0)) ARENA_PLAN += (emb->ne[1] * (emb->ne[0] / 128) * PTQ1_BLOCK_BYTES + 255) & ~255ull;   // tied head copy
    printf("%s arena plan: %.1f MiB of PTQ1_0 matrices\n", who, ARENA_PLAN / 1048576.0);
}
// token embedding: PTQ1_0 rows in natural order (k_embed_ptq1 decodes one row per token). Default in
// host memory: the GPU reads one 1-2 KB row per token over PCIe and the table costs no VRAM.
static mat_t ptq1_embedding(gt_t *emb, u32 V, u32 D) {
    mat_t E;
    if (emb->type != PTQ1_TYPE) DIE("token_embd.weight: type %u, expected PTQ1_0", emb->type);
    u64 eb = (emb->bytes + 15) & ~15ull;
    E = (mat_t){ .rows = V, .K = D, .type = PTQ1_TYPE };
    if (getenv("BONSAI_EMB_VRAM")) {
        E.qs = arena_alloc(eb);
        for (u64 o = 0; o < emb->bytes; o += STG_SIZE) {
            u64 c = emb->bytes - o < STG_SIZE ? emb->bytes - o : STG_SIZE; u8 *tmp = calloc(1, (c + 15) & ~15ull);
            memcpy(tmp, G + G_data + emb->off + o, c); copy_to_gpu(E.qs + o, tmp, (c + 15) & ~15ull); free(tmp);
        }
        BYTES += emb->bytes;
    } else {
        // pinned host memory: the driver does not evict page cache for it, so with 8 GB RAM full of cached GGUF
        // pages the allocation can fail (laptop 2026-12-06: status 0xffff with 0.55 GB free, 6.1 GB cached). Then
        // make the kernel reclaim cache by touching that much ordinary memory, free it, and try again.
        u64 esz = (eb + 0xfff) & ~0xfffull, eva = 0;
        for (int tr = 0; tr < 4 && !eva; tr++) {
            eva = gpu_alloc(esz, 1, 1, 0, 0, NULL);
            if (!eva) { u64 z = esz * (tr + 1); u8 *q = malloc(z); if (q) { for (u64 i = 0; i < z; i += 4096) q[i] = 1; free(q); }
                        printf("[ptq1] pinned embedding (%llu MiB): allocation failed, reclaimed %llu MiB of page cache, retrying\n",
                               (unsigned long long)(esz >> 20), (unsigned long long)(z >> 20)); }
        }
        if (!eva) DIE("pinned host memory for the embedding (%llu MiB) unavailable", (unsigned long long)(esz >> 20));
        u8 *h = (u8 *)(uintptr_t)eva;
        for (u64 o = 0; o < emb->bytes; o += 16u << 20) {   // in 16 MB steps, read ahead / dropped like the matrices
            u64 c = emb->bytes - o < (16u << 20) ? emb->bytes - o : (16u << 20);
            if (o + c < emb->bytes) gg_advise(G + G_data + emb->off + o + c, emb->bytes - o - c < (16u << 20) ? emb->bytes - o - c : (16u << 20), MADV_WILLNEED);
            memcpy(h + o, G + G_data + emb->off + o, c); gg_advise(G + G_data + emb->off + o, c, MADV_DONTNEED);
        }
        E.qs = (u64)(uintptr_t)h;
    }
    return E;
}
// the reconciliation table: every MiB nvidia-smi reports, from our own ledger outward
static void vram_reconcile(const char *tag, double smi0, double smi_ctx) {
    char who[32]; snprintf(who, sizeof who, "[%s]", tag);
    nvp_vram_report(tag);
    u64 asz = 0, aus = 0; for (int i = 0; i < NARENA; i++) { asz += ARENA[i].size; aus += ARENA[i].used; }
    if (NARENA) {
        printf("%s vram arenas: %d, %.1f MiB allocated, %.1f MiB used, %.1f MiB slack (part of weights above); 256 B rounding %.2f MiB; plan %.1f MiB\n", who,
               NARENA, asz / 1048576.0, aus / 1048576.0, (asz - aus) / 1048576.0, ARENA_ALIGN / 1048576.0, ARENA_PLAN / 1048576.0);
        printf("%s vram arena sizes / unused (MiB):", who);
        for (int i = 0; i < NARENA; i++) printf(" %.0f/%.1f", ARENA[i].size / 1048576.0, (ARENA[i].size - ARENA[i].used) / 1048576.0);
        printf("\n");
    }
    // reconciliation (user, 2026-12-06): every MiB nvidia-smi reports, from our own ledger outward
    double smi1 = smi_used_mib(), ours = 0, wt = 0;
    for (int i = 0; i < nvp_vtags; i++) { ours += nvp_vtag_bytes[i] / 1048576.0; if (!strcmp(nvp_vtag_name[i], "weights")) wt = nvp_vtag_bytes[i] / 1048576.0; }
    double cap = asz / 1048576.0, cont = (aus - ARENA_ALIGN) / 1048576.0, al = ARENA_ALIGN / 1048576.0, slack = (asz - aus) / 1048576.0;
    printf("%s VRAM RECONCILIATION (MiB)\n", who);
    printf("%s   nvidia-smi used before start (driver, other processes)  %8.1f\n", who, smi0);
    printf("%s   nvidia-smi used now                                     %8.1f  of 6144\n", who, smi1);
    printf("%s   total allocated by the engine (ledger)                  %8.1f\n", who, ours);
    printf("%s     arena capacity                                        %8.1f\n", who, cap);
    printf("%s       actual matrix contents                              %8.1f\n", who, cont);
    printf("%s       alignment / padding (256 B per matrix)              %8.2f\n", who, al);
    printf("%s       unused arena space (slack)                          %8.1f\n", who, slack);
    printf("%s     non-arena weights (norms, fp32 small tensors, signs)  %8.1f\n", who, wt - cap);
    for (int i = 0; i < nvp_vtags; i++) if (strcmp(nvp_vtag_name[i], "weights"))
        printf("%s     %-22s                                %8.1f\n", who, nvp_vtag_name[i], nvp_vtag_bytes[i] / 1048576.0);
    double ctx = smi_ctx >= 0 && smi0 >= 0 ? smi_ctx - smi0 : -1;
    printf("%s   driver context + channel (smi after init - before)      %8.1f\n", who, ctx);
    printf("%s   unaccounted (now - before - ledger - context; page tables, RM rounding) %5.1f\n", who, smi1 >= 0 && ctx >= 0 ? smi1 - smi0 - ours - ctx : -1);
    printf("%s   free                                                    %8.1f\n", who, smi1 >= 0 ? 6144 - smi1 : -1);
}
