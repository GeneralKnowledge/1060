// CPU-only loader check (no GPU, no driver): runs the runtime header's own mod_load on a cubin with a malloc
// allocator, then builds one launch descriptor per kernel with nvp_launch (full-size zero params) in a child
// process, so every load-time and launch-time refusal shows up before a Kaggle / laptop run.
//   gcc -O1 -DRUNTIME='"nvt.h"' -I. -I../pascal -o load_check load_check.c -lm && ./load_check CUBIN...
// Exit 1 if mod_load refuses the cubin or a kernel's launch dies for any reason other than its spills
// (spilling kernels are refused at launch on purpose and are listed, not failed).
#include <sys/wait.h>
#include RUNTIME
static void *heap(u64 n) { void *p = aligned_alloc(4096, (n + 4095) & ~4095ull); if (!p) DIE("malloc"); memset(p, 0, n); return p; }
int main(int argc, char **argv) {
    int bad = 0;
    for (int a = 1; a < argc; a++) {
        module_t *m = heap(sizeof *m);
        pid_t c = fork();
        if (c == 0) { mod_load(m, argv[a], heap); _exit(0); }
        int st; waitpid(c, &st, 0);
        if (!WIFEXITED(st) || WEXITSTATUS(st)) { printf("%s: mod_load REFUSED (see message above)\n", argv[a]); bad = 1; continue; }
        mod_load(m, argv[a], heap);
        int nsp = 0, nfail = 0, maxp = 0; char sp[4096] = "";
        for (int i = 0; i < m->n; i++) {
            kern_t *k = &m->k[i];
            if (k->param_off + k->param_size > (u32)maxp) maxp = k->param_off + k->param_size;
            if (k->spills) { nsp++; if (strlen(sp) < 3900) { strcat(sp, " "); strcat(sp, k->name); } continue; }
            pid_t d = fork();
            if (d == 0) {
                static u32 pbm[1 << 14]; pb_t pb = {0}; pb.p = pbm; pb.cap = 1 << 14;
                qpool_t qp = {heap(1 << 16), 0, 0, 1 << 16}; qp.va = (u64)(uintptr_t)qp.mem;
                u8 params[256] = {0}; u32 ps = k->param_size ? k->param_size : 8;
                if (ps > sizeof params) { printf("%s: %u param bytes > params_t\n", k->name, ps); _exit(2); }
                fflush(stdout);
                nvp_launch(&pb, &qp, m, k, 1, 1, 32, 0, params, ps);
                _exit(0);
            }
            waitpid(d, &st, 0);
            if (!WIFEXITED(st) || WEXITSTATUS(st)) { printf("  launch FAIL: %s (params 0x%x+%u)\n", k->name, k->param_off, k->param_size); nfail++; }
        }
        printf("%s: %d kernels, code %u B, highest param end 0x%x of %u B cbuf0, %d launch failures, %d spilling (refused at launch):%s\n",
               argv[a], m->n, m->code_used, maxp, NVP_CBUF0_BYTES, nfail, nsp, sp);
        if (nfail) bad = 1;
    }
    printf(bad ? "LOAD CHECK: FAIL\n" : "LOAD CHECK: OK\n");
    return bad;
}
