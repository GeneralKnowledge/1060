// nvp_shim.h - the no-CUDA driver layer with every GPU call stubbed out, for spf_test.c: the real host-side
// planner code of bonsai_serve.c / multi_agent.h runs on a CPU; copies and launches do nothing.
#define nvp_launch nvp_launch_real
#define nvp_submit nvp_submit_real
#define nvp_wait nvp_wait_real
#define mod_get mod_get_real
#define pb_sem_release pb_sem_release_real
#include NVP_REAL
#undef nvp_launch
#undef nvp_submit
#undef nvp_wait
#undef mod_get
#undef pb_sem_release
static u64 STUB_LAUNCHES;
static void nvp_launch(pb_t *b, qpool_t *qp, const module_t *m, const kern_t *k, u32 gx, u32 gy, u32 bx, u32 dyn_shmem,
                       const void *params, u32 psize) { (void)b; (void)qp; (void)m; (void)k; (void)gx; (void)gy; (void)bx; (void)dyn_shmem; (void)params; (void)psize; STUB_LAUNCHES++; }
static void nvp_submit(const pb_t *b, u32 start, u32 end) { (void)b; (void)start; (void)end; }
static void nvp_wait(volatile u32 *sem, u32 val, double t, const char *what) { (void)sem; (void)val; (void)t; (void)what; }
static kern_t STUB_K;
static kern_t *mod_get(module_t *m, const char *name) { (void)m; (void)name; return &STUB_K; }
static void pb_sem_release(pb_t *b, u64 sem_va, u32 val) { (void)b; (void)sem_va; (void)val; }
