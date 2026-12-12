// kaggle/tprobe.c - K2: launch a raw kernel on a Turing GPU (Kaggle T4, sm_75)
// with no libcuda, the way ../pascal/probe.c does on the GTX 1060.
//
// Turing deltas vs the Pascal probe (all checked against open-gpu-kernel-modules
// 580.178.04 SDK headers and open-gpu-doc clc5c0qmd.h):
//   * TURING_CHANNEL_GPFIFO_A c46f, TURING_COMPUTE_A c5c0, subchannel 1
//   * doorbell: write the channel's work-submit token to TURING_USERMODE_A + 0x90
//     after bumping GPPut (Pascal only had GPPut in USERD)
//   * QMD v02_03: program address is absolute in the QMD (dwords 48/49), no
//     SET_PROGRAM_REGION; REGISTER_COUNT_V and min/max/target SM shared-memory
//     config fields are new; no CRS stack
//   * 64-bit shared/local memory window methods (A/B), no THROTTLED methods
//   * driver 580 struct sizes: NVOS46 64 B (kindOverride), VASPACE 56 B (pasid),
//     CHANNEL_ALLOC 368 B (tpcConfigID), GPFIFO_SCHEDULE params 3 B
// The kernels are compiled on the Kaggle box by its own ptxas (-arch=sm_75), and
// the parameter offset in c[0] is read from the cubin's .nv.info (PARAM_CBANK)
// instead of assumed. Pass 1 fills the driver-constant area of c[0] with a
// pattern so the "ids" kernel reveals where sm_75 reads %ntid/%nctaid from;
// pass 2 uses those offsets for a 4-CTA launch and checks every value.
//
// Build: gcc -O1 -Wall -o tprobe tprobe.c
// Run:   ./tprobe smoke.cubin ids.cubin [gpu_index]
// Refuses any driver but 580.x unless TNV_ANY_DRIVER=1 (raw ioctl struct layouts).
// Env: TNV_CTXSHARE=async|sync|none (default async), TNV_USERD=client|rm (default client)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <elf.h>
#include <time.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

typedef uint32_t u32; typedef uint64_t u64; typedef uint8_t u8; typedef uint16_t u16;
#define IOWR(nr, sz) (0xC0000000u | ((u32)(sz) << 16) | ('F' << 8) | (nr))

// ---- RM / UVM structs, driver 580.178.04 layouts ----
typedef struct { u8 valid, pad0[3]; u32 pci_domain; u8 bus, slot, func, pad1; u16 vendor_id, device_id; u32 gpu_id;
                 u16 irq, pad2; u64 reg_address, reg_size, fb_address, fb_size; u32 minor_number; u8 dev_name[10]; u8 pad3[2]; } card_info_t; // 72
typedef struct { u32 hRoot, hObjectParent, hObjectNew, hClass; u64 pAllocParms; u32 paramsSize; u32 status; } NVOS21; // 32
typedef struct { u32 hClient, hObject, cmd, flags; u64 params; u32 paramsSize; u32 status; } NVOS54; // 32
typedef struct { u32 hClient, hDevice, hMemory, pad; u64 offset, length, pLinearAddress; u32 status, flags; u32 fd; u32 pad2; } NVOS33FD; // 56
typedef struct { u32 hClient, hDevice, hDma, hMemory; u64 offset, length; u32 flags, flags2, kindOverride, pad; u64 dmaOffset; u32 status, pad2; } NVOS46; // 64
typedef struct { u32 cmd, reply; char ver[64]; } rm_api_version_t; // 72
typedef struct { u32 deviceId, hClientShare, hTargetClient, hTargetDevice, flags, pad; u64 vaSpaceSize, vaStartInternal, vaLimitInternal; u32 vaMode, pad2; } NV0080_ALLOC; // 56
typedef struct { u64 offset, limit; u32 hVASpace, pad; } MEMVIRT; // 24
typedef struct { u32 index, flags; u64 vaSize, vaStartInternal, vaLimitInternal; u32 bigPageSize, pad; u64 vaBase; u32 pasid, pad2; } VASPACE; // 56
typedef struct { u32 owner, type, flags, width, height; int32_t pitch; u32 attr, attr2, format, comprCovg, zcullCovg, pad;
                 u64 rangeLo, rangeHi, size, alignment, offset, limit, address; u32 ctagOffset, hVASpace, internalflags, tag; int32_t numaNode; u32 pad2; } MEMALLOC; // 128
typedef struct { u32 hObjectError, hObjectEccError, hVASpace, engineType; u8 bVgpu; u8 pad[3]; } CHGRP; // 20
typedef struct { u32 hVASpace, flags, subctxId; } CTXSHARE; // 12
typedef struct { u32 hObjectError, hObjectBuffer; u64 gpFifoOffset; u32 gpFifoEntries, flags, hContextShare, hVASpace;
                 u32 hUserdMemory[8]; u64 userdOffset[8]; u32 engineType, cid, subDeviceId, hObjectEccError;
                 u8 rest[368 - 144]; } CHANALLOC; // 368
typedef struct { u32 gpuId, gpuFlags, deviceInstance, subDeviceInstance, sliStatus, boardId, gpuInstance; int32_t numaId; } IDINFO_V2; // 32
typedef struct { u32 index, flags, length; u8 data[256]; } GIDINFO; // 268
typedef struct { u64 flags; u32 rmStatus, pad; } UVM_INIT; // 16
typedef struct { int32_t uvmFd; u32 rmStatus; } UVM_MMINIT; // 8
typedef struct { u8 uuid[16]; u8 numaEnabled; u8 pad[3]; int32_t numaNodeId; int32_t rmCtrlFd; u32 hClient, hSmcPartRef; u32 rmStatus; } UVM_REGGPU; // 40
typedef struct { u8 uuid[16]; int32_t rmCtrlFd; u32 hClient, hVaSpace; u32 rmStatus; } UVM_REGVA; // 32
typedef struct { u8 uuid[16]; int32_t rmCtrlFd; u32 hClient, hChannel, pad; u64 base, length; u32 rmStatus, pad2; } UVM_REGCH; // 56
typedef struct { u64 base, length; u32 rmStatus, pad; } UVM_EXTRANGE; // 24
typedef struct { u64 base, length, offset; struct { u8 uuid[16]; u32 mappingType, cachingType, formatType, elementBits, compressionType; } attrs[256];
                 u64 gpuAttributesCount; int32_t rmCtrlFd; u32 hClient, hMemory; u32 rmStatus; } UVM_MAPEXT; // 9264

_Static_assert(sizeof(card_info_t) == 72, "card"); _Static_assert(sizeof(NVOS33FD) == 56, "33");
_Static_assert(sizeof(NVOS46) == 64, "46"); _Static_assert(sizeof(NV0080_ALLOC) == 56, "0080");
_Static_assert(sizeof(VASPACE) == 56, "va"); _Static_assert(sizeof(MEMALLOC) == 128, "mem");
_Static_assert(sizeof(CHANALLOC) == 368, "chan"); _Static_assert(sizeof(UVM_MAPEXT) == 9264, "mapext");
_Static_assert(sizeof(UVM_REGCH) == 56, "regch"); _Static_assert(sizeof(UVM_REGGPU) == 40, "reggpu");
_Static_assert(sizeof(CHGRP) == 20, "chgrp");

#define ESC_CARD_INFO     IOWR(200, sizeof(card_info_t) * 64)
#define ESC_REGISTER_FD   IOWR(201, 4)
#define ESC_CHECK_VERSION IOWR(210, sizeof(rm_api_version_t))
#define ESC_RM_CONTROL    IOWR(0x2a, sizeof(NVOS54))
#define ESC_RM_ALLOC      IOWR(0x2b, sizeof(NVOS21))
#define ESC_RM_MAP_MEMORY IOWR(0x4e, sizeof(NVOS33FD))
#define ESC_RM_MAP_DMA    IOWR(0x57, sizeof(NVOS46))
#define UVM_INITIALIZE 0x30000001
#define UVM_MM_INITIALIZE 75
#define UVM_REGISTER_GPU 37
#define UVM_REGISTER_GPU_VASPACE 25
#define UVM_REGISTER_CHANNEL 27
#define UVM_CREATE_EXTERNAL_RANGE 73
#define UVM_MAP_EXTERNAL_ALLOCATION 33

#define NV01_ROOT_CLIENT 0x41
#define NV01_DEVICE_0 0x80
#define NV20_SUBDEVICE_0 0x2080
#define NV01_MEMORY_VIRTUAL 0x70
#define NV01_MEMORY_LOCAL_USER 0x40
#define NV01_MEMORY_SYSTEM 0x3e
#define FERMI_VASPACE_A 0x90f1
#define FERMI_CONTEXT_SHARE_A 0x9067
#define KEPLER_CHANNEL_GROUP_A 0xa06c
#define TURING_USERMODE_A 0xc461
#define TURING_CHANNEL_GPFIFO_A 0xc46f
#define TURING_COMPUTE_A 0xc5c0
#define NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN 0xc36f0108
#define NVC361_NOTIFY_CHANNEL_PENDING 0x90

// pushbuffer methods (c46f host, c5c0 compute)
#define HDR(subc, mthd, n) (0x20000000u | ((u32)(n) << 16) | ((subc) << 13) | ((mthd) >> 2))
#define C46F_SEMAPHOREA 0x10
#define C46F_NON_STALL_INTERRUPT 0x20
#define C5C0_SET_OBJECT 0x0
#define C5C0_INVALIDATE_SHADER_CACHES 0x21c
#define C5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A 0x2a0   // A: upper, B: lower
#define C5C0_SEND_PCAS_A 0x2b4
#define C5C0_SEND_SIGNALING_PCAS_B 0x2bc
#define C5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A 0x2e4   // A size upper, B size lower, C max SM count
#define C5C0_SET_SPA_VERSION 0x310
#define C5C0_SET_SHADER_LOCAL_MEMORY_A 0x790
#define C5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A 0x7b0
#define C5C0_INVALIDATE_SHADER_CACHES_NO_WFI 0x1698

static int fd_ctl = -1, fd_uvm = -1, fd_uvm2 = -1, gpu_minor;
static u32 hRoot, hDevice, hSubdev, hVirtMem, hVASpace, hChGrp, hCtxShare, hChan, hCompute, hUsermode;
static u8 uuid[16];
static u64 low_va = 0x1000000000ull, high_va = 0x2000000000ull;
static u32 last_status;
static const int SC = 1;

#define STEP(...) do { printf("[tprobe] " __VA_ARGS__); printf("\n"); fflush(stdout); } while (0)
#define DIE(...) do { printf("[tprobe] FAIL: " __VA_ARGS__); printf(" (status 0x%x, errno %d)\n", last_status, errno); exit(1); } while (0)

static u32 rm_alloc(u32 parent, u32 cls, void *p, u32 sz) {
    NVOS21 a = { .hRoot = hRoot, .hObjectParent = parent, .hClass = cls, .pAllocParms = (u64)(uintptr_t)p, .paramsSize = sz };
    if (ioctl(fd_ctl, ESC_RM_ALLOC, &a) < 0) { last_status = 0xffffffff; return 0; }
    last_status = a.status;
    return a.status ? 0 : a.hObjectNew;
}
static u32 rm_control(u32 obj, u32 cmd, void *p, u32 sz) {
    NVOS54 c = { .hClient = hRoot, .hObject = obj, .cmd = cmd, .params = (u64)(uintptr_t)p, .paramsSize = sz };
    if (ioctl(fd_ctl, ESC_RM_CONTROL, &c) < 0) { last_status = 0xffffffff; return last_status; }
    return last_status = c.status;
}
static int uvm(unsigned long req, void *p, u32 *status) {
    int r = ioctl(fd_uvm, req, p);
    last_status = *status;
    return r < 0 ? -1 : (int)*status;
}
static int open_dev_registered(void) {
    char path[32]; snprintf(path, sizeof path, "/dev/nvidia%d", gpu_minor);
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return -1;
    if (ioctl(fd, ESC_REGISTER_FD, &fd_ctl) < 0) { close(fd); return -1; }
    return fd;
}
static void *map_cpu(u32 hMem, u64 size, u64 va, int sysmem, int wc) {
    int mfd = sysmem ? open("/dev/nvidiactl", O_RDWR | O_CLOEXEC) : open_dev_registered();
    if (mfd < 0) return NULL;
    NVOS33FD m = { .hClient = hRoot, .hDevice = hDevice, .hMemory = hMem, .length = size,
                   .flags = wc ? 0x01000000u : 0, .fd = (u32)mfd };
    if (ioctl(fd_ctl, ESC_RM_MAP_MEMORY, &m) < 0 || m.status) { last_status = m.status; close(mfd); return NULL; }
    void *p = mmap((void *)(uintptr_t)va, size, PROT_READ | PROT_WRITE, MAP_SHARED | (va ? MAP_FIXED : 0), mfd, 0);
    close(mfd);
    return p == MAP_FAILED ? NULL : p;
}
static void *map_obj(u32 hParent, u32 hObj, u64 rm_len, u64 mmap_len, u32 flags) {
    int mfd = open_dev_registered();
    if (mfd < 0) return NULL;
    NVOS33FD m = { .hClient = hRoot, .hDevice = hParent, .hMemory = hObj, .length = rm_len, .flags = flags, .fd = (u32)mfd };
    if (ioctl(fd_ctl, ESC_RM_MAP_MEMORY, &m) < 0 || m.status) { last_status = m.status; close(mfd); return NULL; }
    void *p = mmap(NULL, mmap_len, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    close(mfd);
    return p == MAP_FAILED ? NULL : p;
}
static u64 bump(u64 *cur, u64 size, u64 align) { u64 v = (*cur + align - 1) & ~(align - 1); *cur = v + size; return v; }

static u64 gpu_alloc(u64 size, int sysmem, int cpu, int contig, int wc, u32 *hMemOut) {
    u64 page = (!sysmem && size >= (8u << 20)) ? (2u << 20) : 0x1000;
    size = (size + page - 1) & ~(page - 1);
    u64 va = (cpu) ? bump(&low_va, size, page) : bump(&high_va, size, page);
    MEMALLOC m = { .owner = hRoot, .format = 6, .size = size, .alignment = page, .limit = size - 1 };
    if (sysmem) { m.type = 13; m.flags = 0xc101; m.attr = 0x1a000000; m.attr2 = 0x9; }
    else { m.type = 0; m.flags = 0x1c101; m.attr = page == 0x1000 ? (contig ? 0x10000000 : 0x18000000) : 0x19800000;
           m.attr2 = page == 0x1000 ? 0x5 : 0x00100005; }
    u32 hMem = rm_alloc(hDevice, sysmem ? NV01_MEMORY_SYSTEM : NV01_MEMORY_LOCAL_USER, &m, sizeof m);
    if (!hMem) { STEP("  memory alloc (%s, %llu B) failed 0x%x", sysmem ? "sys" : "vram", (unsigned long long)size, last_status); return 0; }
    if (cpu && map_cpu(hMem, size, va, sysmem, wc) != (void *)(uintptr_t)va) { STEP("  cpu map failed 0x%x", last_status); return 0; }
    UVM_EXTRANGE er = { .base = va, .length = size };
    if (uvm(UVM_CREATE_EXTERNAL_RANGE, &er, &er.rmStatus)) { STEP("  UVM_CREATE_EXTERNAL_RANGE failed 0x%x", er.rmStatus); return 0; }
    NVOS46 d = { .hClient = hRoot, .hDevice = hDevice, .hDma = hVirtMem, .hMemory = hMem, .length = size,
                 .flags = 0x00008110, .dmaOffset = va };
    if (ioctl(fd_ctl, ESC_RM_MAP_DMA, &d) < 0 || d.status) { last_status = d.status; STEP("  MAP_MEMORY_DMA failed 0x%x", d.status); return 0; }
    static UVM_MAPEXT me; memset(&me, 0, sizeof me);
    me.base = va; me.length = size; memcpy(me.attrs[0].uuid, uuid, 16); me.attrs[0].mappingType = 1;
    me.gpuAttributesCount = 1; me.rmCtrlFd = fd_ctl; me.hClient = hRoot; me.hMemory = hMem;
    if (uvm(UVM_MAP_EXTERNAL_ALLOCATION, &me, &me.rmStatus)) { STEP("  UVM_MAP_EXTERNAL_ALLOCATION failed 0x%x", me.rmStatus); return 0; }
    if (hMemOut) *hMemOut = hMem;
    return va;
}

// ---- cubin parsing: code, register count, parameter offset in c[0] ----
typedef struct { const u8 *text; u64 text_size; u32 regs; u32 param_off, param_size; int sm; } kernel_t;
static kernel_t load_kernel(const char *path, const char *name) {
    kernel_t k = { .param_off = 0xffffffff };
    FILE *f = fopen(path, "rb"); if (!f) DIE("open %s", path);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    u8 *buf = malloc(n); if (fread(buf, 1, n, f) != (size_t)n) DIE("read cubin"); fclose(f);
    Elf64_Ehdr *eh = (Elf64_Ehdr *)buf; Elf64_Shdr *sh = (Elf64_Shdr *)(buf + eh->e_shoff);
    const char *strtab = (const char *)buf + sh[eh->e_shstrndx].sh_offset;
    k.sm = eh->e_flags;   // printed only; QMD SASS_VERSION is fixed at 0x75 (this probe is Turing-only)
    char want[128], info[128]; snprintf(want, sizeof want, ".text.%s", name); snprintf(info, sizeof info, ".nv.info.%s", name);
    for (int i = 0; i < eh->e_shnum; i++) {
        const char *sn = strtab + sh[i].sh_name;
        if (!strcmp(sn, want)) { k.text = buf + sh[i].sh_offset; k.text_size = sh[i].sh_size; k.regs = sh[i].sh_info >> 24; }
        if (!strcmp(sn, info)) {   // EIATTR records: u8 fmt, u8 attr, [u16 size, data] for fmt 4 (SVAL)
            const u8 *p = buf + sh[i].sh_offset, *e = p + sh[i].sh_size;
            while (p + 2 <= e) {
                u8 fmt = p[0], attr = p[1]; u16 sz = 0;
                if (fmt == 4) { sz = *(const u16 *)(p + 2); if (attr == 0x0a && sz >= 8) { k.param_off = *(const u16 *)(p + 8); k.param_size = *(const u16 *)(p + 10); } p += 4 + sz; }
                else if (fmt == 3) p += 4; else if (fmt == 2) p += 4; else p += 2;
            }
        }
    }
    if (!k.text) DIE("no %s in %s", want, path);
    if (k.param_off == 0xffffffff) { STEP("  no PARAM_CBANK in %s, assuming 0x160", path); k.param_off = 0x160; }
    return k;
}

static inline void wmb(void) { __asm__ volatile("sfence" ::: "memory"); }

// ---- channel state ----
static u32 *pb; static volatile u32 *sem; static u64 sys_va, sem_va; static u64 *ring; static volatile u32 *userd; static volatile u32 *doorbell;
static u32 put, seq, pbo, token;
#define PUSH(v) (pb[pbo++] = (v))
#define SEM_RELEASE(val) do { PUSH(HDR(0, C46F_SEMAPHOREA, 4)); PUSH((u32)(sem_va >> 32)); PUSH((u32)sem_va); PUSH(val); \
                              PUSH(0x2u | (1u << 24)); PUSH(HDR(0, C46F_NON_STALL_INTERRUPT, 1)); PUSH(0); } while (0)
static void submit_and_wait(u32 start, u32 val, const char *what) {
    u64 va = sys_va + start * 4;
    ring[put & 0xffff] = va | ((u64)(pbo - start) << 42) | (1ull << 41);
    put++;
    wmb();
    userd[0x8c / 4] = put & 0xffff;   // GPPut
    wmb();
    *doorbell = token;                // Turing: ring the usermode doorbell
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    while (*sem < val) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if ((t1.tv_sec - t0.tv_sec) > 3) {
            printf("[tprobe] FAIL: %s timed out: sem=%u want %u, USERD GPGet=%u GPPut=%u\n", what, *sem, val, userd[0x88 / 4], userd[0x8c / 4]);
            exit(1);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    STEP("%s done in %.1f us", what, (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3);
}

// QMD v02_03 (Turing). Field positions from open-gpu-doc clc5c0qmd.h.
static void build_qmd(u32 *q, const kernel_t *k, u64 code_va, u64 cb0_va, u32 cb0_size, u32 gx, u32 bx) {
    memset(q, 0, 256);
    q[4] = 0x7f;                          // QMD_GROUP_ID 0x3f | SM_GLOBAL_CACHING_ENABLE
    q[5] = 0xfc000000;                    // invalidate texture header/sampler/data, shader data, instruction, constant caches
    q[11] = 0x44030000;                   // CWD_MEMBAR_TYPE L1_SYSMEMBAR | API_VISIBLE_CALL_LIMIT no check | SAMPLER_INDEX via header
    q[12] = gx; q[13] = 1; q[14] = 1;     // CTA_RASTER_WIDTH/HEIGHT/DEPTH
    u32 smem_cfg = 32 / 4 + 1, smem_max = 64 / 4 + 1;   // encoded KB/4+1: 32 KB carve-out, at most 64 KB on Turing
    q[17] = 0 | (smem_cfg << 18) | (smem_max << 25);    // SHARED_MEMORY_SIZE 0, MIN/MAX_SM_CONFIG_SHARED_MEM_SIZE
    q[18] = 0x23 | (bx << 16);            // QMD_VERSION 3, QMD_MAJOR_VERSION 2, CTA_THREAD_DIMENSION0
    q[19] = 1 | (1u << 16);               // block.y, block.z
    u32 regs = (k->regs + 1) & ~1u; if (regs < 16) regs = 16;
    q[20] = 1 | (regs << 8) | (smem_cfg << 17);        // CONSTANT_BUFFER_VALID(0), REGISTER_COUNT_V, TARGET_SM_CONFIG_SHARED_MEM_SIZE
    q[29] = (1u << 27);                   // BARRIER_COUNT 1
    q[30] = regs << 24;                   // REGISTER_COUNT
    q[31] = 0x75u << 24;                  // SASS_VERSION sm_75
    q[32] = (u32)cb0_va; q[33] = (u32)(cb0_va >> 32) | ((cb0_size >> 4) << 19);
    q[48] = (u32)code_va; q[49] = (u32)(code_va >> 32);   // PROGRAM_ADDRESS_LOWER/UPPER
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s smoke.cubin ids.cubin [gpu_index]\n", argv[0]); return 2; }
    int gpu_index = argc > 3 ? atoi(argv[3]) : 0;
    kernel_t ks = load_kernel(argv[1], "smoke"), ki = load_kernel(argv[2], "ids");
    STEP("smoke: %llu B SASS (cubin e_flags 0x%x), %u regs, params at c[0][0x%x] (%u B)", (unsigned long long)ks.text_size, ks.sm, ks.regs, ks.param_off, ks.param_size);
    STEP("ids:   %llu B SASS (cubin e_flags 0x%x), %u regs, params at c[0][0x%x] (%u B)", (unsigned long long)ki.text_size, ki.sm, ki.regs, ki.param_off, ki.param_size);

    fd_ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    fd_uvm = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    fd_uvm2 = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    if (fd_ctl < 0 || fd_uvm < 0 || fd_uvm2 < 0) DIE("open /dev/nvidiactl or /dev/nvidia-uvm");

    // driver version: first a.b.c token on the NVRM line (closed and Open Kernel Module both)
    char ver[64] = {0};
    { FILE *pv = popen("grep -o -m1 '[0-9]\\+\\.[0-9]\\+\\.[0-9]\\+' /proc/driver/nvidia/version", "r");
      if (pv) { if (fgets(ver, sizeof ver, pv)) ver[strcspn(ver, "\n")] = 0; pclose(pv); } }
    if (strncmp(ver, "580.", 4) && !getenv("TNV_ANY_DRIVER")) {
        STEP("driver '%s' is not 580.x: struct layouts here are for 580.178.04; set TNV_ANY_DRIVER=1 to try anyway", ver);
        return 4;
    }
    rm_api_version_t rv = { .cmd = 0 }; strncpy(rv.ver, ver, sizeof rv.ver - 1);
    int vr = ioctl(fd_ctl, ESC_CHECK_VERSION, &rv);
    STEP("driver %s, CHECK_VERSION_STR ret %d reply %u", ver, vr, rv.reply);

    if (!(hRoot = rm_alloc(0, NV01_ROOT_CLIENT, NULL, 0))) DIE("root client");
    UVM_INIT ui = {0};
    if (uvm(UVM_INITIALIZE, &ui, &ui.rmStatus)) DIE("UVM_INITIALIZE");
    UVM_MMINIT mi = { .uvmFd = fd_uvm };
    if (ioctl(fd_uvm2, UVM_MM_INITIALIZE, &mi) < 0 || mi.rmStatus) STEP("UVM_MM_INITIALIZE failed 0x%x (continuing, optional)", mi.rmStatus);

    static card_info_t ci[64];
    if (ioctl(fd_ctl, ESC_CARD_INFO, ci) < 0) DIE("CARD_INFO");
    int found = 0, idx = 0; u32 gpu_id = 0;
    for (int i = 0; i < 64; i++) if (ci[i].valid) { if (idx++ == gpu_index) { gpu_id = ci[i].gpu_id; gpu_minor = ci[i].minor_number; found = 1;
        STEP("GPU %d: id 0x%x minor %u dev %04x", gpu_index, gpu_id, gpu_minor, ci[i].device_id); break; } }
    if (!found) DIE("no GPU %d", gpu_index);
    int fd_dev = open_dev_registered();
    if (fd_dev < 0) DIE("open /dev/nvidia%d + REGISTER_FD", gpu_minor);

    IDINFO_V2 id = { .gpuId = gpu_id };
    if (rm_control(hRoot, 0x205, &id, sizeof id)) DIE("GET_ID_INFO_V2");
    NV0080_ALLOC dp = { .deviceId = id.deviceInstance, .hClientShare = hRoot };
    if (!(hDevice = rm_alloc(hRoot, NV01_DEVICE_0, &dp, sizeof dp))) DIE("NV01_DEVICE_0");
    u32 sd = 0;
    if (!(hSubdev = rm_alloc(hDevice, NV20_SUBDEVICE_0, &sd, sizeof sd))) DIE("NV20_SUBDEVICE_0");
    MEMVIRT mv = { .limit = 0x0001ffffffffffffull };
    if (!(hVirtMem = rm_alloc(hDevice, NV01_MEMORY_VIRTUAL, &mv, sizeof mv))) DIE("NV01_MEMORY_VIRTUAL");
    if (!(hUsermode = rm_alloc(hSubdev, TURING_USERMODE_A, NULL, 0))) DIE("TURING_USERMODE_A");
    u8 *um = map_obj(hDevice, hUsermode, 0x10000, 0x10000, 2);
    if (!um) DIE("map usermode");
    doorbell = (volatile u32 *)(um + NVC361_NOTIFY_CHANNEL_PENDING);
    STEP("device 0x%x subdevice 0x%x, usermode doorbell at %p", hDevice, hSubdev, (void *)doorbell);

    VASPACE vs = { .flags = 0x48, .vaSize = 0x0001fffffb000000ull, .vaBase = 0x1000 };
    if (!(hVASpace = rm_alloc(hDevice, FERMI_VASPACE_A, &vs, sizeof vs))) {
        STEP("FERMI_VASPACE_A with page faulting refused (0x%x), retrying without", last_status);
        vs.flags = 0x08;
        if (!(hVASpace = rm_alloc(hDevice, FERMI_VASPACE_A, &vs, sizeof vs))) DIE("FERMI_VASPACE_A");
    }
    GIDINFO gi = { .flags = 2, .length = 16 };
    if (rm_control(hSubdev, 0x2080014a, &gi, sizeof gi)) DIE("GET_GID_INFO");
    memcpy(uuid, gi.data, 16);
    UVM_REGGPU rg = { .rmCtrlFd = -1 }; memcpy(rg.uuid, uuid, 16);
    if (uvm(UVM_REGISTER_GPU, &rg, &rg.rmStatus)) DIE("UVM_REGISTER_GPU");
    UVM_REGVA rva = { .rmCtrlFd = fd_ctl, .hClient = hRoot, .hVaSpace = hVASpace }; memcpy(rva.uuid, uuid, 16);
    if (uvm(UVM_REGISTER_GPU_VASPACE, &rva, &rva.rmStatus)) DIE("UVM_REGISTER_GPU_VASPACE");
    STEP("vaspace 0x%x (flags 0x%x) registered with UVM", hVASpace, vs.flags);

    CHGRP cg = { .hVASpace = hVASpace, .engineType = 1 };
    if (!(hChGrp = rm_alloc(hDevice, KEPLER_CHANNEL_GROUP_A, &cg, sizeof cg))) DIE("KEPLER_CHANNEL_GROUP_A");
    const char *cmode = getenv("TNV_CTXSHARE"); if (!cmode) cmode = "async";
    if (strcmp(cmode, "none")) {
        CTXSHARE cs = { .hVASpace = hVASpace, .flags = strcmp(cmode, "sync") ? 1 : 0 };
        hCtxShare = rm_alloc(hChGrp, FERMI_CONTEXT_SHARE_A, &cs, sizeof cs);
        if (!hCtxShare) STEP("context share (%s) refused 0x%x, using the group's VA space", cmode, last_status);
    }
    STEP("channel group 0x%x, context share 0x%x (%s)", hChGrp, hCtxShare, cmode);

    u32 hGpfifoMem = 0, hNotifier = 0;
    u64 gpfifo = gpu_alloc(3u << 20, 0, 1, 1, 1, &hGpfifoMem);
    if (!gpfifo) DIE("GPFIFO/USERD VRAM");
    if (!gpu_alloc(4u << 20, 1, 0, 0, 0, &hNotifier)) DIE("error notifier");

    const char *umode = getenv("TNV_USERD"); int client_userd = !umode || strcmp(umode, "rm");
    CHANALLOC ch; memset(&ch, 0, sizeof ch);
    ch.hObjectError = hNotifier; ch.hObjectBuffer = hGpfifoMem; ch.gpFifoOffset = gpfifo; ch.gpFifoEntries = 0x10000;
    ch.hContextShare = hCtxShare; ch.hVASpace = hCtxShare ? 0 : hVASpace;
    if (client_userd) { ch.hUserdMemory[0] = hGpfifoMem; ch.userdOffset[0] = 0x80000; }
    ch.engineType = 1;
    if (!(hChan = rm_alloc(hChGrp, TURING_CHANNEL_GPFIFO_A, &ch, sizeof ch))) DIE("TURING_CHANNEL_GPFIFO_A");
    if (!(hCompute = rm_alloc(hChan, TURING_COMPUTE_A, NULL, 0))) DIE("TURING_COMPUTE_A");
    u32 tok = 0;
    if (rm_control(hChan, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &tok, sizeof tok)) DIE("GET_WORK_SUBMIT_TOKEN");
    token = tok;
    STEP("channel 0x%x (USERD %s), compute 0x%x, work submit token 0x%x", hChan, client_userd ? "client" : "RM", hCompute, token);

    UVM_REGCH rc = { .rmCtrlFd = fd_ctl, .hClient = hRoot, .hChannel = hChan, .base = bump(&low_va, 0x4000000, 0x1000), .length = 0x4000000 };
    memcpy(rc.uuid, uuid, 16);
    if (uvm(UVM_REGISTER_CHANNEL, &rc, &rc.rmStatus)) STEP("UVM_REGISTER_CHANNEL failed 0x%x (continuing)", rc.rmStatus);
    u8 sched[3] = {1, 0, 0};
    if (rm_control(hChGrp, 0xa06c0101, sched, sizeof sched)) DIE("GPFIFO_SCHEDULE");
    STEP("channel group scheduled");

    u64 lmem = gpu_alloc(16u << 20, 0, 0, 0, 0, NULL);
    u64 sys = gpu_alloc(1u << 20, 1, 1, 0, 0, NULL);
    if (!lmem || !sys) DIE("lmem / sysmem buffers");
    sys_va = sys;
    u8 *S = (u8 *)(uintptr_t)sys;
    pb = (u32 *)(S + 0x00000); sem = (u32 *)(S + 0x8000); sem_va = sys + 0x8000;
    u32 *qmd = (u32 *)(S + 0x10000); u8 *cb0 = S + 0x11000; u8 *code = S + 0x20000; u32 *out = (u32 *)(S + 0x40000);
    u64 qmd_va = sys + 0x10000, cb0_va = sys + 0x11000, code_va = sys + 0x20000, out_va = sys + 0x40000;
    u64 code2_va = code_va + 0x8000;
    memcpy(code, ks.text, ks.text_size); memcpy(code + 0x8000, ki.text, ki.text_size);

    ring = (u64 *)(uintptr_t)gpfifo;
    if (client_userd) userd = (u32 *)(uintptr_t)(gpfifo + 0x80000);
    else {
        void *u = map_obj(hDevice, hChan, 0x200, 0x1000, 0);
        if (!u) DIE("map RM USERD");
        userd = u;
    }

    *sem = 0;
    u32 st = pbo; SEM_RELEASE(++seq);
    submit_and_wait(st, seq, "host semaphore (GPFIFO + doorbell)");

    u64 lsz = 16u << 20;
    const char *skip = getenv("TNV_SKIP");
#define INIT_STEP(name, body) do { if (skip && strstr(skip, name)) { STEP("skip %s", name); break; } \
        st = pbo; body; SEM_RELEASE(++seq); submit_and_wait(st, seq, "init " name); } while (0)
    INIT_STEP("object", { PUSH(HDR(SC, C5C0_SET_OBJECT, 1)); PUSH(TURING_COMPUTE_A); });
    INIT_STEP("lmem", { PUSH(HDR(SC, C5C0_SET_SHADER_LOCAL_MEMORY_A, 2)); PUSH((u32)(lmem >> 32)); PUSH((u32)lmem); });
    INIT_STEP("lmemsize", { PUSH(HDR(SC, C5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3)); PUSH((u32)(lsz >> 32)); PUSH((u32)lsz); PUSH(0x100); });
    INIT_STEP("windows", { PUSH(HDR(SC, C5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2)); PUSH(0); PUSH(0xff000000);
        PUSH(HDR(SC, C5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2)); PUSH(0); PUSH(0xfe000000); });
    INIT_STEP("spa", { PUSH(HDR(SC, C5C0_SET_SPA_VERSION, 1)); PUSH(0x0705); });

    // ---- kernel 1: smoke, 1 x 256 threads, out[tid] = tid*3 + base ----
    u32 base = 1000;
    memset(out, 0xee, 4096); memset(cb0, 0, 0x400);
    *(u32 *)(cb0 + 0x0) = 256; *(u32 *)(cb0 + 0x4) = 1; *(u32 *)(cb0 + 0x8) = 1;
    *(u32 *)(cb0 + 0xc) = 1; *(u32 *)(cb0 + 0x10) = 1; *(u32 *)(cb0 + 0x14) = 1;
    *(u64 *)(cb0 + ks.param_off) = out_va; *(u32 *)(cb0 + ks.param_off + 8) = base;
    build_qmd(qmd, &ks, code_va, cb0_va, 0x400, 1, 256);
    wmb();
    st = pbo;
    PUSH(HDR(SC, C5C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1)); PUSH(0x1011);
    PUSH(HDR(SC, C5C0_SEND_PCAS_A, 1)); PUSH((u32)(qmd_va >> 8));
    PUSH(HDR(SC, C5C0_SEND_SIGNALING_PCAS_B, 1)); PUSH(3);
    SEM_RELEASE(++seq);
    submit_and_wait(st, seq, "smoke kernel");
    int bad = 0;
    for (u32 i = 0; i < 256; i++) if (out[i] != i * 3 + base) { if (bad < 5) STEP("  out[%u] = %u, want %u", i, out[i], i * 3 + base); bad++; }
    if (bad) { STEP("RESULT smoke: FAIL, %d of 256 wrong", bad); return 1; }
    STEP("RESULT smoke: PASS, 256/256 correct. Turing kernel launched with no libcuda.");

    // ---- kernel 2, pass 1: where does sm_75 read %ntid / %nctaid? ----
    // ids(out, mode): out[2*tid] = ntid.x, out[2*tid+1] = nctaid.x  (indexing uses only %tid, a hardware register);
    // mode 1 also writes out[0x100 + ctaid*ntid + tid] = ctaid<<16 | tid
    // The driver-constant area below the params is filled with 0xC0DE0000 | offset.
    u64 out2_va = out_va + 0x2000; u32 *out2 = out + 0x2000 / 4;
    memset(out2, 0xee, 4096); memset(cb0, 0, 0x400);
    for (u32 o = 0; o < ki.param_off; o += 4) *(u32 *)(cb0 + o) = 0xC0DE0000u | o;
    *(u64 *)(cb0 + ki.param_off) = out2_va; *(u32 *)(cb0 + ki.param_off + 8) = 0;   // mode 0: no gid writes
    build_qmd(qmd, &ki, code2_va, cb0_va, 0x400, 1, 32);
    wmb();
    st = pbo;
    PUSH(HDR(SC, C5C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1)); PUSH(0x1011);
    PUSH(HDR(SC, C5C0_SEND_PCAS_A, 1)); PUSH((u32)(qmd_va >> 8));
    PUSH(HDR(SC, C5C0_SEND_SIGNALING_PCAS_B, 1)); PUSH(3);
    SEM_RELEASE(++seq);
    submit_and_wait(st, seq, "ids kernel (layout discovery)");
    u32 v_ntid = out2[0], v_nct = out2[1];
    STEP("ntid.x read 0x%08x, nctaid.x read 0x%08x", v_ntid, v_nct);
    if ((v_ntid >> 16) != 0xC0DE || (v_nct >> 16) != 0xC0DE) {
        STEP("RESULT ids: values did not come from c[0] driver area (hardware register or unexpected layout)");
        return 1;
    }
    u32 off_ntid = v_ntid & 0xffff, off_nct = v_nct & 0xffff;
    STEP("sm_75 driver constants: ntid at c[0][0x%x], nctaid at c[0][0x%x]", off_ntid, off_nct);

    // ---- pass 2: 4 CTAs x 64 threads with those offsets; ids writes gid-indexed values ----
    memset(out2, 0xee, 4096); memset(cb0, 0, 0x400);
    *(u32 *)(cb0 + off_ntid) = 64; *(u32 *)(cb0 + off_ntid + 4) = 1; *(u32 *)(cb0 + off_ntid + 8) = 1;
    *(u32 *)(cb0 + off_nct) = 4; *(u32 *)(cb0 + off_nct + 4) = 1; *(u32 *)(cb0 + off_nct + 8) = 1;
    *(u64 *)(cb0 + ki.param_off) = out2_va; *(u32 *)(cb0 + ki.param_off + 8) = 1;   // mode 1: also gid writes
    build_qmd(qmd, &ki, code2_va, cb0_va, 0x400, 4, 64);
    wmb();
    st = pbo;
    PUSH(HDR(SC, C5C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1)); PUSH(0x1011);
    PUSH(HDR(SC, C5C0_SEND_PCAS_A, 1)); PUSH((u32)(qmd_va >> 8));
    PUSH(HDR(SC, C5C0_SEND_SIGNALING_PCAS_B, 1)); PUSH(3);
    SEM_RELEASE(++seq);
    submit_and_wait(st, seq, "ids kernel (4 CTAs)");
    // with 4 CTAs every CTA writes out[2*tid], out[2*tid+1] (same values), plus out[0x400 + gid] = ctaid<<16 | tid
    bad = 0;
    for (u32 t = 0; t < 64; t++) { if (out2[2 * t] != 64 || out2[2 * t + 1] != 4) bad++; }
    for (u32 c = 0; c < 4; c++) for (u32 t = 0; t < 64; t++) { u32 g = c * 64 + t; if (out2[0x100 + g] != ((c << 16) | t)) { if (bad < 5) STEP("  gid %u = 0x%x", g, out2[0x100 + g]); bad++; } }
    if (bad) { STEP("RESULT ids: FAIL, %d wrong", bad); return 1; }
    STEP("RESULT ids: PASS, 4 CTAs x 64 threads, ntid/nctaid/ctaid/tid all correct");
    return 0;
}
