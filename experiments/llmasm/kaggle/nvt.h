// nvt.h - the Turing (sm_75, Kaggle T4) twin of ../pascal/nvp.h: same API, so
// ../pascal/qwen3_pascal.c runs unchanged with #include "nvt.h" instead of "nvp.h".
// Driver 580.178.04 (open kernel module) struct layouts, TURING_CHANNEL_GPFIFO_A c46f,
// TURING_COMPUTE_A c5c0, usermode doorbell, QMD v02_03. Launch path proven by tprobe.c
// on the Kaggle T4 (2026-12-05). Differences from nvp.h are marked "Turing:".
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
#include <sys/stat.h>

typedef uint32_t u32; typedef uint64_t u64; typedef uint8_t u8;

#define IOWR(nr, sz) (0xC0000000u | ((u32)(sz) << 16) | ('F' << 8) | (nr))

// ---- RM structs, driver 580.178.04 layouts (checked against open-gpu-kernel-modules 580.178.04 SDK headers) ----
typedef struct { u8 valid, pad0[3]; u32 pci_domain; u8 bus, slot, func, pad1; uint16_t vendor_id, device_id; u32 gpu_id;
                 uint16_t irq, pad2; u64 reg_address, reg_size, fb_address, fb_size; u32 minor_number; u8 dev_name[10]; u8 pad3[2]; } card_info_t; // 72
typedef struct { u32 hRoot, hObjectParent, hObjectNew, hClass; u64 pAllocParms; u32 paramsSize; u32 status; } NVOS21; // 32
typedef struct { u32 hClient, hObject, cmd, flags; u64 params; u32 paramsSize; u32 status; } NVOS54; // 32
typedef struct { u32 hClient, hDevice, hMemory, pad; u64 offset, length, pLinearAddress; u32 status, flags; u32 fd; u32 pad2; } NVOS33FD; // 56
typedef struct { u32 hClient, hDevice, hDma, hMemory; u64 offset, length; u32 flags, flags2, kindOverride, pad; u64 dmaOffset; u32 status, pad2; } NVOS46; // 64 (Turing/580: kindOverride)
typedef struct { u32 hRoot, hObjectParent, hObjectOld, status; } NVOS00; // 16
typedef struct { u32 cmd, reply; char ver[64]; } rm_api_version_t; // 72
typedef struct { u32 deviceId, hClientShare, hTargetClient, hTargetDevice, flags, pad; u64 vaSpaceSize, vaStartInternal, vaLimitInternal; u32 vaMode, pad2; } NV0080_ALLOC; // 56
typedef struct { u64 offset, limit; u32 hVASpace, pad; } MEMVIRT; // 24
typedef struct { u32 index, flags; u64 vaSize, vaStartInternal, vaLimitInternal; u32 bigPageSize, pad; u64 vaBase; u32 pasid, pad2; } VASPACE; // 56 (580: pasid)
typedef struct { u32 owner, type, flags, width, height; int32_t pitch; u32 attr, attr2, format, comprCovg, zcullCovg, pad;
                 u64 rangeLo, rangeHi, size, alignment, offset, limit, address; u32 ctagOffset, hVASpace, internalflags, tag; int32_t numaNode; u32 pad2; } MEMALLOC; // 128
typedef struct { u32 hObjectError, hObjectEccError, hVASpace, engineType; u8 bVgpu; u8 pad[3]; } CHGRP; // 20
typedef struct { u32 hVASpace, flags, subctxId; } CTXSHARE; // 12
typedef struct { u32 hObjectError, hObjectBuffer; u64 gpFifoOffset; u32 gpFifoEntries, flags, hContextShare, hVASpace;
                 u32 hUserdMemory[8]; u64 userdOffset[8]; u32 engineType, cid, subDeviceId, hObjectEccError;
                 u8 rest[368 - 144]; } CHANALLOC; // 368 (580: tpcConfigID)
typedef struct { u32 gpuId, gpuFlags, deviceInstance, subDeviceInstance, sliStatus, boardId, gpuInstance; int32_t numaId; } IDINFO_V2; // 32
typedef struct { u32 index, flags, length; u8 data[256]; } GIDINFO; // 268
// UVM (identical in 550 and 610)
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

#define ESC_CARD_INFO     IOWR(200, sizeof(card_info_t) * 64)
#define ESC_REGISTER_FD   IOWR(201, 4)
#define ESC_CHECK_VERSION IOWR(210, sizeof(rm_api_version_t))
#define ESC_RM_FREE       IOWR(0x29, sizeof(NVOS00))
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

// classes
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

// pushbuffer methods
#define HDR(subc, mthd, n) (0x20000000u | ((u32)(n) << 16) | ((subc) << 13) | ((mthd) >> 2))
#define C46F_SEMAPHOREA 0x10
#define C46F_NON_STALL_INTR 0x20
// Turing: 64-bit window methods (A = upper, B = lower), no THROTTLED, no SET_PROGRAM_REGION
#define C5C0_SET_OBJECT 0x0
#define C5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A 0x2a0
#define C5C0_SEND_PCAS_A 0x2b4
#define C5C0_SEND_SIGNALING_PCAS_B 0x2bc
#define C5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A 0x2e4
#define C5C0_SET_SPA_VERSION 0x310
#define C5C0_SET_SHADER_LOCAL_MEMORY_A 0x790
#define C5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A 0x7b0
#define C5C0_INVALIDATE_SHADER_CACHES_NO_WFI 0x1698
#define NVT_SHARED_WINDOW 0xfe000000ull
#define NVT_LOCAL_WINDOW 0xff000000ull

static int fd_ctl = -1, fd_uvm = -1, fd_uvm2 = -1, gpu_minor;
static u32 hRoot, hDevice, hSubdev, hVirtMem, hVASpace, hChGrp, hChan, hCompute, hCtxShare, hUsermode;
static u8 uuid[16];
static u64 low_va = 0x1000000000ull, high_va = 0x2000000000ull;
static u32 last_status;


#define STEP(...) do { printf("[nvt] " __VA_ARGS__); printf("\n"); fflush(stdout); } while (0)
#define DIE(...) do { printf("[nvt] FAIL: " __VA_ARGS__); printf(" (status 0x%x, errno %d)\n", last_status, errno); exit(1); } while (0)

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
// map an RM memory object into this process at `va` (MAP_FIXED)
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
// map an RM object (e.g. the usermode doorbell page) at a kernel-chosen address
static void *map_obj(u32 hObj, u64 rm_len, u64 mmap_len, u32 flags) {
    int mfd = open_dev_registered();
    if (mfd < 0) return NULL;
    NVOS33FD m = { .hClient = hRoot, .hDevice = hDevice, .hMemory = hObj, .length = rm_len, .flags = flags, .fd = (u32)mfd };
    if (ioctl(fd_ctl, ESC_RM_MAP_MEMORY, &m) < 0 || m.status) { last_status = m.status; close(mfd); return NULL; }
    void *p = mmap(NULL, mmap_len, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    close(mfd);
    return p == MAP_FAILED ? NULL : p;
}
static u64 bump(u64 *cur, u64 size, u64 align) { u64 v = (*cur + align - 1) & ~(align - 1); *cur = v + size; return v; }

// allocate memory, map it into the GPU VA space at `va` (and the CPU at the same address if cpu)
// VRAM ledger (as ../pascal/nvp.h, 27B VRAM audit): every successful VRAM allocation adds its rounded size to
// the current tag (nvp_vram_tag("weights") etc.); nvp_vram_report() prints the table. Informational only.
#define NVP_VTAGS 24
static const char *nvp_vtag = "other"; static const char *nvp_vtag_name[NVP_VTAGS]; static u64 nvp_vtag_bytes[NVP_VTAGS], nvp_vtag_n[NVP_VTAGS]; static int nvp_vtags;
static void nvp_vram_tag(const char *t) { nvp_vtag = t; }
static void nvp_vram_add(u64 size) {
    int i = 0; while (i < nvp_vtags && strcmp(nvp_vtag_name[i], nvp_vtag)) i++;
    if (i == nvp_vtags) { if (nvp_vtags == NVP_VTAGS) i = NVP_VTAGS - 1; else nvp_vtag_name[nvp_vtags++] = nvp_vtag; }
    nvp_vtag_bytes[i] += size; nvp_vtag_n[i]++;
}
static void nvp_vram_report(const char *who) {
    u64 t = 0; for (int i = 0; i < nvp_vtags; i++) t += nvp_vtag_bytes[i];
    for (int i = 0; i < nvp_vtags; i++)
        printf("[%s] vram %-14s %8.1f MiB in %5llu allocations\n", who, nvp_vtag_name[i], nvp_vtag_bytes[i] / 1048576.0, (unsigned long long)nvp_vtag_n[i]);
    printf("[%s] vram total allocated by this process: %.1f MiB (nvidia-smi adds the driver's context and page tables)\n", who, t / 1048576.0);
}
static u64 gpu_alloc(u64 size, int sysmem, int cpu, int contig, int wc, u32 *hMemOut) {
    u64 page = (!sysmem && size >= (8u << 20)) ? (2u << 20) : 0x1000;
    size = (size + page - 1) & ~(page - 1);
    u64 va = (cpu) ? bump(&low_va, size, page) : bump(&high_va, size, page);
    // format = PTE kind. Turing: 6 = GENERIC_MEMORY (what llm.asm/tinygrad use; on Pascal 6 is a
    // depth kind, hence nvp.h's 0). NVP_KIND overrides it for experiments.
    static int kind = -1;
    if (kind < 0) { const char *e = getenv("NVP_KIND"); kind = e ? (int)strtol(e, NULL, 0) : 6; }
    MEMALLOC m = { .owner = hRoot, .format = (u32)kind, .size = size, .alignment = page, .limit = size - 1 };
    if (sysmem) { m.type = 13; m.flags = 0xc101; m.attr = 0x1a000000; m.attr2 = 0x9; }
    else { m.type = 0; m.flags = 0x1c101; m.attr = page == 0x1000 ? (contig ? 0x10000000 : 0x18000000) : 0x19800000;
           m.attr2 = page == 0x1000 ? 0x5 : 0x00100005; }
    u32 hMem = rm_alloc(hDevice, sysmem ? NV01_MEMORY_SYSTEM : NV01_MEMORY_LOCAL_USER, &m, sizeof m);
    if (!hMem) return 0;
    if (cpu && map_cpu(hMem, size, va, sysmem, wc) != (void *)(uintptr_t)va) { STEP("  cpu map failed"); return 0; }
    UVM_EXTRANGE er = { .base = va, .length = size };
    if (uvm(UVM_CREATE_EXTERNAL_RANGE, &er, &er.rmStatus)) { STEP("  UVM_CREATE_EXTERNAL_RANGE failed"); return 0; }
    NVOS46 d = { .hClient = hRoot, .hDevice = hDevice, .hDma = hVirtMem, .hMemory = hMem, .length = size,
                 .flags = 0x00008110, .dmaOffset = va };
    if (ioctl(fd_ctl, ESC_RM_MAP_DMA, &d) < 0 || d.status) { last_status = d.status; STEP("  MAP_MEMORY_DMA failed 0x%x", d.status); return 0; }
    static UVM_MAPEXT me; memset(&me, 0, sizeof me);
    me.base = va; me.length = size; memcpy(me.attrs[0].uuid, uuid, 16); me.attrs[0].mappingType = 1;
    me.gpuAttributesCount = 1; me.rmCtrlFd = fd_ctl; me.hClient = hRoot; me.hMemory = hMem;
    if (uvm(UVM_MAP_EXTERNAL_ALLOCATION, &me, &me.rmStatus)) { STEP("  UVM_MAP_EXTERNAL_ALLOCATION failed"); return 0; }
    if (hMemOut) *hMemOut = hMem;
    if (!sysmem) nvp_vram_add(size);
    return va;
}


static u64 g_notifier_va;            // channel error notifier (CPU-mapped), dumped on timeouts
static volatile u32 *g_userd;        // Turing: client USERD in the GPFIFO buffer at +0x80000 (GPPut at 0x8c)
static volatile u32 *g_doorbell;     // Turing: TURING_USERMODE_A + 0x90 (NOTIFY_CHANNEL_PENDING)
static u32 g_token;                  // Turing: the channel's work submit token
static u64 *g_ring;                  // GPFIFO ring (VRAM, BAR1 WC)
static u32 g_put;
static u32 g_cls;
static int g_verbose = 1;

static inline void wmb(void) { __asm__ volatile("sfence" ::: "memory"); }

// sysmem buffer, CPU pointer == GPU VA
static void *nvp_sys(u64 size) { u64 va = gpu_alloc(size, 1, 1, 0, 0, NULL); if (!va) DIE("sysmem alloc %llu", (unsigned long long)size); return (void *)(uintptr_t)va; }
// VRAM buffer mapped write-combined through BAR1 (keep these small: BAR1 is 256 MiB), CPU pointer == GPU VA
static void *nvp_vram_mapped(u64 size) { u64 va = gpu_alloc(size, 0, 1, 1, 1, NULL); if (!va) DIE("bar1 vram alloc %llu", (unsigned long long)size); return (void *)(uintptr_t)va; }
// VRAM buffer, GPU only
static u64 nvp_vram(u64 size) { u64 va = gpu_alloc(size, 0, 0, 0, 0, NULL); if (!va) DIE("vram alloc %llu MiB", (unsigned long long)(size >> 20)); return va; }

static u32 g_uvm_mm_status;   // UVM_MM_INITIALIZE result (0 = ok), informational
static void nvp_init(int gpu_index) {
    fd_ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    fd_uvm = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    fd_uvm2 = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    if (fd_ctl < 0 || fd_uvm < 0 || fd_uvm2 < 0) DIE("open /dev/nvidiactl or /dev/nvidia-uvm");
    char ver[64] = {0};
    { FILE *pv = popen("grep -o -m1 '[0-9]\\+\\.[0-9]\\+\\.[0-9]\\+' /proc/driver/nvidia/version", "r");   // closed and Open Kernel Module lines
      if (pv) { if (fgets(ver, sizeof ver, pv)) ver[strcspn(ver, "\n")] = 0; pclose(pv); } }
    // ABI + GPU guard: the structs above are for driver 580.178.04 and the launch path for Turing
    // (MC arch 0x160). Anything else stops here (NVP_ALLOW_UNTESTED_DRIVER=1 overrides both).
    { static const char *tested[] = {"580.178.04"};
      int ok = 0; for (unsigned i = 0; i < sizeof tested / sizeof *tested; i++) ok |= !strcmp(ver, tested[i]);
      if (!ok && !getenv("NVP_ALLOW_UNTESTED_DRIVER"))
          DIE("driver '%s' is untested (nvt.h is checked against 580.178.04 only); set NVP_ALLOW_UNTESTED_DRIVER=1 to try anyway", ver); }
    rm_api_version_t rv = { .cmd = 0 }; memcpy(rv.ver, ver, sizeof rv.ver - 1);
    if (ioctl(fd_ctl, ESC_CHECK_VERSION, &rv) < 0 || rv.reply != 1)   // NV_RM_API_VERSION_REPLY_RECOGNIZED
        DIE("RM API version check failed for '%s' (reply %u)", ver, rv.reply);
    if (!(hRoot = rm_alloc(0, NV01_ROOT_CLIENT, NULL, 0))) DIE("root client");
    UVM_INIT ui = {0};
    if (uvm(UVM_INITIALIZE, &ui, &ui.rmStatus)) DIE("UVM_INITIALIZE");
    UVM_MMINIT mi = { .uvmFd = fd_uvm };
    // UVM_MM_INITIALIZE is optional here: on 550.163.01 it returns status 0x10006 and every engine
    // works regardless (we never use UVM-managed memory). Record the status, don't fail on it.
    if (ioctl(fd_uvm2, UVM_MM_INITIALIZE, &mi) < 0 || mi.rmStatus) g_uvm_mm_status = mi.rmStatus ? mi.rmStatus : 0xffffffffu;
    static card_info_t ci[64];
    if (ioctl(fd_ctl, ESC_CARD_INFO, ci) < 0) DIE("CARD_INFO");
    // NVP_GPU=n picks the n-th GPU in RM's list (PCI bus order) for engines that call nvp_init(0); with
    // CUDA_DEVICE_ORDER=PCI_BUS_ID the same n is llama.cpp's CUDA_VISIBLE_DEVICES=n (both T4s of a Kaggle box)
    if (getenv("NVP_GPU")) gpu_index = atoi(getenv("NVP_GPU"));
    int found = 0, idx = 0; u32 gpu_id = 0;
    for (int i = 0; i < 64; i++) if (ci[i].valid && idx++ == gpu_index) { gpu_id = ci[i].gpu_id; gpu_minor = ci[i].minor_number; found = 1;
        if (getenv("NVP_GPU")) fprintf(stderr, "[nvt] GPU %d = /dev/nvidia%u, PCI %04x:%02x:%02x.%u\n", gpu_index, gpu_minor, ci[i].pci_domain, ci[i].bus, ci[i].slot, ci[i].func);
        break; }
    if (!found) DIE("no GPU %d", gpu_index);
    if (open_dev_registered() < 0) DIE("open /dev/nvidia%d", gpu_minor);   // kept open for the process lifetime
    IDINFO_V2 id = { .gpuId = gpu_id };
    if (rm_control(hRoot, 0x205, &id, sizeof id)) DIE("GET_ID_INFO_V2");
    NV0080_ALLOC dp = { .deviceId = id.deviceInstance, .hClientShare = hRoot };
    if (!(hDevice = rm_alloc(hRoot, NV01_DEVICE_0, &dp, sizeof dp))) DIE("NV01_DEVICE_0");
    u32 sd = 0;
    if (!(hSubdev = rm_alloc(hDevice, NV20_SUBDEVICE_0, &sd, sizeof sd))) DIE("NV20_SUBDEVICE_0");
    { struct { u32 arch, impl, rev; u8 subrev, pad[3]; } ai = {0};
      if (rm_control(hSubdev, 0x20801701, &ai, sizeof ai) == 0 && ai.arch != 0x160 && !getenv("NVP_ALLOW_UNTESTED_DRIVER"))
          DIE("GPU architecture 0x%x is not Turing (0x160); this runtime is Turing-only", ai.arch); }
    MEMVIRT mv = { .limit = 0x0001ffffffffffffull };
    if (!(hVirtMem = rm_alloc(hDevice, NV01_MEMORY_VIRTUAL, &mv, sizeof mv))) DIE("NV01_MEMORY_VIRTUAL");
    // Turing: the doorbell page
    if (!(hUsermode = rm_alloc(hSubdev, TURING_USERMODE_A, NULL, 0))) DIE("TURING_USERMODE_A");
    u8 *um = map_obj(hUsermode, 0x10000, 0x10000, 2);
    if (!um) DIE("map usermode");
    g_doorbell = (volatile u32 *)(um + 0x90);
    VASPACE vs = { .flags = 0x48, .vaSize = 0x0001fffffb000000ull, .vaBase = 0x1000 };
    if (!(hVASpace = rm_alloc(hDevice, FERMI_VASPACE_A, &vs, sizeof vs))) DIE("FERMI_VASPACE_A");
    GIDINFO gi = { .flags = 2, .length = 16 };
    if (rm_control(hSubdev, 0x2080014a, &gi, sizeof gi)) DIE("GET_GID_INFO");
    memcpy(uuid, gi.data, 16);
    UVM_REGGPU rg = { .rmCtrlFd = -1 }; memcpy(rg.uuid, uuid, 16);
    if (uvm(UVM_REGISTER_GPU, &rg, &rg.rmStatus)) DIE("UVM_REGISTER_GPU");
    UVM_REGVA rva = { .rmCtrlFd = fd_ctl, .hClient = hRoot, .hVaSpace = hVASpace }; memcpy(rva.uuid, uuid, 16);
    if (uvm(UVM_REGISTER_GPU_VASPACE, &rva, &rva.rmStatus)) DIE("UVM_REGISTER_GPU_VASPACE");
    CHGRP cg = { .hVASpace = hVASpace, .engineType = 1 };
    if (!(hChGrp = rm_alloc(hDevice, KEPLER_CHANNEL_GROUP_A, &cg, sizeof cg))) DIE("KEPLER_CHANNEL_GROUP_A");
    // Turing: async subcontext works (on Pascal it gave Xid 13)
    CTXSHARE cs = { .hVASpace = hVASpace, .flags = 1 };
    if (!(hCtxShare = rm_alloc(hChGrp, FERMI_CONTEXT_SHARE_A, &cs, sizeof cs))) DIE("FERMI_CONTEXT_SHARE_A");
    u32 hGpfifoMem = 0, hNotifier = 0;
    u64 gpfifo = gpu_alloc(1u << 20, 0, 1, 1, 1, &hGpfifoMem);
    if (!gpfifo) DIE("GPFIFO ring");
    if (!(g_notifier_va = gpu_alloc(4u << 20, 1, 1, 0, 0, &hNotifier))) DIE("error notifier");   // CPU-mapped: read on timeouts
    CHANALLOC ch; memset(&ch, 0, sizeof ch);
    ch.hObjectError = hNotifier; ch.hObjectBuffer = hGpfifoMem; ch.gpFifoOffset = gpfifo; ch.gpFifoEntries = 0x10000;
    ch.hContextShare = hCtxShare;
    ch.hUserdMemory[0] = hGpfifoMem; ch.userdOffset[0] = 0x80000;   // Turing: client USERD after the 512 KiB ring
    ch.engineType = 1;
    if (!(hChan = rm_alloc(hChGrp, TURING_CHANNEL_GPFIFO_A, &ch, sizeof ch))) DIE("TURING_CHANNEL_GPFIFO_A");
    g_cls = TURING_COMPUTE_A;
    if (!(hCompute = rm_alloc(hChan, g_cls, NULL, 0))) DIE("TURING_COMPUTE_A");
    if (rm_control(hChan, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &g_token, sizeof g_token)) DIE("GET_WORK_SUBMIT_TOKEN");
    UVM_REGCH rc = { .rmCtrlFd = fd_ctl, .hClient = hRoot, .hChannel = hChan, .base = bump(&low_va, 0x4000000, 0x1000), .length = 0x4000000 };
    memcpy(rc.uuid, uuid, 16);
    { int r = uvm(UVM_REGISTER_CHANNEL, &rc, &rc.rmStatus); if (r) STEP("warning: UVM_REGISTER_CHANNEL returned %d (rmStatus 0x%x)", r, rc.rmStatus); }   // reported, not fatal (as nvp.h)
    u8 sched[3] = {1, 0, 0};   // 580: bEnable, bSkipSubmit, bSkipEnable
    if (rm_control(hChGrp, 0xa06c0101, sched, sizeof sched)) DIE("GPFIFO_SCHEDULE");
    g_userd = (volatile u32 *)(uintptr_t)(gpfifo + 0x80000); g_ring = (u64 *)(uintptr_t)gpfifo; g_put = 0;
    if (g_verbose) STEP("GPU ready: driver %s, Turing compute class 0x%x, doorbell token 0x%x, no libcuda", ver, g_cls, g_token);
}

// ---------------------------------------------------------------------------
// pushbuffers
typedef struct { u32 *p; u64 va; u32 n, cap; } pb_t;
static void pb_init(pb_t *b, u32 *mem, u64 va, u32 cap) { b->p = mem; b->va = va; b->n = 0; b->cap = cap; }
static inline void pb_push(pb_t *b, u32 v) { if (b->n >= b->cap) DIE("pushbuffer full"); b->p[b->n++] = v; }
static inline void pb_mthd(pb_t *b, int subc, u32 mthd, int n) { pb_push(b, HDR(subc, mthd, n)); }

// GPFIFO entry for dwords [start, end) of b; no wait
// Timeout diagnostics (Kaggle has no journalctl/dmesg, so no Xid lines): the channel's error notifier
// (RM writes NvNotification {timestamp, info32, info16, status} there when the channel faults) and the
// last 32 submits and waits.
static struct { char kind; u32 a, b, c; const char *what; } g_hist[32]; static unsigned g_nhist;
static void hist(char k, u32 a, u32 b, u32 c, const char *w) { unsigned i = g_nhist++ & 31; g_hist[i].kind = k; g_hist[i].a = a; g_hist[i].b = b; g_hist[i].c = c; g_hist[i].what = w; }
static void nvt_dump_diag(void) {
    if (g_notifier_va) {
        volatile u32 *n = (volatile u32 *)(uintptr_t)g_notifier_va;
        for (int i = 0; i < 4; i++)
            printf("[nvt] error notifier[%d]: time %08x%08x info32 0x%x info16 0x%x status 0x%x\n", i, n[i * 4 + 1], n[i * 4], n[i * 4 + 2], n[i * 4 + 3] & 0xffff, n[i * 4 + 3] >> 16);
    }
    unsigned n0 = g_nhist > 32 ? g_nhist - 32 : 0;
    for (unsigned i = n0; i < g_nhist; i++) {
        unsigned j = i & 31;
        if (g_hist[j].kind == 's') printf("[nvt] hist %u: submit dwords [%u, %u) put %u\n", i, g_hist[j].a, g_hist[j].b, g_hist[j].c);
        else printf("[nvt] hist %u: wait %s for %u (sem was %u)\n", i, g_hist[j].what, g_hist[j].a, g_hist[j].b);
    }
}
static void nvp_submit(const pb_t *b, u32 start, u32 end) {
    hist('s', start, end, g_put + 1, 0);
    if (end <= start) { printf("[nvt] FAIL: empty submit [%u, %u)\n", start, end); nvt_dump_diag(); exit(1); }
    g_ring[g_put & 0xffff] = (b->va + start * 4) | ((u64)(end - start) << 42) | (1ull << 41);
    g_put++;
    wmb();
    g_userd[0x8c / 4] = g_put & 0xffff;
    wmb();
    *g_doorbell = g_token;   // Turing: ring the doorbell
}
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
// NVP_WAIT_US=n: poll every n us with nanosleep (default 50; 0 = spin a core), as in ../pascal/nvp.h.
// g_wait_s accumulates the wall time spent in here (host idle time, for the host-overhead report).
static double g_wait_s; static int g_wait_us = -1;
static void nvp_wait(volatile u32 *sem, u32 val, double timeout_s, const char *what) {
    if (g_wait_us < 0) { const char *e = getenv("NVP_WAIT_US"); g_wait_us = e ? atoi(e) : 50; }
    double t0 = now_s();
    hist('w', val, *sem, 0, what);
    struct timespec ts = {0, (long)g_wait_us * 1000};
    while ((int32_t)(*sem - val) < 0) {
        if (g_wait_us > 0) nanosleep(&ts, NULL);
        if (now_s() - t0 > timeout_s) {
            printf("[nvt] FAIL: %s timed out: sem=%u want %u GPGet=%u GPPut=%u (check: journalctl -k | grep Xid)\n",
                   what, *sem, val, g_userd[0x88 / 4], g_userd[0x8c / 4]);
            nvt_dump_diag();
            exit(1);
        }
    }
    g_wait_s += now_s() - t0;
}
static double cpu_s(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
// host semaphore release (4-byte payload, waits for idle before writing)
static void pb_sem_release(pb_t *b, u64 sem_va, u32 val) {
    pb_mthd(b, 0, C46F_SEMAPHOREA, 4); pb_push(b, (u32)(sem_va >> 32)); pb_push(b, (u32)sem_va); pb_push(b, val); pb_push(b, 0x2u | (1u << 24));
    pb_mthd(b, 0, C46F_NON_STALL_INTR, 1); pb_push(b, 0);
}

// ---------------------------------------------------------------------------
// cubin modules
typedef struct {
    char name[48];
    u32 code_off;         // offset from the program region base
    u32 regs, shmem, param_off, param_size;
    u64 cb2_va; u32 cb2_size;
    u32 crs, local;       // EIATTR_CRS_STACK_SIZE (per warp), per-thread local frame
    u32 spills;           // LDL / STL instructions in the code (register spills; see mod_load)
} kern_t;
#define NVP_CBUF0_BYTES 768u
#define NVP_QMD_SLOT (256u + NVP_CBUF0_BYTES)
#define NVP_QMD_POOL(b) ((u32)((u64)(b) / 768u * NVP_QMD_SLOT))   // a pool sized for 768 B slots, same launch count
typedef struct { kern_t k[512]; int n; u64 code_va; u8 *code; u32 code_used; } module_t;

static kern_t *mod_get(module_t *m, const char *name) {
    for (int i = 0; i < m->n; i++) if (!strcmp(m->k[i].name, name)) return &m->k[i];
    DIE("kernel %s not in module", name);
}

// parse .nv.info.<kernel>: EIATTR_PARAM_CBANK (0x0a) gives the param offset/size in c[0]
static void parse_info(const u8 *p, u64 n, kern_t *k) {
    k->param_off = 0x160; k->param_size = 0;   // Turing: params at 0x160
    for (u64 i = 0; i + 4 <= n;) {
        u8 fmt = p[i], attr = p[i + 1];
        if (fmt == 0x04) {
            uint16_t sz; memcpy(&sz, p + i + 2, 2);
            if (i + 4 + sz > n) DIE("%s: .nv.info attribute 0x%x overruns its section", k->name, attr);
            if (attr == 0x0a && sz >= 8) { uint16_t o, z; memcpy(&o, p + i + 8, 2); memcpy(&z, p + i + 10, 2); k->param_off = o; k->param_size = z; }
            if (attr == 0x1e && sz >= 4) memcpy(&k->crs, p + i + 4, 4);                   // EIATTR_CRS_STACK_SIZE
            if ((attr == 0x11 || attr == 0x12 || attr == 0x23) && sz >= 8) {             // FRAME / MIN_STACK / MAX_STACK
                u32 v; memcpy(&v, p + i + 8, 4); if (v > k->local) k->local = v; }
            i += 4 + sz;
        } else if (fmt == 0x03) i += 4;      // EIFMT_HVAL
        else if (fmt == 0x02) i += 4;        // EIFMT_BVAL (padded)
        else if (fmt == 0x01) i += 4;        // EIFMT_NVAL
        else break;
    }
    if (k->param_off < 0x20 || k->param_off + k->param_size > NVP_CBUF0_BYTES - 16) DIE("%s: params at 0x%x+%u do not fit cbuf0", k->name, k->param_off, k->param_size);
}
#define NVP_CODE_BYTES (8u << 20)   // sm_75 code is ~5 MB for the merged port line (128-bit instructions)
#define NVP_CB2_BYTES (64u << 10)
// load an sm_75 cubin: every section header, offset and size is checked against the file before use
static void mod_load(module_t *m, const char *path, void *(*alloc_mapped)(u64)) {
    FILE *f = fopen(path, "rb"); if (!f) DIE("open %s", path);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n < (long)sizeof(Elf64_Ehdr) || n > (64l << 20)) DIE("%s: size %ld is not a cubin", path, n);
    u8 *buf = malloc(n); if (!buf || fread(buf, 1, n, f) != (size_t)n) DIE("read %s", path); fclose(f);
    Elf64_Ehdr *eh = (Elf64_Ehdr *)buf;
    if (memcmp(eh->e_ident, ELFMAG, SELFMAG) || eh->e_ident[EI_CLASS] != ELFCLASS64 || eh->e_machine != 190 /* EM_CUDA */)
        DIE("%s: not a 64-bit CUDA ELF", path);
    if (eh->e_shentsize != sizeof(Elf64_Shdr) || eh->e_shnum == 0 || eh->e_shoff > (u64)n ||
        (u64)eh->e_shnum * sizeof(Elf64_Shdr) > (u64)n - eh->e_shoff || eh->e_shstrndx >= eh->e_shnum)
        DIE("%s: bad section header table", path);
    Elf64_Shdr *sh = (Elf64_Shdr *)(buf + eh->e_shoff);
    for (int i = 0; i < eh->e_shnum; i++)
        if (sh[i].sh_type != SHT_NOBITS && (sh[i].sh_offset > (u64)n || sh[i].sh_size > (u64)n - sh[i].sh_offset))
            DIE("%s: section %d overruns the file", path, i);
    const char *str = (const char *)buf + sh[eh->e_shstrndx].sh_offset;
    u64 strsz = sh[eh->e_shstrndx].sh_size;
    if (strsz == 0 || str[strsz - 1] != 0) DIE("%s: section name table is not terminated", path);
    for (int i = 0; i < eh->e_shnum; i++) if (sh[i].sh_name >= strsz) DIE("%s: section %d name out of range", path, i);
    memset(m, 0, sizeof *m);
    m->code = alloc_mapped(NVP_CODE_BYTES); m->code_va = (u64)(uintptr_t)m->code;
    u8 *cb2 = alloc_mapped(NVP_CB2_BYTES); u32 cb2_used = 0;
    for (int i = 0; i < eh->e_shnum; i++) {
        const char *sn = str + sh[i].sh_name;
        if (strncmp(sn, ".text.", 6)) continue;
        if (m->n >= (int)(sizeof m->k / sizeof m->k[0])) DIE("%s: more than %d kernels", path, (int)(sizeof m->k / sizeof m->k[0]));
        kern_t *k = &m->k[m->n++];
        snprintf(k->name, sizeof k->name, "%s", sn + 6);
        k->regs = sh[i].sh_info >> 24;
        m->code_used = (m->code_used + 255) & ~255u;
        if ((u64)m->code_used + sh[i].sh_size + 4096 > NVP_CODE_BYTES) DIE("%s: code does not fit the %u-byte code buffer", path, NVP_CODE_BYTES);
        k->code_off = m->code_used;
        memcpy(m->code + m->code_used, buf + sh[i].sh_offset, sh[i].sh_size);
        m->code_used += sh[i].sh_size;
        char want[96];
        for (int j = 0; j < eh->e_shnum; j++) {
            const char *s2 = str + sh[j].sh_name;
            snprintf(want, sizeof want, ".nv.shared.%s", k->name);
            if (!strcmp(s2, want)) k->shmem = sh[j].sh_size;
            snprintf(want, sizeof want, ".nv.info.%s", k->name);
            if (!strcmp(s2, want)) parse_info(buf + sh[j].sh_offset, sh[j].sh_size, k);
            snprintf(want, sizeof want, ".nv.constant2.%s", k->name);
            if (!strcmp(s2, want)) {
                cb2_used = (cb2_used + 255) & ~255u;
                if ((u64)cb2_used + sh[j].sh_size > NVP_CB2_BYTES) DIE("%s: constant bank 2 data does not fit", path);
                memcpy(cb2 + cb2_used, buf + sh[j].sh_offset, sh[j].sh_size);
                k->cb2_va = (u64)(uintptr_t)cb2 + cb2_used; k->cb2_size = sh[j].sh_size; cb2_used += sh[j].sh_size;
            }
        }
        if (k->shmem > 48u * 1024) DIE("%s: %u bytes of shared memory", k->name, k->shmem);
        // register spills (as ../pascal/nvp.h: a spilling kernel's frame size is not in its own .nv.info section, so
        // k->local stays 0 and the launch faults). sm_7x code: 128-bit instructions, opcode in the low 12 bits of
        // the first 64-bit word; LDL 0x983, STL 0x387.
        for (u64 o = 0; o + 16 <= sh[i].sh_size; o += 16) {
            u64 w; memcpy(&w, buf + sh[i].sh_offset + o, 8);
            u32 op = (u32)(w & 0xfff);
            if (op == 0x983 || op == 0x387) k->spills++;
        }
    }
    if (m->n == 0) DIE("%s: no kernels", path);
    memset(m->code + m->code_used, 0, 4096);   // the instruction prefetcher reads past the end
    wmb();
    free(buf);
}

// local memory: 32 threads x NVP_LOCAL_PER_THREAD per warp, 64 warps per SM, one unit per TPC (2 SMs);
// the buffer holds 64 units (the T4 has 20 TPCs). Turing: no CRS stack in local memory.
#define NVP_LOCAL_PER_THREAD 256u
#define NVP_LMEM_UNIT (2ull * 64 * 32 * NVP_LOCAL_PER_THREAD)
#define NVP_LMEM_BYTES (64 * NVP_LMEM_UNIT)
// compute engine init on subchannel 1. lmem_total = size of the buffer at lmem. code_va is unused on
// Turing (each QMD carries its absolute program address) but kept for nvp.h's signature.
static u64 g_code_base;
static void nvp_compute_init(pb_t *b, u64 lmem, u64 lmem_total, u64 code_va) {
    if (lmem_total < NVP_LMEM_BYTES) DIE("local memory buffer too small");
    g_code_base = code_va;
    u64 lsz = NVP_LMEM_UNIT;
    pb_mthd(b, 1, C5C0_SET_OBJECT, 1); pb_push(b, g_cls);
    pb_mthd(b, 1, C5C0_SET_SHADER_LOCAL_MEMORY_A, 2); pb_push(b, (u32)(lmem >> 32)); pb_push(b, (u32)lmem);
    pb_mthd(b, 1, C5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3); pb_push(b, (u32)(lsz >> 32)); pb_push(b, (u32)lsz); pb_push(b, 0xff);
    pb_mthd(b, 1, C5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2); pb_push(b, (u32)(NVT_LOCAL_WINDOW >> 32)); pb_push(b, (u32)NVT_LOCAL_WINDOW);
    pb_mthd(b, 1, C5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2); pb_push(b, (u32)(NVT_SHARED_WINDOW >> 32)); pb_push(b, (u32)NVT_SHARED_WINDOW);
    pb_mthd(b, 1, C5C0_SET_SPA_VERSION, 1); pb_push(b, 0x0705);
}

// QMD experiment knobs (unit tests sweep them)
static int g_qmd_resume = 0, g_qmd_regs_min = 16, g_qmd_seq = 0;
// launch descriptors live in a BAR1-mapped pool: 256 B QMD + 768 B cbuf0 each (NVP_QMD_SLOT). Turing's param bank
// starts at 0x160, so a 512 B cbuf0 left 144 B of params and the K/V-quant rope kernels (164 B) could not load (Kaggle
// v8, 2026-12-12); Pascal (0x140, nvp.h) keeps 512 B / 768 B slots.
typedef struct { u8 *mem; u64 va; u32 used, cap; } qpool_t;
#define C5C0_WAIT_FOR_IDLE 0x110

// append a launch (and a WAIT_FOR_IDLE so the next launch sees its results)
static void nvp_launch(pb_t *b, qpool_t *qp, const module_t *m, const kern_t *k, u32 gx, u32 gy, u32 bx, u32 dyn_shmem,
                       const void *params, u32 psize) {
    if (qp->used + NVP_QMD_SLOT > qp->cap) DIE("QMD pool full");
    u32 *qmd = (u32 *)(qp->mem + qp->used); u64 qmd_va = qp->va + qp->used;
    u8 *cb0 = qp->mem + qp->used + 256; u64 cb0_va = qmd_va + 256;
    qp->used += NVP_QMD_SLOT;
    memset(qmd, 0, 256); memset(cb0, 0, NVP_CBUF0_BYTES);
    if (k->param_size && psize > k->param_size) DIE("%s: %u param bytes, kernel takes %u", k->name, psize, k->param_size);
    // Turing (sm_75, measured on the T4 by tprobe.c): %ntid at c[0][0x0..0x8], %nctaid at c[0][0xc..0x14].
    // 0x18/0x20 hold the shared/local window bases and 0x28 the initial local stack top (tinygrad's layout).
    *(u32 *)(cb0 + 0x0) = bx; *(u32 *)(cb0 + 0x4) = 1; *(u32 *)(cb0 + 0x8) = 1;
    *(u32 *)(cb0 + 0xc) = gx; *(u32 *)(cb0 + 0x10) = gy; *(u32 *)(cb0 + 0x14) = 1;
    *(u64 *)(cb0 + 0x18) = NVT_SHARED_WINDOW; *(u64 *)(cb0 + 0x20) = NVT_LOCAL_WINDOW; *(u64 *)(cb0 + 0x28) = 0xfffdc0;
    if (k->param_off < 0x30) DIE("%s: params at 0x%x overlap the driver constants", k->name, k->param_off);
    memcpy(cb0 + k->param_off, params, psize);
    u32 shmem = (k->shmem + dyn_shmem + 255) & ~255u;
    if (shmem > 64 * 1024) DIE("%s: %u B shared memory, Turing allows 64 KiB", k->name, shmem);
    u32 smem_cfg = shmem <= 32 * 1024 ? 32 / 4 + 1 : 64 / 4 + 1, smem_max = 64 / 4 + 1;   // encoded KB/4 + 1
    static int l1 = -1; if (l1 < 0) { const char *e = getenv("NVP_L1"); l1 = e ? atoi(e) : 1; }
    qmd[4] = 0x3f | (l1 ? 0x40 : 0);     // QMD_GROUP_ID 0x3f | SM_GLOBAL_CACHING_ENABLE
    qmd[5] = 0x20000000u | 0x80000000u;  // INVALIDATE_SHADER_DATA_CACHE | INVALIDATE_SHADER_CONSTANT_CACHE
    qmd[11] = 0x44030000;
    qmd[12] = gx; qmd[13] = gy; qmd[14] = 1;
    qmd[17] = shmem | (smem_cfg << 18) | (smem_max << 25);   // SHARED_MEMORY_SIZE | MIN/MAX_SM_CONFIG_SHARED_MEM_SIZE
    qmd[18] = 0x23 | (bx << 16);         // Turing: QMD v02_03
    qmd[19] = 1 | (1u << 16);
    u32 regs = (k->regs + 1) & ~1u; if (regs < (u32)g_qmd_regs_min) regs = g_qmd_regs_min;
    // CONSTANT_BUFFER_VALID(0), (2) | REGISTER_COUNT_V | TARGET_SM_CONFIG_SHARED_MEM_SIZE
    qmd[20] = 1 | (k->cb2_size ? 4 : 0) | (regs << 8) | (smem_cfg << 17);
    u32 low = (k->local + 15) & ~15u;
    if (low > NVP_LOCAL_PER_THREAD) DIE("%s: local %u too big", k->name, k->local);
    // as nvp.h: per-thread local frames faulted on Pascal (Xid 13) and are untested on Turing; the Qwen3 kernels use none
    if (k->spills && !getenv("NVP_ALLOW_LOCAL"))
        DIE("%s: spills registers to local memory (%u LDL/STL instructions), which faults on this driver path; "
            "use a variant without spills (NVP_ALLOW_LOCAL=1 to try anyway)", k->name, k->spills);
    if (low && !getenv("NVP_ALLOW_LOCAL")) DIE("%s: uses %u bytes of per-thread local memory, untested on this driver path "
                                              "(NVP_ALLOW_LOCAL=1 to try anyway)", k->name, k->local);
    qmd[29] = low | (1u << 27);          // SHADER_LOCAL_MEMORY_LOW_SIZE | BARRIER_COUNT 1
    if (g_qmd_resume) { qmd[6] = gx; qmd[7] = gy | (1u << 16); }
    if (g_qmd_seq) qmd[11] |= 1u << 18;
    qmd[30] = regs << 24;                // REGISTER_COUNT
    qmd[31] = 0x75u << 24;               // SASS_VERSION; Turing: no CRS size
    qmd[32] = (u32)cb0_va; qmd[33] = (u32)(cb0_va >> 32) | (1u << 18) | ((NVP_CBUF0_BYTES >> 4) << 19);
    if (k->cb2_size) { u32 s = (k->cb2_size + 15) & ~15u;
        qmd[36] = (u32)k->cb2_va; qmd[37] = (u32)(k->cb2_va >> 32) | ((s >> 4) << 19); }
    // Turing: absolute program address. code_off is relative to the main module's code (qwen3_pascal.c
    // rebases test-module kernels onto it), so the base is the code_va given to nvp_compute_init.
    u64 prog = g_code_base + k->code_off;
    qmd[48] = (u32)prog; qmd[49] = (u32)(prog >> 32);
    (void)m;
    pb_mthd(b, 1, C5C0_SEND_PCAS_A, 1); pb_push(b, (u32)(qmd_va >> 8));
    pb_mthd(b, 1, C5C0_SEND_SIGNALING_PCAS_B, 1); pb_push(b, 3);
    pb_mthd(b, 1, C5C0_WAIT_FOR_IDLE, 1); pb_push(b, 0);
}

// kernel parameter packing (CUDA ABI: natural alignment)
typedef struct { u8 b[256]; u32 n; } params_t;
static void P_u64(params_t *p, u64 v) { p->n = (p->n + 7) & ~7u; memcpy(p->b + p->n, &v, 8); p->n += 8; }
static void P_u32(params_t *p, u32 v) { p->n = (p->n + 3) & ~3u; memcpy(p->b + p->n, &v, 4); p->n += 4; }
static void P_f32(params_t *p, float v) { p->n = (p->n + 3) & ~3u; memcpy(p->b + p->n, &v, 4); p->n += 4; }

// Pascal-named methods that engine code outside the header uses (bonsai/prof.h): Turing's c46f / c5c0
// have the same offsets for these.
#ifndef C06F_SEMAPHOREA
#define C06F_SEMAPHOREA C46F_SEMAPHOREA
#define C06F_NON_STALL_INTR C46F_NON_STALL_INTR
#define C1C0_SEND_PCAS_A C5C0_SEND_PCAS_A
#define C1C0_WAIT_FOR_IDLE C5C0_WAIT_FOR_IDLE
#define C1C0_INVALIDATE_SHADER_CACHES_NO_WFI C5C0_INVALIDATE_SHADER_CACHES_NO_WFI
#endif
