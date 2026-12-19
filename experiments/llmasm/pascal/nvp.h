// nvp.h - minimal no-CUDA compute runtime for Pascal (GTX 10xx), proprietary driver 550.x.
// Extracted from probe.c (which passed on the GTX 1060 Max-Q on 2026-12-05). Single-header:
// device bring-up, memory, cubin module loading, QMD v02_01 launches, pushbuffers.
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

// ---- RM structs, driver 550.163.01 layouts (checked against its headers) ----
typedef struct { u8 valid, pad0[3]; u32 pci_domain; u8 bus, slot, func, pad1; uint16_t vendor_id, device_id; u32 gpu_id;
                 uint16_t irq, pad2; u64 reg_address, reg_size, fb_address, fb_size; u32 minor_number; u8 dev_name[10]; u8 pad3[2]; } card_info_t; // 72
typedef struct { u32 hRoot, hObjectParent, hObjectNew, hClass; u64 pAllocParms; u32 paramsSize; u32 status; } NVOS21; // 32
typedef struct { u32 hClient, hObject, cmd, flags; u64 params; u32 paramsSize; u32 status; } NVOS54; // 32
typedef struct { u32 hClient, hDevice, hMemory, pad; u64 offset, length, pLinearAddress; u32 status, flags; u32 fd; u32 pad2; } NVOS33FD; // 56
typedef struct { u32 hClient, hDevice, hDma, hMemory; u64 offset, length; u32 flags, flags2; u64 dmaOffset; u32 status, pad; } NVOS46; // 56
// 580 ABI (R580 = last Pascal branch, also what nvdriver speaks): kindOverride inserted before dmaOffset
typedef struct { u32 hClient, hDevice, hDma, hMemory; u64 offset, length; u32 flags, flags2, kindOverride, pad; u64 dmaOffset; u32 status, pad2; } NVOS46_580; // 64
typedef struct { u32 hRoot, hObjectParent, hObjectOld, status; } NVOS00; // 16
typedef struct { u32 cmd, reply; char ver[64]; } rm_api_version_t; // 72
typedef struct { u32 deviceId, hClientShare, hTargetClient, hTargetDevice, flags, pad; u64 vaSpaceSize, vaStartInternal, vaLimitInternal; u32 vaMode, pad2; } NV0080_ALLOC; // 56
typedef struct { u64 offset, limit; u32 hVASpace, pad; } MEMVIRT; // 24
typedef struct { u32 index, flags; u64 vaSize, vaStartInternal, vaLimitInternal; u32 bigPageSize, pad; u64 vaBase; u32 pasid, pad2; } VASPACE; // 48 on 550, 56 on 580 (pasid): size sent per ABI
typedef struct { u32 owner, type, flags, width, height; int32_t pitch; u32 attr, attr2, format, comprCovg, zcullCovg, pad;
                 u64 rangeLo, rangeHi, size, alignment, offset, limit, address; u32 ctagOffset, hVASpace, internalflags, tag; int32_t numaNode; u32 pad2; } MEMALLOC; // 128
typedef struct { u32 hObjectError, hObjectEccError, hVASpace, engineType; u8 bVgpu; u8 pad[3]; } CHGRP; // 20
typedef struct { u32 hVASpace, flags, subctxId; } CTXSHARE; // 12
typedef struct { u32 hObjectError, hObjectBuffer; u64 gpFifoOffset; u32 gpFifoEntries, flags, hContextShare, hVASpace;
                 u32 hUserdMemory[8]; u64 userdOffset[8]; u32 engineType, cid, subDeviceId, hObjectEccError;
                 u8 rest[368 - 144]; } CHANALLOC; // 360 on 550, 368 on 580 (tpcConfigID): size sent per ABI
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
_Static_assert(sizeof(NVOS46) == 56, "46"); _Static_assert(sizeof(NVOS46_580) == 64, "46_580"); _Static_assert(sizeof(NV0080_ALLOC) == 56, "0080");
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
#define ESC_RM_MAP_DMA_580 IOWR(0x57, sizeof(NVOS46_580))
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
#define PASCAL_CHANNEL_GPFIFO_A 0xc06f
#define PASCAL_COMPUTE_A 0xc0c0
#define PASCAL_COMPUTE_B 0xc1c0

// pushbuffer methods
#define HDR(subc, mthd, n) (0x20000000u | ((u32)(n) << 16) | ((subc) << 13) | ((mthd) >> 2))
#define C06F_SEMAPHOREA 0x10
#define C06F_NON_STALL_INTR 0x20
#define C1C0_SET_OBJECT 0x0
#define C1C0_SET_SHADER_SHARED_MEMORY_WINDOW 0x214
#define C1C0_INVALIDATE_SHADER_CACHES 0x21c
#define C1C0_SEND_PCAS_A 0x2b4
#define C1C0_SEND_SIGNALING_PCAS_B 0x2bc
#define C1C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A 0x2e4
#define C1C0_SET_SHADER_LOCAL_MEMORY_THROTTLED_A 0x2f0
#define C1C0_SET_SPA_VERSION 0x310
#define C1C0_SET_SHADER_LOCAL_MEMORY_WINDOW 0x77c
#define C1C0_SET_SHADER_LOCAL_MEMORY_A 0x790
#define C1C0_SET_PROGRAM_REGION_A 0x1608
#define C1C0_INVALIDATE_SHADER_CACHES_NO_WFI 0x1698

static int fd_ctl = -1, fd_uvm = -1, fd_uvm2 = -1, gpu_minor;
static u32 hRoot, hDevice, hSubdev, hVirtMem, hVASpace, hChGrp, hChan, hCompute;
static u8 uuid[16];
static u64 low_va = 0x1000000000ull, high_va = 0x2000000000ull;
static u32 last_status;


#define STEP(...) do { printf("[nvp] " __VA_ARGS__); printf("\n"); fflush(stdout); } while (0)
#define DIE(...) do { printf("[nvp] FAIL: " __VA_ARGS__); printf(" (status 0x%x, errno %d)\n", last_status, errno); exit(1); } while (0)

// RM ABI of the loaded kernel module, set in nvp_init from its version: 0 = 550 layouts (default,
// checked on the laptop), 1 = 580 layouts (kaggle/nvt.h sizes; checked against nvdriver's RM model
// in the cloud, never on Pascal hardware). Only the struct sizes differ; the 550 path sends the
// same bytes as before.
static int g_abi580;
#define ABI_VASPACE_SIZE (g_abi580 ? 56u : 48u)
#define ABI_CHANALLOC_SIZE (g_abi580 ? 368u : 360u)
#define ABI_SCHEDULE_SIZE (g_abi580 ? 3u : 2u)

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
// map an RM object (e.g. a channel's USERD) at a kernel-chosen address
static void *map_obj(u32 hObj, u64 rm_len, u64 mmap_len) {
    int mfd = open_dev_registered();
    if (mfd < 0) return NULL;
    NVOS33FD m = { .hClient = hRoot, .hDevice = hDevice, .hMemory = hObj, .length = rm_len, .fd = (u32)mfd };
    if (ioctl(fd_ctl, ESC_RM_MAP_MEMORY, &m) < 0 || m.status) { last_status = m.status; close(mfd); return NULL; }
    void *p = mmap(NULL, mmap_len, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    close(mfd);
    return p == MAP_FAILED ? NULL : p;
}
static u64 bump(u64 *cur, u64 size, u64 align) { u64 v = (*cur + align - 1) & ~(align - 1); *cur = v + size; return v; }

// allocate memory, map it into the GPU VA space at `va` (and the CPU at the same address if cpu)
// VRAM ledger (27B VRAM audit, 2026-12-06): every successful VRAM allocation adds its rounded size to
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
    // format = PTE kind. llm.asm/tinygrad use 6, which is GENERIC_MEMORY on Turing+ but a Z16 depth
    // kind on Pascal: byte stores from several SMs (k_quant, k_swiglu_q writing int8) came back wrong.
    // Pascal's plain linear kind is PITCH (0). NVP_KIND overrides it for experiments.
    static int kind = -1;
    if (kind < 0) { const char *e = getenv("NVP_KIND"); kind = e ? (int)strtol(e, NULL, 0) : 0; }
    MEMALLOC m = { .owner = hRoot, .format = (u32)kind, .size = size, .alignment = page, .limit = size - 1 };
    if (sysmem) { m.type = 13; m.flags = 0xc101; m.attr = 0x1a000000; m.attr2 = 0x9; }
    else { m.type = 0; m.flags = 0x1c101; m.attr = page == 0x1000 ? (contig ? 0x10000000 : 0x18000000) : 0x19800000;
           m.attr2 = page == 0x1000 ? 0x5 : 0x00100005; }
    u32 hMem = rm_alloc(hDevice, sysmem ? NV01_MEMORY_SYSTEM : NV01_MEMORY_LOCAL_USER, &m, sizeof m);
    if (!hMem) return 0;
    if (cpu && map_cpu(hMem, size, va, sysmem, wc) != (void *)(uintptr_t)va) { STEP("  cpu map failed"); return 0; }
    UVM_EXTRANGE er = { .base = va, .length = size };
    if (uvm(UVM_CREATE_EXTERNAL_RANGE, &er, &er.rmStatus)) { STEP("  UVM_CREATE_EXTERNAL_RANGE failed"); return 0; }
    if (g_abi580) {
        NVOS46_580 d = { .hClient = hRoot, .hDevice = hDevice, .hDma = hVirtMem, .hMemory = hMem, .length = size,
                         .flags = 0x00008110, .dmaOffset = va };
        if (ioctl(fd_ctl, ESC_RM_MAP_DMA_580, &d) < 0 || d.status) { last_status = d.status; STEP("  MAP_MEMORY_DMA failed 0x%x", d.status); return 0; }
    } else {
        NVOS46 d = { .hClient = hRoot, .hDevice = hDevice, .hDma = hVirtMem, .hMemory = hMem, .length = size,
                     .flags = 0x00008110, .dmaOffset = va };
        if (ioctl(fd_ctl, ESC_RM_MAP_DMA, &d) < 0 || d.status) { last_status = d.status; STEP("  MAP_MEMORY_DMA failed 0x%x", d.status); return 0; }
    }
    static UVM_MAPEXT me; memset(&me, 0, sizeof me);
    me.base = va; me.length = size; memcpy(me.attrs[0].uuid, uuid, 16); me.attrs[0].mappingType = 1;
    me.gpuAttributesCount = 1; me.rmCtrlFd = fd_ctl; me.hClient = hRoot; me.hMemory = hMem;
    if (uvm(UVM_MAP_EXTERNAL_ALLOCATION, &me, &me.rmStatus)) { STEP("  UVM_MAP_EXTERNAL_ALLOCATION failed"); return 0; }
    if (hMemOut) *hMemOut = hMem;
    if (!sysmem) nvp_vram_add(size);
    return va;
}


static volatile u32 *g_userd;        // RM-owned USERD (GPPut at 0x8c)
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
static u64 nvp_vram(u64 size) { u64 va = gpu_alloc(size, 0, 0, 0, 0, NULL); if (!va) DIE("vram alloc %llu MiB failed (out of GPU memory: try a smaller max_ctx)", (unsigned long long)(size >> 20)); return va; }

static u32 g_uvm_mm_status;   // UVM_MM_INITIALIZE result (0 = ok), informational
static void nvp_init(int gpu_index) {
    fd_ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    fd_uvm = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    fd_uvm2 = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    if (fd_ctl < 0 || fd_uvm < 0 || fd_uvm2 < 0) DIE("open /dev/nvidiactl or /dev/nvidia-uvm");
    char ver[64] = {0};
    { FILE *pv = popen("sed -n 's/.*Kernel Module *\\(for [^ ]* \\)\\?\\([0-9][0-9.]*\\).*/\\2/p' /proc/driver/nvidia/version | head -1", "r");
      if (pv) { if (fgets(ver, sizeof ver, pv)) ver[strcspn(ver, "\n")] = 0; pclose(pv); } }
    // ABI guard: the RM/UVM structs above are hand-written for these drivers only. A raw-ioctl engine
    // must not guess on an unknown ABI, so anything else stops here (NVP_ALLOW_UNTESTED_DRIVER=1 overrides).
    { static const char *tested[] = {"550.163.01"};
      int ok = 0; for (unsigned i = 0; i < sizeof tested / sizeof *tested; i++) ok |= !strcmp(ver, tested[i]);
      if (!ok && !getenv("NVP_ALLOW_UNTESTED_DRIVER"))
          DIE("driver '%s' is untested (nvp.h is checked against 550.163.01 only); set NVP_ALLOW_UNTESTED_DRIVER=1 to try anyway", ver); }
    // struct layouts: 580 and newer (incl. nvdriver, which reports 580.178.04) use the 580 sizes;
    // NVP_ABI=550|580 forces one
    { const char *a = getenv("NVP_ABI");
      g_abi580 = a ? atoi(a) >= 580 : atoi(ver) >= 580;
      if (g_abi580 && g_verbose) STEP("using 580 RM struct layouts (untested on Pascal hardware)"); }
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
    int found = 0, idx = 0; u32 gpu_id = 0;
    for (int i = 0; i < 64; i++) if (ci[i].valid && idx++ == gpu_index) { gpu_id = ci[i].gpu_id; gpu_minor = ci[i].minor_number; found = 1; break; }
    if (!found) DIE("no GPU %d", gpu_index);
    if (open_dev_registered() < 0) DIE("open /dev/nvidia%d", gpu_minor);   // kept open for the process lifetime
    IDINFO_V2 id = { .gpuId = gpu_id };
    if (rm_control(hRoot, 0x205, &id, sizeof id)) DIE("GET_ID_INFO_V2");
    NV0080_ALLOC dp = { .deviceId = id.deviceInstance, .hClientShare = hRoot };
    if (!(hDevice = rm_alloc(hRoot, NV01_DEVICE_0, &dp, sizeof dp))) DIE("NV01_DEVICE_0");
    u32 sd = 0;
    if (!(hSubdev = rm_alloc(hDevice, NV20_SUBDEVICE_0, &sd, sizeof sd))) DIE("NV20_SUBDEVICE_0");
    MEMVIRT mv = { .limit = 0x0001ffffffffffffull };
    if (!(hVirtMem = rm_alloc(hDevice, NV01_MEMORY_VIRTUAL, &mv, sizeof mv))) DIE("NV01_MEMORY_VIRTUAL");
    VASPACE vs = { .flags = 0x48, .vaSize = 0x0001fffffb000000ull, .vaBase = 0x1000 };
    if (!(hVASpace = rm_alloc(hDevice, FERMI_VASPACE_A, &vs, ABI_VASPACE_SIZE))) DIE("FERMI_VASPACE_A");
    GIDINFO gi = { .flags = 2, .length = 16 };
    if (rm_control(hSubdev, 0x2080014a, &gi, sizeof gi)) DIE("GET_GID_INFO");
    memcpy(uuid, gi.data, 16);
    UVM_REGGPU rg = { .rmCtrlFd = -1 }; memcpy(rg.uuid, uuid, 16);
    if (uvm(UVM_REGISTER_GPU, &rg, &rg.rmStatus)) DIE("UVM_REGISTER_GPU");
    UVM_REGVA rva = { .rmCtrlFd = fd_ctl, .hClient = hRoot, .hVaSpace = hVASpace }; memcpy(rva.uuid, uuid, 16);
    if (uvm(UVM_REGISTER_GPU_VASPACE, &rva, &rva.rmStatus)) DIE("UVM_REGISTER_GPU_VASPACE");
    CHGRP cg = { .hVASpace = hVASpace, .engineType = 1 };
    if (!(hChGrp = rm_alloc(hDevice, KEPLER_CHANNEL_GROUP_A, &cg, sizeof cg))) DIE("KEPLER_CHANNEL_GROUP_A");
    // no FERMI_CONTEXT_SHARE_A on Pascal: it makes SET_OBJECT fail with Xid 13 CLASS_SUBCH_MISMATCH
    u32 hGpfifoMem = 0, hNotifier = 0;
    u64 gpfifo = gpu_alloc(1u << 20, 0, 1, 1, 1, &hGpfifoMem);
    if (!gpfifo) DIE("GPFIFO ring");
    if (!gpu_alloc(4u << 20, 1, 0, 0, 0, &hNotifier)) DIE("error notifier");
    CHANALLOC ch; memset(&ch, 0, sizeof ch);
    ch.hObjectError = hNotifier; ch.hObjectBuffer = hGpfifoMem; ch.gpFifoOffset = gpfifo; ch.gpFifoEntries = 0x10000;
    ch.engineType = 1;     // USERD left to RM (client USERD is not polled on Pascal)
    // the channel takes its VA space from the channel group; passing hVASpace too is NV_ERR_INVALID_ARGUMENT
    if (!(hChan = rm_alloc(hChGrp, PASCAL_CHANNEL_GPFIFO_A, &ch, ABI_CHANALLOC_SIZE))) {
        ch.hVASpace = hVASpace;
        if (!(hChan = rm_alloc(hChGrp, PASCAL_CHANNEL_GPFIFO_A, &ch, ABI_CHANALLOC_SIZE))) DIE("PASCAL_CHANNEL_GPFIFO_A");
    }
    // GPU guard: Pascal only (NV2080_CTRL_CMD_MC_GET_ARCH_INFO architecture 0x130 = GP100 family).
    { struct { u32 arch, impl, rev; u8 subrev, pad[3]; } ai = {0};
      if (rm_control(hSubdev, 0x20801701, &ai, sizeof ai) == 0 && ai.arch != 0x130 && !getenv("NVP_ALLOW_UNTESTED_DRIVER"))
          DIE("GPU architecture 0x%x is not Pascal (0x130); this runtime is Pascal-only", ai.arch); }
    g_cls = PASCAL_COMPUTE_B;
    if (!(hCompute = rm_alloc(hChan, g_cls, NULL, 0))) { g_cls = PASCAL_COMPUTE_A; if (!(hCompute = rm_alloc(hChan, g_cls, NULL, 0))) DIE("compute class"); }
    UVM_REGCH rc = { .rmCtrlFd = fd_ctl, .hClient = hRoot, .hChannel = hChan, .base = bump(&low_va, 0x4000000, 0x1000), .length = 0x4000000 };
    memcpy(rc.uuid, uuid, 16);
    // checked and reported, not fatal: until 2026-12-05 its result was ignored and every engine worked,
    // so its status on 550.163.01 is unverified; a warning shows it without breaking known-good runs
    { int r = uvm(UVM_REGISTER_CHANNEL, &rc, &rc.rmStatus); if (r) STEP("warning: UVM_REGISTER_CHANNEL returned %d (rmStatus 0x%x)", r, rc.rmStatus); }
    u8 sched[3] = {1, 0, 0};   // bEnable (+ bSkipSubmit on 550; + bSkipEnable on 580)
    if (rm_control(hChGrp, 0xa06c0101, sched, ABI_SCHEDULE_SIZE)) DIE("GPFIFO_SCHEDULE");
    void *u = map_obj(hChan, 0x200, 0x1000);
    if (!u) DIE("map channel USERD");
    g_userd = u; g_ring = (u64 *)(uintptr_t)gpfifo; g_put = 0;
    if (g_verbose) STEP("GPU ready: driver %s, compute class 0x%x, no libcuda", ver, g_cls);
}

// ---------------------------------------------------------------------------
// pushbuffers
typedef struct { u32 *p; u64 va; u32 n, cap; } pb_t;
static void pb_init(pb_t *b, u32 *mem, u64 va, u32 cap) { b->p = mem; b->va = va; b->n = 0; b->cap = cap; }
static inline void pb_push(pb_t *b, u32 v) { if (b->n >= b->cap) DIE("pushbuffer full"); b->p[b->n++] = v; }
static inline void pb_mthd(pb_t *b, int subc, u32 mthd, int n) { pb_push(b, HDR(subc, mthd, n)); }

// GPFIFO entry for dwords [start, end) of b; no wait
static void nvp_submit(const pb_t *b, u32 start, u32 end) {
    g_ring[g_put & 0xffff] = (b->va + start * 4) | ((u64)(end - start) << 42) | (1ull << 41);
    g_put++;
    wmb();
    g_userd[0x8c / 4] = g_put & 0xffff;
    wmb();
}
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
// NVP_WAIT_US=n: poll every n us with nanosleep (default 50; 0 = spin a core). 2026-12-06 laptop: 50 us
// gave the same prefill / decode / MTP speed as spinning, at 9-11% of a core instead of 100%.
// g_wait_s accumulates the wall time spent in here (host idle time, for the host-overhead report).
static double g_wait_s; static int g_wait_us = -1;
static void nvp_wait(volatile u32 *sem, u32 val, double timeout_s, const char *what) {
    if (g_wait_us < 0) { const char *e = getenv("NVP_WAIT_US"); g_wait_us = e ? atoi(e) : 50; }
    double t0 = now_s();
    struct timespec ts = {0, (long)g_wait_us * 1000};
    while ((int32_t)(*sem - val) < 0) {
        if (g_wait_us > 0) nanosleep(&ts, NULL);
        if (now_s() - t0 > timeout_s) {
            printf("[nvp] FAIL: %s timed out: sem=%u want %u GPGet=%u GPPut=%u (check: journalctl -k | grep Xid)\n",
                   what, *sem, val, g_userd[0x88 / 4], g_userd[0x8c / 4]);
            exit(1);
        }
    }
    g_wait_s += now_s() - t0;
}
static double cpu_s(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
// host semaphore release (4-byte payload, waits for idle before writing)
static void pb_sem_release(pb_t *b, u64 sem_va, u32 val) {
    pb_mthd(b, 0, C06F_SEMAPHOREA, 4); pb_push(b, (u32)(sem_va >> 32)); pb_push(b, (u32)sem_va); pb_push(b, val); pb_push(b, 0x2u | (1u << 24));
    pb_mthd(b, 0, C06F_NON_STALL_INTR, 1); pb_push(b, 0);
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
typedef struct { kern_t k[512]; int n; u64 code_va; u8 *code; u32 code_used; } module_t;

static kern_t *mod_get(module_t *m, const char *name) {
    for (int i = 0; i < m->n; i++) if (!strcmp(m->k[i].name, name)) return &m->k[i];
    DIE("kernel %s not in module", name);
}

// parse .nv.info.<kernel>: EIATTR_PARAM_CBANK (0x0a) gives the param offset/size in c[0]
static void parse_info(const u8 *p, u64 n, kern_t *k) {
    k->param_off = 0x140; k->param_size = 0;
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
    if (k->param_off < 0x20 || k->param_off + k->param_size > 512 - 16) DIE("%s: params at 0x%x+%u do not fit cbuf0", k->name, k->param_off, k->param_size);
}
#define NVP_CODE_BYTES (4u << 20)
#define NVP_CB2_BYTES (64u << 10)
// load an sm_61 cubin: every section header, offset and size is checked against the file before use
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
        // register spills: the frame size of a spilling kernel is not in its own .nv.info.<kernel> section (where
        // parse_info looks), so k->local stays 0 for it, and the launch faulted (Xid 13 Out Of Range Address,
        // MMU fault at 0x0: tune thread 2026-12-06, k_q2c3_r2 and the __launch_bounds__ mat-vecs). Count the
        // local loads/stores in the sm_5x/6x code instead: 64-bit instructions, every 4th word a control word,
        // opcode in the top 13 bits, LDL 0xef40, STL 0xef50.
        for (u64 o = 0; o + 8 <= sh[i].sh_size; o += 8) {
            if ((o / 8) % 4 == 0) continue;
            u64 w; memcpy(&w, buf + sh[i].sh_offset + o, 8);
            u32 op = (u32)(w >> 51) << 3;
            if (op == 0xef40 || op == 0xef50) k->spills++;
        }
    }
    if (m->n == 0) DIE("%s: no kernels", path);
    memset(m->code + m->code_used, 0, 4096);   // the instruction prefetcher reads past the end
    wmb();
    free(buf);
}

// local memory: per warp NVP_CRS_SIZE of CRS stack + 32 threads x NVP_LOCAL_PER_THREAD, 64 warps
// per SM. NVP_LMEM_UNIT covers a whole TPC (2 SMs) so it is safe whether the hardware reads the
// SET_SHADER_LOCAL_MEMORY_*THROTTLED size as per SM or per TPC; the buffer must hold 32 units
// (the 1060 has 10 SMs / 5 TPCs). Too small a buffer lets SMs with high ids spill their stacks
// into whatever is mapped after it.
#define NVP_CRS_SIZE 0x800u
#define NVP_LOCAL_PER_THREAD 64u
#define NVP_LMEM_UNIT (2ull * 64 * (NVP_CRS_SIZE + 32 * NVP_LOCAL_PER_THREAD))
#define NVP_LMEM_BYTES (32 * NVP_LMEM_UNIT)
// compute engine init on subchannel 1. lmem_total = size of the buffer at lmem
static void nvp_compute_init(pb_t *b, u64 lmem, u64 lmem_total, u64 code_va) {
    if (lmem_total < NVP_LMEM_BYTES) DIE("local memory buffer too small");
    u64 lsz = NVP_LMEM_UNIT;
    pb_mthd(b, 1, C1C0_SET_OBJECT, 1); pb_push(b, g_cls);
    pb_mthd(b, 1, C1C0_SET_SHADER_LOCAL_MEMORY_A, 2); pb_push(b, (u32)(lmem >> 32)); pb_push(b, (u32)lmem);
    pb_mthd(b, 1, C1C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3); pb_push(b, (u32)(lsz >> 32)); pb_push(b, (u32)lsz); pb_push(b, 0xff);
    pb_mthd(b, 1, C1C0_SET_SHADER_LOCAL_MEMORY_THROTTLED_A, 3); pb_push(b, (u32)(lsz >> 32)); pb_push(b, (u32)lsz); pb_push(b, 0xff);
    pb_mthd(b, 1, C1C0_SET_SHADER_LOCAL_MEMORY_WINDOW, 1); pb_push(b, 0xff000000);
    pb_mthd(b, 1, C1C0_SET_SHADER_SHARED_MEMORY_WINDOW, 1); pb_push(b, 0xfe000000);
    pb_mthd(b, 1, C1C0_SET_SPA_VERSION, 1); pb_push(b, 0x0601);
    pb_mthd(b, 1, C1C0_SET_PROGRAM_REGION_A, 2); pb_push(b, (u32)(code_va >> 32)); pb_push(b, (u32)code_va);
}

// QMD experiment knobs (unit tests sweep them)
static int g_qmd_resume = 0, g_qmd_regs_min = 16, g_qmd_seq = 0;
// launch descriptors live in a BAR1-mapped pool: 256 B QMD + 512 B cbuf0 each
typedef struct { u8 *mem; u64 va; u32 used, cap; } qpool_t;
#define C1C0_WAIT_FOR_IDLE 0x110

// append a launch (and a WAIT_FOR_IDLE so the next launch sees its results)
static void nvp_launch(pb_t *b, qpool_t *qp, const module_t *m, const kern_t *k, u32 gx, u32 gy, u32 bx, u32 dyn_shmem,
                       const void *params, u32 psize) {
    if (qp->used + 768 > qp->cap) DIE("QMD pool full");
    u32 *qmd = (u32 *)(qp->mem + qp->used); u64 qmd_va = qp->va + qp->used;
    u8 *cb0 = qp->mem + qp->used + 256; u64 cb0_va = qmd_va + 256;
    qp->used += 768;
    memset(qmd, 0, 256); memset(cb0, 0, 512);
    if (k->param_size && psize > k->param_size) DIE("%s: %u param bytes, kernel takes %u", k->name, psize, k->param_size);
    // driver constants for sm_3x..6x: %ntid at c[0][0x8..0x10], %nctaid at c[0][0x14..0x1c]
    // (Ampere, which llm.asm targets, has them at 0x0 and 0xc). With the Ampere layout every
    // kernel on the 1060 read blockDim.x = 1 and gridDim.x = 1.
    *(u32 *)(cb0 + 0x8) = bx; *(u32 *)(cb0 + 0xc) = 1; *(u32 *)(cb0 + 0x10) = 1;
    *(u32 *)(cb0 + 0x14) = gx; *(u32 *)(cb0 + 0x18) = gy; *(u32 *)(cb0 + 0x1c) = 1;
    memcpy(cb0 + k->param_off, params, psize);
    u32 shmem = (k->shmem + dyn_shmem + 255) & ~255u;
    static int l1 = -1; if (l1 < 0) { const char *e = getenv("NVP_L1"); l1 = e ? atoi(e) : 1; }
    qmd[4] = 0x3f | (l1 ? 0x40 : 0);     // QMD_GROUP_ID 0x3f | SM_GLOBAL_CACHING_ENABLE (NVP_L1=0 turns it off)
    // INVALIDATE_SHADER_DATA_CACHE | INVALIDATE_SHADER_CONSTANT_CACHE: a QMD slot (and its cbuf0)
    // can be rewritten with new params at the same address, so stale constants must not survive
    qmd[5] = 0x20000000u | 0x80000000u;
    qmd[8] = k->code_off;                // PROGRAM_OFFSET
    qmd[11] = 0x44030000;
    qmd[12] = gx; qmd[13] = gy; qmd[14] = 1;
    qmd[17] = shmem;
    qmd[18] = 0x21 | (bx << 16);
    qmd[19] = 1 | (1u << 16);
    qmd[20] = 1 | (k->cb2_size ? 4 : 0); // CONSTANT_BUFFER_VALID(0), (2)
    // Pascal keeps the SSY/SYNC reconvergence (CRS) stack in local memory once the on-chip part
    // fills up: with CRS_SIZE 0 any kernel with divergent branches dies with "Stack Overflow".
    u32 low = (k->local + 15) & ~15u;
    if (k->crs > NVP_CRS_SIZE || low > NVP_LOCAL_PER_THREAD) DIE("%s: crs %u / local %u too big", k->name, k->crs, k->local);
    // per-thread local frames (local arrays, spills) are not working yet: the one kernel that had one
    // (bonsai k_accept, 16 bytes) died with Xid 13 "Out Of Range Address". The CRS stack part works.
    if (k->spills && !getenv("NVP_ALLOW_LOCAL"))
        DIE("%s: spills registers to local memory (%u LDL/STL instructions), which faults on this driver path; "
            "use a variant without spills (NVP_ALLOW_LOCAL=1 to try anyway)", k->name, k->spills);
    if (low && !getenv("NVP_ALLOW_LOCAL")) DIE("%s: uses %u bytes of per-thread local memory, which faults on this driver path; "
                                              "rewrite it without local arrays/spills (NVP_ALLOW_LOCAL=1 to try anyway)", k->name, k->local);
    qmd[29] = low | (1u << 27);          // SHADER_LOCAL_MEMORY_LOW_SIZE | BARRIER_COUNT 1
    // REGISTER_COUNT: the cubin's count rounded up, never below 16 (tinygrad's NV backend uses the
    // same floor). k_quant and k_swiglu_q (10 registers) gave wrong results with exactly 10.
    u32 regs = (k->regs + 1) & ~1u; if (regs < (u32)g_qmd_regs_min) regs = g_qmd_regs_min;
    if (g_qmd_resume) { qmd[6] = gx; qmd[7] = gy | (1u << 16); }   // CTA_RASTER_{WIDTH,HEIGHT,DEPTH}_RESUME
    if (g_qmd_seq) qmd[11] |= 1u << 18;                             // SEQUENTIALLY_RUN_CTAS
    qmd[30] = regs << 24;                // HIGH_SIZE 0 | REGISTER_COUNT
    qmd[31] = NVP_CRS_SIZE | (0x61u << 24);    // SHADER_LOCAL_MEMORY_CRS_SIZE | SASS_VERSION
    qmd[32] = (u32)cb0_va; qmd[33] = (u32)(cb0_va >> 32) | (1u << 18) | ((512 >> 4) << 19);   // | CONSTANT_BUFFER_INVALIDATE(0)
    if (k->cb2_size) { u32 s = (k->cb2_size + 15) & ~15u;
        qmd[36] = (u32)k->cb2_va; qmd[37] = (u32)(k->cb2_va >> 32) | ((s >> 4) << 19); }
    (void)m;
    pb_mthd(b, 1, C1C0_SEND_PCAS_A, 1); pb_push(b, (u32)(qmd_va >> 8));
    pb_mthd(b, 1, C1C0_SEND_SIGNALING_PCAS_B, 1); pb_push(b, 3);
    pb_mthd(b, 1, C1C0_WAIT_FOR_IDLE, 1); pb_push(b, 0);
}

// kernel parameter packing (CUDA ABI: natural alignment)
typedef struct { u8 b[256]; u32 n; } params_t;
static void P_u64(params_t *p, u64 v) { p->n = (p->n + 7) & ~7u; memcpy(p->b + p->n, &v, 8); p->n += 8; }
static void P_u32(params_t *p, u32 v) { p->n = (p->n + 3) & ~3u; memcpy(p->b + p->n, &v, 4); p->n += 4; }
static void P_f32(params_t *p, float v) { p->n = (p->n + 3) & ~3u; memcpy(p->b + p->n, &v, 4); p->n += 4; }
