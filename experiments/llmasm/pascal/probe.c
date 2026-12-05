// pascal/probe.c - step 1 of porting llm.asm's no-CUDA GPU path to Pascal.
//
// Drives the NVIDIA driver (550.x, proprietary) directly through
// /dev/nvidiactl, /dev/nvidia<N> and /dev/nvidia-uvm the way llm.asm's
// 00-engine/kernels/sm86/dense/nvrm.asm does on Ampere, with the Pascal
// deltas: PASCAL_CHANNEL_GPFIFO_A (0xC06F), PASCAL_COMPUTE_B (0xC1C0),
// QMD v02_01, SET_PROGRAM_REGION + PROGRAM_OFFSET, SEMAPHOREA-D host
// semaphores, no TURING_USERMODE_A doorbell, 550 struct sizes.
// It launches one 256-thread kernel (out[tid] = tid*3 + base) compiled by
// ptxas for sm_61 and checks the result. No libcuda, no CUDA runtime.
//
// Build: gcc -O1 -Wall -o probe probe.c
// Run:   ./probe smoke.cubin [gpu_index]
// Every step prints its RM/UVM status; nothing persists after exit.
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
typedef struct { u32 hRoot, hObjectParent, hObjectOld, status; } NVOS00; // 16
typedef struct { u32 cmd, reply; char ver[64]; } rm_api_version_t; // 72
typedef struct { u32 deviceId, hClientShare, hTargetClient, hTargetDevice, flags, pad; u64 vaSpaceSize, vaStartInternal, vaLimitInternal; u32 vaMode, pad2; } NV0080_ALLOC; // 56
typedef struct { u64 offset, limit; u32 hVASpace, pad; } MEMVIRT; // 24
typedef struct { u32 index, flags; u64 vaSize, vaStartInternal, vaLimitInternal; u32 bigPageSize, pad; u64 vaBase; } VASPACE; // 48
typedef struct { u32 owner, type, flags, width, height; int32_t pitch; u32 attr, attr2, format, comprCovg, zcullCovg, pad;
                 u64 rangeLo, rangeHi, size, alignment, offset, limit, address; u32 ctagOffset, hVASpace, internalflags, tag; int32_t numaNode; u32 pad2; } MEMALLOC; // 128
typedef struct { u32 hObjectError, hObjectEccError, hVASpace, engineType; u8 bVgpu; u8 pad[3]; } CHGRP; // 20
typedef struct { u32 hVASpace, flags, subctxId; } CTXSHARE; // 12
typedef struct { u32 hObjectError, hObjectBuffer; u64 gpFifoOffset; u32 gpFifoEntries, flags, hContextShare, hVASpace;
                 u32 hUserdMemory[8]; u64 userdOffset[8]; u32 engineType, cid, subDeviceId, hObjectEccError;
                 u8 rest[360 - 144]; } CHANALLOC; // 360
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
_Static_assert(sizeof(NVOS46) == 56, "46"); _Static_assert(sizeof(NV0080_ALLOC) == 56, "0080");
_Static_assert(sizeof(VASPACE) == 48, "va"); _Static_assert(sizeof(MEMALLOC) == 128, "mem");
_Static_assert(sizeof(CHANALLOC) == 360, "chan"); _Static_assert(sizeof(UVM_MAPEXT) == 9264, "mapext");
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
static u32 hRoot, hDevice, hSubdev, hVirtMem, hVASpace, hChGrp, hCtxShare, hChan, hCompute;
static u8 uuid[16];
static u64 low_va = 0x1000000000ull, high_va = 0x2000000000ull;
static u32 last_status;
static int SC = 1;   // subchannel for the compute object (PROBE_SUBCH)

#define STEP(...) do { printf("[probe] " __VA_ARGS__); printf("\n"); fflush(stdout); } while (0)
#define DIE(...) do { printf("[probe] FAIL: " __VA_ARGS__); printf(" (status 0x%x, errno %d)\n", last_status, errno); exit(1); } while (0)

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
static u64 gpu_alloc(u64 size, int sysmem, int cpu, int contig, int wc, u32 *hMemOut) {
    u64 page = (!sysmem && size >= (8u << 20)) ? (2u << 20) : 0x1000;
    size = (size + page - 1) & ~(page - 1);
    u64 va = (cpu) ? bump(&low_va, size, page) : bump(&high_va, size, page);
    MEMALLOC m = { .owner = hRoot, .format = 6, .size = size, .alignment = page, .limit = size - 1 };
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
    return va;
}

// ---- cubin parsing ----
typedef struct { const u8 *text; u64 text_size; u32 regs; } kernel_t;
static kernel_t load_kernel(const char *path, const char *name) {
    kernel_t k = {0};
    FILE *f = fopen(path, "rb"); if (!f) DIE("open %s", path);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    u8 *buf = malloc(n); if (fread(buf, 1, n, f) != (size_t)n) DIE("read cubin"); fclose(f);
    Elf64_Ehdr *eh = (Elf64_Ehdr *)buf; Elf64_Shdr *sh = (Elf64_Shdr *)(buf + eh->e_shoff);
    const char *strtab = (const char *)buf + sh[eh->e_shstrndx].sh_offset;
    char want[128]; snprintf(want, sizeof want, ".text.%s", name);
    for (int i = 0; i < eh->e_shnum; i++)
        if (!strcmp(strtab + sh[i].sh_name, want)) {
            k.text = buf + sh[i].sh_offset; k.text_size = sh[i].sh_size; k.regs = sh[i].sh_info >> 24;
        }
    if (!k.text) DIE("no %s in %s", want, path);
    return k;
}

static inline void wmb(void) { __asm__ volatile("sfence" ::: "memory"); }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s smoke.cubin [gpu_index]\n", argv[0]); return 2; }
    int gpu_index = argc > 2 ? atoi(argv[2]) : 0;
    kernel_t k = load_kernel(argv[1], "smoke");
    STEP("kernel: %llu bytes of sm_61 SASS, %u registers", (unsigned long long)k.text_size, k.regs);

    fd_ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    fd_uvm = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    fd_uvm2 = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    if (fd_ctl < 0 || fd_uvm < 0 || fd_uvm2 < 0) DIE("open /dev/nvidiactl or /dev/nvidia-uvm");

    // Driver version check (RELAXED, like libcuda does for minor mismatches)
    char ver[64] = {0};
    FILE *vf = fopen("/proc/driver/nvidia/version", "r");
    if (vf) { char line[256]; if (fgets(line, sizeof line, vf)) { char *p = strstr(line, "  "); (void)p; }
              fclose(vf); }
    { FILE *pv = popen("sed -n 's/.*Kernel Module *\\(for [^ ]* \\)\\?\\([0-9][0-9.]*\\).*/\\2/p' /proc/driver/nvidia/version | head -1", "r");
      if (pv) { if (fgets(ver, sizeof ver, pv)) ver[strcspn(ver, "\n")] = 0; pclose(pv); } }
    rm_api_version_t rv = { .cmd = 0 }; strncpy(rv.ver, ver, sizeof rv.ver - 1);
    int vr = ioctl(fd_ctl, ESC_CHECK_VERSION, &rv);
    STEP("driver %s, CHECK_VERSION_STR ret %d reply %u", ver, vr, rv.reply);

    hRoot = rm_alloc(0, NV01_ROOT_CLIENT, NULL, 0);
    // root alloc: hRoot = 0 at call time, RM returns the new client handle
    if (!hRoot) DIE("root client");
    STEP("root client 0x%x", hRoot);

    UVM_INIT ui = {0};
    if (uvm(UVM_INITIALIZE, &ui, &ui.rmStatus)) DIE("UVM_INITIALIZE");
    UVM_MMINIT mi = { .uvmFd = fd_uvm };
    ioctl(fd_uvm2, UVM_MM_INITIALIZE, &mi);   // non-fatal, like CUDA/tinygrad/llm.asm
    STEP("UVM initialized (mm init status 0x%x)", mi.rmStatus);

    static card_info_t ci[64];
    if (ioctl(fd_ctl, ESC_CARD_INFO, ci) < 0) DIE("CARD_INFO");
    int found = 0, idx = 0; u32 gpu_id = 0;
    for (int i = 0; i < 64; i++) if (ci[i].valid) { if (idx++ == gpu_index) { gpu_id = ci[i].gpu_id; gpu_minor = ci[i].minor_number; found = 1;
        STEP("GPU %d: id 0x%x minor %u pci %02x:%02x.%x dev %04x fb %llu MiB", gpu_index, gpu_id, gpu_minor, ci[i].bus, ci[i].slot, ci[i].func, ci[i].device_id,
             (unsigned long long)(ci[i].fb_size >> 20)); break; } }
    if (!found) DIE("no GPU %d", gpu_index);

    // Proprietary RM only lets a client allocate the device after /dev/nvidia<minor>
    // has been opened and registered with the control fd (libcuda does the same).
    int fd_dev = open_dev_registered();
    if (fd_dev < 0) DIE("open /dev/nvidia%d + REGISTER_FD", gpu_minor);
    STEP("opened /dev/nvidia%d and registered it with the control fd", gpu_minor);

    IDINFO_V2 id = { .gpuId = gpu_id };
    if (rm_control(hRoot, 0x205, &id, sizeof id)) DIE("GET_ID_INFO_V2");
    STEP("deviceInstance %u subDeviceInstance %u", id.deviceInstance, id.subDeviceInstance);
    NV0080_ALLOC dp = { .deviceId = id.deviceInstance, .hClientShare = hRoot };
    if (!(hDevice = rm_alloc(hRoot, NV01_DEVICE_0, &dp, sizeof dp))) {
        // NV0000_CTRL_CMD_GPU_ATTACH_IDS (0x215): attach the GPU to this client, then retry
        u32 ids[33]; memset(ids, 0xff, sizeof ids); ids[0] = gpu_id; ids[32] = 0;
        u32 st = rm_control(hRoot, 0x215, ids, sizeof ids);
        STEP("NV01_DEVICE_0 refused (0x1b?), GPU_ATTACH_IDS -> 0x%x, retrying", st);
        if (!(hDevice = rm_alloc(hRoot, NV01_DEVICE_0, &dp, sizeof dp))) DIE("NV01_DEVICE_0");
    }
    u32 sd = 0;
    if (!(hSubdev = rm_alloc(hDevice, NV20_SUBDEVICE_0, &sd, sizeof sd))) DIE("NV20_SUBDEVICE_0");
    MEMVIRT mv = { .limit = 0x0001ffffffffffffull };
    if (!(hVirtMem = rm_alloc(hDevice, NV01_MEMORY_VIRTUAL, &mv, sizeof mv))) DIE("NV01_MEMORY_VIRTUAL");
    STEP("device 0x%x subdevice 0x%x virtmem 0x%x", hDevice, hSubdev, hVirtMem);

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
    if (!(hChGrp = rm_alloc(hDevice, KEPLER_CHANNEL_GROUP_A, &cg, sizeof cg))) {
        STEP("channel group with hVASpace refused (0x%x), retrying without", last_status);
        cg.hVASpace = 0;
        if (!(hChGrp = rm_alloc(hDevice, KEPLER_CHANNEL_GROUP_A, &cg, sizeof cg))) DIE("KEPLER_CHANNEL_GROUP_A");
    }
    const char *cmode = getenv("PROBE_CTXSHARE");   // none (default: works on Pascal) | sync | async (Xid 13)
    if (!cmode) cmode = "none";
    if (getenv("PROBE_SUBCH")) SC = atoi(getenv("PROBE_SUBCH"));
    STEP("variant: compute subchannel %d, context share %s", SC, cmode ? cmode : "async");
    CTXSHARE cs = { .hVASpace = hVASpace, .flags = (cmode && !strcmp(cmode, "sync")) ? 0 : 1 };
    if (!(cmode && !strcmp(cmode, "none"))) hCtxShare = rm_alloc(hChGrp, FERMI_CONTEXT_SHARE_A, &cs, sizeof cs);
    STEP("channel group 0x%x, context share 0x%x%s", hChGrp, hCtxShare, hCtxShare ? "" : " (not supported, using channel group VA)");

    u32 hGpfifoMem = 0, hNotifier = 0;
    u64 gpfifo = gpu_alloc(3u << 20, 0, 1, 1, 1, &hGpfifoMem);
    if (!gpfifo) DIE("GPFIFO/USERD VRAM (BAR1 write-combined)");
    if (!gpu_alloc(4u << 20, 1, 0, 0, 0, &hNotifier)) DIE("error notifier");
    STEP("gpfifo+userd at VA 0x%llx (CPU-mapped through BAR1)", (unsigned long long)gpfifo);

    CHANALLOC ch; memset(&ch, 0, sizeof ch);
    ch.hObjectError = hNotifier; ch.hObjectBuffer = hGpfifoMem; ch.gpFifoOffset = gpfifo; ch.gpFifoEntries = 0x10000;
    ch.hContextShare = hCtxShare; ch.hVASpace = hCtxShare ? 0 : hVASpace;
    // Pascal: let RM place USERD (client USERD in VRAM is never polled: GPGet stayed 0)
    int client_userd = getenv("PROBE_CLIENT_USERD") != NULL;
    if (client_userd) { ch.hUserdMemory[0] = hGpfifoMem; ch.userdOffset[0] = 0x80000; }
    ch.engineType = 1;
    if (!(hChan = rm_alloc(hChGrp, PASCAL_CHANNEL_GPFIFO_A, &ch, sizeof ch))) {
        STEP("channel with hVASpace=%u refused (0x%x), retrying with 0", ch.hVASpace, last_status);
        ch.hVASpace = 0;
        if (!(hChan = rm_alloc(hChGrp, PASCAL_CHANNEL_GPFIFO_A, &ch, sizeof ch))) DIE("PASCAL_CHANNEL_GPFIFO_A");
    }
    u32 cls = PASCAL_COMPUTE_B;
    if (!(hCompute = rm_alloc(hChan, cls, NULL, 0))) {
        STEP("PASCAL_COMPUTE_B refused (0x%x), trying PASCAL_COMPUTE_A", last_status);
        cls = PASCAL_COMPUTE_A;
        if (!(hCompute = rm_alloc(hChan, cls, NULL, 0))) DIE("compute class");
    }
    STEP("channel 0x%x, compute object 0x%x (class 0x%x)", hChan, hCompute, cls);

    UVM_REGCH rc = { .rmCtrlFd = fd_ctl, .hClient = hRoot, .hChannel = hChan, .base = bump(&low_va, 0x4000000, 0x1000), .length = 0x4000000 };
    memcpy(rc.uuid, uuid, 16);
    if (uvm(UVM_REGISTER_CHANNEL, &rc, &rc.rmStatus)) STEP("UVM_REGISTER_CHANNEL failed 0x%x (continuing)", rc.rmStatus);

    u8 sched[2] = {1, 0};
    if (rm_control(hChGrp, 0xa06c0101, sched, 2)) DIE("GPFIFO_SCHEDULE");
    STEP("channel group scheduled");

    // buffers: 16 MiB VRAM local memory, sysmem for pushbuffer/semaphore/QMD/cbuf/code/output
    u64 lmem = gpu_alloc(16u << 20, 0, 0, 0, 0, NULL);
    u64 sys = gpu_alloc(1u << 20, 1, 1, 0, 0, NULL);
    if (!lmem || !sys) DIE("lmem / sysmem buffers");
    u8 *S = (u8 *)(uintptr_t)sys;   // CPU pointer == GPU VA
    u32 *pb = (u32 *)(S + 0x00000); volatile u32 *sem = (u32 *)(S + 0x8000);
    u32 *qmd = (u32 *)(S + 0x10000); u8 *cb0 = S + 0x11000; u8 *code = S + 0x20000; u32 *out = (u32 *)(S + 0x40000);
    u64 sem_va = sys + 0x8000, qmd_va = sys + 0x10000, cb0_va = sys + 0x11000, code_va = sys + 0x20000, out_va = sys + 0x40000;
    memcpy(code, k.text, k.text_size);
    memset(out, 0xee, 1024);
    STEP("buffers: lmem 0x%llx sys 0x%llx", (unsigned long long)lmem, (unsigned long long)sys);

    volatile u32 *userd = (u32 *)(uintptr_t)(gpfifo + 0x80000);
    if (!client_userd) {
        void *u = map_obj(hChan, 0x200, 0x1000);
        if (!u) { STEP("map USERD (0x200) failed 0x%x, trying 0x1000", last_status); u = map_obj(hChan, 0x1000, 0x1000); }
        if (!u) DIE("map channel USERD");
        userd = u;
        STEP("RM-owned USERD mapped at %p (GPGet=%u GPPut=%u)", u, userd[0x88 / 4], userd[0x8c / 4]);
    }
    u64 *ring = (u64 *)(uintptr_t)gpfifo;
    u32 put = 0, seq = 0, pbo = 0;

#define PUSH(v) (pb[pbo++] = (v))
#define SEM_RELEASE(val) do { PUSH(HDR(0, C06F_SEMAPHOREA, 4)); PUSH((u32)(sem_va >> 32)); PUSH((u32)sem_va); PUSH(val); \
                              PUSH(0x2u | (1u << 24)); PUSH(HDR(0, C06F_NON_STALL_INTR, 1)); PUSH(0); } while (0)
    void submit_and_wait(u32 start, u32 val, const char *what) {
        u64 va = sys + start * 4;
        ring[put & 0xffff] = va | ((u64)(pbo - start) << 42) | (1ull << 41);
        put++;
        wmb();
        userd[0x8c / 4] = put & 0xffff;   // GPPut in USERD: Pascal has no usermode doorbell
        wmb();
        struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
        while (*sem < val) {
            clock_gettime(CLOCK_MONOTONIC, &t1);
            if ((t1.tv_sec - t0.tv_sec) > 3) {
                printf("[probe] FAIL: %s timed out: sem=%u want %u, USERD GPGet=%u GPPut=%u\n", what, *sem, val,
                       userd[0x88 / 4], userd[0x8c / 4]);
                exit(1);
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        STEP("%s done in %.1f us", what, (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3);
    }

    // 1) host-only: semaphore release (proves GPFIFO + USERD submission works)
    *sem = 0;
    u32 st = pbo; SEM_RELEASE(++seq);
    submit_and_wait(st, seq, "host semaphore");

    // 2) compute init, one method group per submission so a hang names its method
    u64 lsz = 16u << 20;
    const char *skip = getenv("PROBE_SKIP");   // e.g. PROBE_SKIP=spa,lmem
#define INIT_STEP(name, body) do { if (skip && strstr(skip, name)) { STEP("skip %s", name); break; } \
        st = pbo; body; SEM_RELEASE(++seq); submit_and_wait(st, seq, "init " name); } while (0)
    INIT_STEP("object", { PUSH(HDR(SC, C1C0_SET_OBJECT, 1)); PUSH(cls); });
    INIT_STEP("lmem", { PUSH(HDR(SC, C1C0_SET_SHADER_LOCAL_MEMORY_A, 2)); PUSH((u32)(lmem >> 32)); PUSH((u32)lmem); });
    INIT_STEP("lmemsize", {
        PUSH(HDR(SC, C1C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3)); PUSH((u32)(lsz >> 32)); PUSH((u32)lsz); PUSH(0xff);
        PUSH(HDR(SC, C1C0_SET_SHADER_LOCAL_MEMORY_THROTTLED_A, 3)); PUSH((u32)(lsz >> 32)); PUSH((u32)lsz); PUSH(0xff); });
    INIT_STEP("windows", { PUSH(HDR(SC, C1C0_SET_SHADER_LOCAL_MEMORY_WINDOW, 1)); PUSH(0xff000000);
        PUSH(HDR(SC, C1C0_SET_SHADER_SHARED_MEMORY_WINDOW, 1)); PUSH(0xfe000000); });
    INIT_STEP("spa", { PUSH(HDR(SC, C1C0_SET_SPA_VERSION, 1)); PUSH(0x0601); });
    INIT_STEP("program", { PUSH(HDR(SC, C1C0_SET_PROGRAM_REGION_A, 2)); PUSH((u32)(code_va >> 32)); PUSH((u32)code_va); });

    // 3) launch smoke kernel: 1 x 256 threads, out[tid] = tid*3 + base
    u32 base = 1000;
    memset(qmd, 0, 256); memset(cb0, 0, 0x200);
    *(u32 *)(cb0 + 0x0) = 256; *(u32 *)(cb0 + 0x4) = 1; *(u32 *)(cb0 + 0x8) = 1;    // ntid
    *(u32 *)(cb0 + 0xc) = 1; *(u32 *)(cb0 + 0x10) = 1; *(u32 *)(cb0 + 0x14) = 1;  // nctaid
    *(u32 *)(cb0 + 0x20) = 0x0;                                                   // local stack top (unused)
    *(u64 *)(cb0 + 0x140) = out_va; *(u32 *)(cb0 + 0x148) = base;                 // params
    qmd[4] = 0x7f;                       // QMD_GROUP_ID 0x3f | SM_GLOBAL_CACHING_ENABLE
    qmd[5] = 0xfc000000;                 // invalidate texture/data/instruction/constant caches
    qmd[8] = 0;                          // PROGRAM_OFFSET from SET_PROGRAM_REGION
    qmd[11] = 0x44030000;                // CWD_MEMBAR L1 | API_VISIBLE_CALL_LIMIT no check | SAMPLER_INDEX
    qmd[12] = 1; qmd[13] = 1; qmd[14] = 1;                  // grid
    qmd[17] = 0;                         // shared memory bytes
    qmd[18] = 0x21 | (256u << 16);       // QMD v2.1, block.x
    qmd[19] = 1 | (1u << 16);            // block.y, block.z
    qmd[20] = 1;                         // CONSTANT_BUFFER_VALID(0)
    qmd[29] = (1u << 27);                // BARRIER_COUNT 1
    qmd[30] = ((k.regs + 1) & ~1u) << 24; // REGISTER_COUNT
    qmd[31] = 0x61u << 24;               // SASS_VERSION
    qmd[32] = (u32)cb0_va; qmd[33] = (u32)(cb0_va >> 32) | ((0x200 >> 4) << 19);
    wmb();
    st = pbo;
    PUSH(HDR(SC, C1C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1)); PUSH(0x1011);
    PUSH(HDR(SC, C1C0_SEND_PCAS_A, 1)); PUSH((u32)(qmd_va >> 8));
    PUSH(HDR(SC, C1C0_SEND_SIGNALING_PCAS_B, 1)); PUSH(3);
    SEM_RELEASE(++seq);
    submit_and_wait(st, seq, "smoke kernel");

    int bad = 0;
    for (u32 i = 0; i < 256; i++) if (out[i] != i * 3 + base) { if (bad < 5) STEP("  out[%u] = %u, want %u", i, out[i], i * 3 + base); bad++; }
    if (bad) { STEP("RESULT: FAIL, %d of 256 wrong", bad); return 1; }
    STEP("RESULT: PASS, 256/256 correct. Pascal kernel launched with no libcuda.");
    return 0;
}
