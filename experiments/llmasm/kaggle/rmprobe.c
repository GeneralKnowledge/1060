// kaggle/rmprobe.c - feasibility probe for llm.asm's no-CUDA GPU path on a
// rented GPU (Kaggle T4 = Turing sm_75). It only asks the driver questions:
// can this container open /dev/nvidiactl, /dev/nvidia<N>, /dev/nvidia-uvm and
// get RM to allocate a client, device, subdevice, VA space and the Turing
// usermode doorbell page? It also lists the GPU's classes (compute, GPFIFO)
// so the next step knows which methods/QMD version to emit. No kernel runs.
//
// Build: gcc -O1 -Wall -o rmprobe rmprobe.c      Run: ./rmprobe [gpu_index]
// Struct layouts are the ones that have stayed stable from 535 to 570.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

typedef uint32_t u32; typedef uint64_t u64; typedef uint8_t u8;
#define IOWR(nr, sz) (0xC0000000u | ((u32)(sz) << 16) | ('F' << 8) | (nr))

typedef struct { u8 valid, pad0[3]; u32 pci_domain; u8 bus, slot, func, pad1; uint16_t vendor_id, device_id; u32 gpu_id;
                 uint16_t irq, pad2; u64 reg_address, reg_size, fb_address, fb_size; u32 minor_number; u8 dev_name[10]; u8 pad3[2]; } card_info_t;
typedef struct { u32 hRoot, hObjectParent, hObjectNew, hClass; u64 pAllocParms; u32 paramsSize; u32 status; } NVOS21;
typedef struct { u32 hClient, hObject, cmd, flags; u64 params; u32 paramsSize; u32 status; } NVOS54;
typedef struct { u32 hClient, hDevice, hMemory, pad; u64 offset, length, pLinearAddress; u32 status, flags; u32 fd; u32 pad2; } NVOS33FD;
typedef struct { u32 cmd, reply; char ver[64]; } rm_api_version_t;
typedef struct { u32 deviceId, hClientShare, hTargetClient, hTargetDevice, flags, pad; u64 vaSpaceSize, vaStartInternal, vaLimitInternal; u32 vaMode, pad2; } NV0080_ALLOC;
typedef struct { u32 index, flags; u64 vaSize, vaStartInternal, vaLimitInternal; u32 bigPageSize, pad; u64 vaBase; } VASPACE;
typedef struct { u32 gpuId, gpuFlags, deviceInstance, subDeviceInstance, sliStatus, boardId, gpuInstance; int32_t numaId; } IDINFO_V2;
typedef struct { u32 index, flags, length; u8 data[256]; } GIDINFO;
typedef struct { u64 flags; u32 rmStatus, pad; } UVM_INIT;
typedef struct { int32_t uvmFd; u32 rmStatus; } UVM_MMINIT;
typedef struct { u8 uuid[16]; u8 numaEnabled; u8 pad[3]; int32_t numaNodeId; int32_t rmCtrlFd; u32 hClient, hSmcPartRef; u32 rmStatus; } UVM_REGGPU;
typedef struct { u8 uuid[16]; int32_t rmCtrlFd; u32 hClient, hVaSpace; u32 rmStatus; } UVM_REGVA;
_Static_assert(sizeof(card_info_t) == 72, "card"); _Static_assert(sizeof(NVOS33FD) == 56, "33");
_Static_assert(sizeof(NV0080_ALLOC) == 56, "0080"); _Static_assert(sizeof(VASPACE) == 48, "va");

#define ESC_CARD_INFO     IOWR(200, sizeof(card_info_t) * 64)
#define ESC_REGISTER_FD   IOWR(201, 4)
#define ESC_CHECK_VERSION IOWR(210, sizeof(rm_api_version_t))
#define ESC_RM_CONTROL    IOWR(0x2a, sizeof(NVOS54))
#define ESC_RM_ALLOC      IOWR(0x2b, sizeof(NVOS21))
#define ESC_RM_MAP_MEMORY IOWR(0x4e, sizeof(NVOS33FD))
#define UVM_INITIALIZE 0x30000001
#define UVM_MM_INITIALIZE 75
#define UVM_REGISTER_GPU 37
#define UVM_REGISTER_GPU_VASPACE 25

static int fd_ctl = -1, fd_uvm = -1, fd_uvm2 = -1, gpu_minor, fails;
static u32 hRoot, hDevice, hSubdev, last_status;
#define OK(...)   do { printf("[rmprobe] ok   " __VA_ARGS__); printf("\n"); fflush(stdout); } while (0)
#define BAD(...)  do { fails++; printf("[rmprobe] FAIL " __VA_ARGS__); printf(" (status 0x%x, errno %d %s)\n", last_status, errno, strerror(errno)); fflush(stdout); } while (0)
#define DIE(...)  do { BAD(__VA_ARGS__); printf("[rmprobe] VERDICT: blocked at this step\n"); exit(1); } while (0)

static u32 rm_alloc(u32 parent, u32 cls, void *p, u32 sz) {
    NVOS21 a = { .hRoot = hRoot, .hObjectParent = parent, .hClass = cls, .pAllocParms = (u64)(uintptr_t)p, .paramsSize = sz };
    if (ioctl(fd_ctl, ESC_RM_ALLOC, &a) < 0) { last_status = 0xffffffff; return 0; }
    last_status = a.status;
    return a.status ? 0 : a.hObjectNew;
}
static u32 rm_control(u32 obj, u32 cmd, void *p, u32 sz) {
    NVOS54 c = { .hClient = hRoot, .hObject = obj, .cmd = cmd, .params = (u64)(uintptr_t)p, .paramsSize = sz };
    if (ioctl(fd_ctl, ESC_RM_CONTROL, &c) < 0) return last_status = 0xffffffff;
    return last_status = c.status;
}
static int open_dev_registered(void) {
    char path[32]; snprintf(path, sizeof path, "/dev/nvidia%d", gpu_minor);
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return -1;
    if (ioctl(fd, ESC_REGISTER_FD, &fd_ctl) < 0) { close(fd); return -1; }
    return fd;
}
static const char *cls_name(u32 c) {
    switch (c) {
    case 0xc06f: return "PASCAL_CHANNEL_GPFIFO_A"; case 0xc36f: return "VOLTA_CHANNEL_GPFIFO_A";
    case 0xc46f: return "TURING_CHANNEL_GPFIFO_A"; case 0xc56f: return "AMPERE_CHANNEL_GPFIFO_A";
    case 0xc86f: return "HOPPER_CHANNEL_GPFIFO_A"; case 0xc96f: return "BLACKWELL_CHANNEL_GPFIFO_A";
    case 0xc0c0: return "PASCAL_COMPUTE_A"; case 0xc1c0: return "PASCAL_COMPUTE_B"; case 0xc3c0: return "VOLTA_COMPUTE_A";
    case 0xc5c0: return "TURING_COMPUTE_A"; case 0xc6c0: return "AMPERE_COMPUTE_A"; case 0xc7c0: return "AMPERE_COMPUTE_B";
    case 0xc9c0: return "ADA_COMPUTE_A"; case 0xcbc0: return "HOPPER_COMPUTE_A"; case 0xcdc0: return "BLACKWELL_COMPUTE_A";
    case 0xc361: return "VOLTA_USERMODE_A"; case 0xc461: return "TURING_USERMODE_A"; case 0xc561: return "AMPERE_USERMODE_A";
    case 0xc0b5: return "PASCAL_DMA_COPY_A"; case 0xc1b5: return "PASCAL_DMA_COPY_B"; case 0xc3b5: return "VOLTA_DMA_COPY_A";
    case 0xc5b5: return "TURING_DMA_COPY_A"; case 0xc6b5: return "AMPERE_DMA_COPY_A"; case 0xc7b5: return "AMPERE_DMA_COPY_B";
    case 0xa06c: return "KEPLER_CHANNEL_GROUP_A"; case 0x9067: return "FERMI_CONTEXT_SHARE_A"; case 0x90f1: return "FERMI_VASPACE_A";
    default: return NULL;
    }
}

int main(int argc, char **argv) {
    int gpu_index = argc > 1 ? atoi(argv[1]) : 0;
    fd_ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    if (fd_ctl < 0) DIE("open /dev/nvidiactl");
    OK("opened /dev/nvidiactl");
    fd_uvm = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    fd_uvm2 = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    if (fd_uvm < 0 || fd_uvm2 < 0) BAD("open /dev/nvidia-uvm"); else OK("opened /dev/nvidia-uvm");

    char ver[64] = {0};
    { FILE *pv = popen("grep -o -m1 '[0-9]\\+\\.[0-9]\\+\\.[0-9]\\+' /proc/driver/nvidia/version", "r");
      if (pv) { if (fgets(ver, sizeof ver, pv)) ver[strcspn(ver, "\n")] = 0; pclose(pv); } }
    rm_api_version_t rv = { .cmd = 0 }; strncpy(rv.ver, ver, sizeof rv.ver - 1);
    int vr = ioctl(fd_ctl, ESC_CHECK_VERSION, &rv);
    if (vr < 0) BAD("CHECK_VERSION_STR (driver '%s')", ver); else OK("driver %s, CHECK_VERSION_STR reply %u", ver, rv.reply);

    if (!(hRoot = rm_alloc(0, 0x41, NULL, 0))) DIE("NV01_ROOT_CLIENT (RM_ALLOC ioctl)");
    OK("root client 0x%x  <- RM ioctls are allowed", hRoot);

    if (fd_uvm >= 0) {
        UVM_INIT ui = {0};
        if (ioctl(fd_uvm, UVM_INITIALIZE, &ui) < 0 || ui.rmStatus) { last_status = ui.rmStatus; BAD("UVM_INITIALIZE"); }
        else {
            OK("UVM_INITIALIZE");
            // libcuda/tinygrad/llm.asm treat MM_INITIALIZE as optional: a failure is printed as a warning and not counted
            UVM_MMINIT mi = { .uvmFd = fd_uvm };
            if (ioctl(fd_uvm2, UVM_MM_INITIALIZE, &mi) < 0 || mi.rmStatus) printf("[rmprobe] warn UVM_MM_INITIALIZE failed (status 0x%x, errno %d); optional, not counted\n", mi.rmStatus, errno);
            else OK("UVM_MM_INITIALIZE");
        }
    }

    static card_info_t ci[64];
    if (ioctl(fd_ctl, ESC_CARD_INFO, ci) < 0) DIE("CARD_INFO");
    int found = 0, idx = 0; u32 gpu_id = 0;
    for (int i = 0; i < 64; i++) if (ci[i].valid) {
        OK("card %d: id 0x%x minor %u pci %04x:%02x:%02x.%x dev %04x:%04x fb %llu MiB", idx, ci[i].gpu_id, ci[i].minor_number,
           ci[i].pci_domain, ci[i].bus, ci[i].slot, ci[i].func, ci[i].vendor_id, ci[i].device_id, (unsigned long long)(ci[i].fb_size >> 20));
        if (idx++ == gpu_index) { gpu_id = ci[i].gpu_id; gpu_minor = ci[i].minor_number; found = 1; }
    }
    if (!found) DIE("no GPU %d", gpu_index);

    int fd_dev = open_dev_registered();
    if (fd_dev < 0) DIE("open /dev/nvidia%d + REGISTER_FD", gpu_minor);
    OK("opened /dev/nvidia%d and registered it", gpu_minor);

    IDINFO_V2 id = { .gpuId = gpu_id };
    if (rm_control(hRoot, 0x205, &id, sizeof id)) DIE("GET_ID_INFO_V2");
    NV0080_ALLOC dp = { .deviceId = id.deviceInstance, .hClientShare = hRoot };
    if (!(hDevice = rm_alloc(hRoot, 0x80, &dp, sizeof dp))) {
        u32 ids[33]; memset(ids, 0xff, sizeof ids); ids[0] = gpu_id; ids[32] = 0;
        rm_control(hRoot, 0x215, ids, sizeof ids);
        if (!(hDevice = rm_alloc(hRoot, 0x80, &dp, sizeof dp))) DIE("NV01_DEVICE_0");
    }
    u32 sd = 0;
    if (!(hSubdev = rm_alloc(hDevice, 0x2080, &sd, sizeof sd))) DIE("NV20_SUBDEVICE_0");
    OK("device 0x%x subdevice 0x%x", hDevice, hSubdev);

    struct { u32 flags; u8 name[256]; } nm = {0};   // ascii/unicode union, 260 bytes
    if (!rm_control(hSubdev, 0x20800110, &nm, sizeof nm)) OK("GPU name: %s", nm.name);

    // NV2080_CTRL_CMD_MC_GET_ARCH_INFO (0x20801701): architecture + implementation
    struct { u32 architecture, implementation, revision; u8 subRevision; u8 pad[3]; } ai = {0};
    if (!rm_control(hSubdev, 0x20801701, &ai, sizeof ai)) OK("arch 0x%x impl 0x%x rev 0x%x", ai.architecture, ai.implementation, ai.revision);
    else BAD("MC_GET_ARCH_INFO");

    // NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2 (0x800292)
    static struct { u32 numClasses; u32 classList[200]; } cl;   // NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE is 200 in 580 (160 in older drivers)
    if (!rm_control(hDevice, 0x800292, &cl, sizeof cl)) {
        printf("[rmprobe] ok   %u classes; known ones:", cl.numClasses);
        for (u32 i = 0; i < cl.numClasses && i < 200; i++) { const char *n = cls_name(cl.classList[i]); if (n) printf(" %s(0x%x)", n, cl.classList[i]); }
        printf("\n[rmprobe]      all:"); for (u32 i = 0; i < cl.numClasses && i < 200; i++) printf(" %x", cl.classList[i]); printf("\n");
    } else BAD("GET_CLASSLIST_V2");

    VASPACE vs = { .flags = 0x48, .vaSize = 0x0001fffffb000000ull, .vaBase = 0x1000 };
    u32 hVA = rm_alloc(hDevice, 0x90f1, &vs, sizeof vs);
    if (!hVA) { vs.flags = 0x08; hVA = rm_alloc(hDevice, 0x90f1, &vs, sizeof vs); }
    if (!hVA) BAD("FERMI_VASPACE_A"); else OK("vaspace 0x%x (flags 0x%x)", hVA, vs.flags);

    GIDINFO gi = { .flags = 2, .length = 16 };
    if (rm_control(hSubdev, 0x2080014a, &gi, sizeof gi)) BAD("GET_GID_INFO");
    else if (fd_uvm >= 0 && hVA) {
        UVM_REGGPU rg = { .rmCtrlFd = -1 }; memcpy(rg.uuid, gi.data, 16);
        if (ioctl(fd_uvm, UVM_REGISTER_GPU, &rg) < 0 || rg.rmStatus) { last_status = rg.rmStatus; BAD("UVM_REGISTER_GPU"); }
        else {
            UVM_REGVA rva = { .rmCtrlFd = fd_ctl, .hClient = hRoot, .hVaSpace = hVA }; memcpy(rva.uuid, gi.data, 16);
            if (ioctl(fd_uvm, UVM_REGISTER_GPU_VASPACE, &rva) < 0 || rva.rmStatus) { last_status = rva.rmStatus; BAD("UVM_REGISTER_GPU_VASPACE"); }
            else OK("GPU and VA space registered with UVM");
        }
    }

    // Turing+ doorbell: TURING_USERMODE_A under the subdevice, mapped through /dev/nvidia<N>
    u32 um = 0;
    for (u32 c = 0xc561; c >= 0xc361 && !um; c -= 0x100) if ((um = rm_alloc(hSubdev, c, NULL, 0))) OK("usermode class 0x%x allocated", c);
    if (um) {
        int mfd = open_dev_registered();
        NVOS33FD m = { .hClient = hRoot, .hDevice = hDevice, .hMemory = um, .length = 0x10000, .flags = 2 /*read-write*/, .fd = (u32)mfd };
        if (mfd < 0 || ioctl(fd_ctl, ESC_RM_MAP_MEMORY, &m) < 0 || m.status) { last_status = m.status; BAD("map usermode"); }
        else {
            void *p = mmap(NULL, 0x10000, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
            if (p == MAP_FAILED) BAD("mmap usermode"); else OK("usermode page mapped at %p (doorbell reachable)", p);
        }
    } else printf("[rmprobe] note no usermode class (expected on Pascal)\n");

    printf("[rmprobe] VERDICT: %s (%d soft failures)\n", fails ? "RM reachable, see failures" : "all RM steps allowed", fails);
    return fails ? 3 : 0;
}
