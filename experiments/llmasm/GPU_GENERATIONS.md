# NVIDIA GPU generations: what changes for a no-CUDA (raw RM ioctl) compute path

This is a map for porting llm.asm's GPU path, or any tinygrad-style driver, from one GPU
generation to another, so we stop searching blind. Pascal-specific bugs and how they showed up are
in [pascal/PORTING_NOTES.md](pascal/PORTING_NOTES.md).

Each cell is tagged with where it comes from:
- **[H]**: checked in NVIDIA's open-gpu-doc class headers (`classes/compute`, `classes/host`) on
  2026-12-05.
- **[M]**: measured on our GTX 1060 (Pascal sm_61, driver 550.163.01).
- **[T]**: measured on Kaggle's Tesla T4 (Turing sm_75, open kernel module 580.178.04) by the Kaggle
  thread (branch claude/project-thread-8mzqqd, `experiments/llmasm/kaggle/tprobe.c`); see the
  section below.
- **[K]**: general knowledge (CUDA docs, mesa/tinygrad behaviour) that has not been verified here.
  Check it on the card before relying on it.

## Identity

| | Kepler | Maxwell | Pascal | Volta | Turing | Ampere | Ada | Hopper | Blackwell |
|---|---|---|---|---|---|---|---|---|---|
| SM (cubin arch) | sm_30/35/37 | sm_50/52/53 | sm_60/61/62 | sm_70/72 | sm_75 | sm_80/86/87 | sm_89 | sm_90 | sm_100/120 |
| Example cards | GTX 680/780 | GTX 750/970/980 | **GTX 1060**/1080, P100 | V100, Titan V | RTX 20xx, GTX 16xx | A100 (sm_80), **RTX 30xx** (sm_86) | **RTX 40xx** | H100 | B200, RTX 50xx |
| Compute class | KEPLER_COMPUTE_A/B a0c0/a1c0 [H] | MAXWELL_COMPUTE_A/B b0c0/b1c0 [H] | PASCAL_COMPUTE_A/B c0c0/**c1c0** [H][M] | VOLTA_COMPUTE_A c3c0 [H] | TURING_COMPUTE_A c5c0 [H] | AMPERE_COMPUTE_A/B c6c0/**c7c0** [H] | ADA_COMPUTE_A c9c0 [H] | HOPPER_COMPUTE_A cbc0 [H] | BLACKWELL_COMPUTE_A/B cdc0/cec0 [H] |
| GPFIFO class | KEPLER_CHANNEL_GPFIFO_A a06f [H] | MAXWELL_CHANNEL_GPFIFO_A b06f [H] | PASCAL_CHANNEL_GPFIFO_A c06f [H][M] | VOLTA_CHANNEL_GPFIFO_A c36f [H] | TURING_CHANNEL_GPFIFO_A c46f [H] | AMPERE_CHANNEL_GPFIFO_A c56f [H] | c56f [K] | HOPPER c86f [K] | c96f/ca6f [K] |
| llm.asm hand SASS runs? | no | no | no | no | no | **yes (sm_86)** | **yes (sm_89)** | no | no |

## Launching a kernel

| | Kepler | Maxwell | Pascal | Volta | Turing | Ampere | Ada | Hopper | Blackwell |
|---|---|---|---|---|---|---|---|---|---|
| QMD versions in the header | 00_06, 01_06, 01_07 [H] | 01_07 [K] | 01_07, 02_00, **02_01** [H][M] | 02_02 [H] | 02_02 [K] | 02_03, 02_04, **03_00** [H] | 02_04, 03_00 [H] | 03_00, 04_00 [H] | 04_01, 05_00, 05_01 [H] |
| Code address | SET_PROGRAM_REGION + 32-bit QMD PROGRAM_OFFSET [H] | same [H] | same [H][M] | 64-bit QMD PROGRAM_ADDRESS (bits 1536+) [H] | same [K] | same [H] | same [H] | same [K] | same [K] |
| Register count field | REGISTER_COUNT bits 1496–1503 [H] | | REGISTER_COUNT bits 984–991 [H][M] | REGISTER_COUNT and REGISTER_COUNT_V (648–656) [H] | | REGISTER_COUNT_V only, from 02_04 [H] | | | |
| Divergence stack (CRS) | yes: QMD SHADER_LOCAL_MEMORY_CRS_SIZE plus local memory [H] | yes [K] | **yes, required**; missing it gives Xid 13 "Stack Overflow" [H][M] | field still in 02_02 [H]; Volta+ use convergence barriers (BSSY/BSYNC) [K] | no CRS [K] | no CRS field in 02_03 [H] | | | |
| Shared-memory carve-out | QMD L1_CONFIGURATION [H] | | not needed for 48 KB [M] | MIN/TARGET_SM_CONFIG_SHARED_MEM_SIZE [H] | same [K] | same [H] | same [H] | same [K] | |
| Driver constants in c[0] | %ntid @0x8, %nctaid @0x14 [K] | same [K] | **%ntid @0x8, %nctaid @0x14** [M] | layout our Ampere-based code used: %ntid @0x0, %nctaid @0xc [K] | | | | | |
| Param offset in c[0] | from cubin EIATTR_PARAM_CBANK | | **0x140** [M] | 0x160 [K] | 0x160 [K] | 0x160 [K] | 0x160 [K] | 0x210 [K] | [K] |
| Submit / doorbell | write GPPut into USERD; the host polls it [K] | same [K] | same; RM-owned USERD mapped through the channel handle [M] | USERD plus usermode doorbell (VOLTA_USERMODE_A) [K] | same [K] | same [K] (tinygrad) | same [K] | same [K] | [K] |
| Context share / subcontexts | no | no | **don't allocate** FERMI_CONTEXT_SHARE_A: Xid 13 CLASS_SUBCH_MISMATCH [M] | VEID subcontexts [K] | yes [K] | yes, llm.asm allocates one [K] | yes [K] | yes [K] | yes [K] |
| PTE kind for plain memory | 0 = PITCH [K] | 0 [K] | 0; 6 is a depth kind [K] | | 6 = GENERIC_MEMORY [K] | 6 (tinygrad, llm.asm) [K] | 6 [K] | | |

## What the hardware offers kernels (this decides kernel design)

| | Kepler | Maxwell | Pascal sm_61 | Volta | Turing | Ampere sm_86 | Ada | Hopper | Blackwell |
|---|---|---|---|---|---|---|---|---|---|
| int8 dot (`dp4a`) | no | no | **yes** (sm_61 only, not sm_60) [K] | yes | yes | yes | yes | yes | yes |
| Fast fp16 | no | sm_53 only | **no**: fp16 is 1/64 rate on sm_61 [K] | yes | yes | yes | yes | yes | yes |
| Tensor cores (mma) | – | – | – | fp16 | fp16, int8, int4 | +bf16, tf32 | +fp8 | +fp8, wgmma | +fp4 |
| Warp scheduling | lockstep | lockstep | **lockstep**: `__shfl_sync` assumes a converged warp [K] | independent threads | independent | independent | independent | independent | independent |
| SASS encoding | 64-bit + control words | 64-bit, 1 control word per 3 instructions | same as Maxwell [K] | 128-bit, control bits inline [K] | same | same | same | changed [K] | changed [K] |

## Turing, measured on a Kaggle T4 [T] (2026-12-05)

Raw sm_75 kernels ran with no libcuda on the first try. Where this differs from Pascal:

| | Turing T4, driver 580.178.04 (open module) | Pascal 1060, driver 550.163.01 |
|---|---|---|
| Context share | async `FERMI_CONTEXT_SHARE_A` works | must be omitted (Xid 13 CLASS_SUBCH_MISMATCH) |
| USERD | client-owned, inside the GPFIFO memory at +0x80000 | RM-owned, mapped via the channel handle |
| Doorbell | write GPPut to USERD, then the work-submit token (from 0xc36f0108) to `TURING_USERMODE_A` + 0x90 | GPPut in USERD only |
| QMD | v02_03: program address absolute at dwords 48/49, REGISTER_COUNT_V at dword 20 bits 8..16, min/max/target SM shared-memory config as KB/4+1 | v02_01: PROGRAM_OFFSET from SET_PROGRAM_REGION |
| Driver constants | %ntid at c[0][0x0], %nctaid at c[0][0xc] | c[0][0x8], c[0][0x14] |
| Param bank offset | 0x160 | 0x140 |
| RM struct sizes | NVOS46 64, VASPACE 56, CHANNEL_ALLOC 368, GPFIFO_SCHEDULE params 3 | 56, 48, 360, 2 |
| Kernel round trip | 23 us | 24 us |

CUDA 13 cubins carry new ELF e_flags (0x6004b04), so don't parse the SM version from them; take it
from the per-generation table instead. The struct sizes change with the driver version, not only the
GPU, which is why `nvp.h` now refuses untested drivers.

## Bring-up order for a new card

1. **Probe:** device open, channel, compute class and a smoke kernel (`pascal/probe.c` pattern).
   Check `journalctl -k | grep Xid` after every failure; the Xid text names the subsystem.
2. **`t_ids` probe** (`pascal/test_kernels.cu`): check block, thread, lane and warp ids with 1, 8
   and 64 CTAs. This catches the driver-constant layout at once.
3. **`t_wmax` probe:** warp shuffles give every lane the same result.
4. **Unit tests** on known vectors (`QWEN3_UNIT=1`), then `CHECK=1`, which compares every kernel
   with NumPy.
5. Only then benchmark.

Read what the cubin tells you instead of hard-coding it: the EIATTRs for param bank, CRS stack
size, frame size, and register count from `sh_info >> 24`.
