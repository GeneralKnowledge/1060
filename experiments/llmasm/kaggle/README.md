# llm.asm on Kaggle GPUs

Goal: run llm.asm's no-CUDA GPU path (direct `/dev/nvidia*` RM ioctls + raw kernels,
ported to Pascal in `../pascal`) on a Kaggle GPU. Kaggle now offers T4 x2
(Turing, sm_75); P100 is retired.

## K1: feasibility probe

`rmprobe.c` only talks to the driver: opens `/dev/nvidiactl`, `/dev/nvidia<N>`,
`/dev/nvidia-uvm`, allocates client / device / subdevice / VA space, registers
with UVM, lists the GPU's classes and maps the Turing usermode doorbell page.
No kernel is launched. If a container blocks the RM ioctls this fails at the
root client step.

From the laptop (kaggle CLI + credentials already set up):

    cd ~/1060/experiments/llmasm/kaggle && ./run_kaggle.sh probe

It pushes a private GPU script `llmasm-probe`, waits, and prints `probe.log`.
`pack.py` bundles the sources into the single file Kaggle runs.

K1 result (2026-12-05): **feasible.** Kaggle T4 x2, driver 580.178.04 (NVIDIA
open kernel module), running as root. Root client, device, VA space, UVM
registration and mapping the TURING_USERMODE_A doorbell page all succeed.
CUDA 13.0 `ptxas` is at `/usr/local/cuda/bin` and still targets sm_75.

## K2: first raw kernel on Turing

    ./run_kaggle.sh turing

`tprobe.c` is `../pascal/probe.c` moved to Turing and driver 580:

| | Pascal (1060, driver 550) | Turing (T4, driver 580) |
|---|---|---|
| channel / compute class | c06f / c1c0 | c46f / c5c0 |
| submit | GPPut in USERD | GPPut in USERD, then work-submit token to usermode + 0x90 |
| QMD | v02_01, program via SET_PROGRAM_REGION + offset | v02_03, absolute program address (dwords 48/49), REGISTER_COUNT_V, SM shared-memory config fields |
| memory windows | 32-bit methods | 64-bit A/B methods, no THROTTLED |
| params in c[0] | 0x140 | read from the cubin's PARAM_CBANK (0x160 for sm_75) |
| NVOS46 / VASPACE / CHANNEL_ALLOC / SCHEDULE | 56 / 48 / 360 / 2 B | 64 / 56 / 368 / 3 B |

Struct sizes were checked against the open-gpu-kernel-modules 580.178.04 SDK
headers, and the QMD fields against open-gpu-doc `clc5c0qmd.h`. `tprobe`
refuses any driver but 580.x unless `TNV_ANY_DRIVER=1`.

The ids kernel first runs with c[0]'s driver-constant area filled with a
marker pattern, so the output shows where sm_75 reads `%ntid` and `%nctaid`
from. A 4-CTA launch then uses those offsets and checks every value. The entry
script tries the async-subcontext + client-USERD setup first, then falls
back to no subcontext and to RM-owned USERD.

K2 result (2026-12-05 14:27 UK): **PASS on the first try** with the default
setup (async subcontext, client USERD). The smoke kernel was 256/256 correct in
23 us round trip, and the ids kernel was correct over 4 CTAs x 64 threads. sm_75
reads `%ntid` from c[0][0x0] and `%nctaid` from c[0][0xc], with params at
c[0][0x160] (Pascal: 0x8 / 0x14 / 0x140). The host semaphore round trip was
3 us; the first SET_OBJECT took 1 ms. CUDA 13 cubins carry e_flags 0x6004b04
(new ELF ABI), CUDA 12.9 cubins 0x4b054b, so don't parse the SM from e_flags.
