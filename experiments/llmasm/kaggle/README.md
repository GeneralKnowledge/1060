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

## K3: Qwen3-0.6B on the T4

    ./run_kaggle.sh qwen3      # internet on: downloads the GGUF, builds llama.cpp for sm_75

`nvt.h` is the Turing twin of `../pascal/nvp.h` (same API). `../pascal/qwen3_pascal.c` runs
unchanged on top of it, with only `#include "nvt.h"` swapped in. The kernels are the 1060's
`qwen3_kernels.cu`, rebuilt for sm_75 by `build_sm75.sh`.

Result, 2026-12-05 16:30 UK (Kaggle T4, driver 580.178.04, Qwen3-0.6B Q8_0, prompt "Hello, world!"):

- Unit tests: all clean. That covers k_quant under 9 QMD variants, the t_ids/t_wmax/t_quant probes at
  1x256, 8x256 and 64x32, plus k_swiglu_q and k_rmsnorm_q.
- Decode: **278.7 tok/s** (3.59 ms/token, 284 launches/token) on warm runs 2 and 3; 202 tok/s on the
  first, cold run. Weights upload in 0.3 s.
- Output is coherent English. It wasn't compared with llama.cpp's greedy text yet: the llama.cpp
  build failed because CMake found no `CUDA::cuda_driver` in Kaggle's CUDA 13. The entry script now
  links against the driver's libcuda.
- Kaggle allows 2 batch GPU sessions at once. A push over the limit is refused, and `run_kaggle.sh`
  now stops when that happens.

Same-T4 llama.cpp comparison (run of 2026-12-05/06, prompt "Once upon a time, in a small village by
the sea,", 13 prompt tokens, 128 generated):

| | decode tok/s |
|---|---|
| no-CUDA engine (warm runs 2, 3 and one after llama.cpp) | 278.8, 278.8, 277.8 |
| llama.cpp b12021 CUDA, llama-bench tg128 | 211.8 ± 33.2 |
| llama.cpp b12021 CUDA, llama-bench tg128 with flash attention | 233.7 ± 0.7 |

That's **1.19x** llama.cpp's best setting on the same T4 (the 1060: 1.64x). Both texts start
"there was a young girl named Lila" and then differ ("who lived in a cottage" vs ". She was
known"). That run predates the near-tie-aware id comparison and the fp32 teacher-forced check
now in `qwen3_entry.sh`, so whether the split is a near-tie is not settled yet.

## Bundled run (`./run_kaggle.sh bundle`)

Kaggle's GPU queue can take hours, so from K3 on every run is one bundle, never a single small check.
`bundle_entry.sh` runs, in one session and on GPU 0 only (`CUDA_VISIBLE_DEVICES=0`, so llama.cpp does
not split layers over the two T4s):

1. Qwen3-0.6B Q8_0 (`qwen3_entry.sh`): unit tests, speed vs llama.cpp b12021, greedy ids vs llama.cpp
   (near-tie aware), teacher-forced check against the fp32 NumPy reference.
2. Ternary-Bonsai-2-9B Q2_0: `../bonsai/bench_bonsai.sh` unchanged (2 rounds x 3 timed runs per engine),
   the 1060's `bonsai_pascal.c` with `nvt.h` swapped in and `bonsai_kernels_sm75.cubin`.
3. Bonsai-9B MTP speculative decoding: `../bonsai/run_mtp.sh` (ND 1, 2, and 2 with a 32k draft vocab),
   if the PQ2_0-MTP GGUF is found on Hugging Face.

The run fails if any part fails; the log ends with a summary block.
