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

Kaggle's GPU queue can take hours, so every run is one big bundle, never a single small check. The bundle
packs the whole `experiments/llmasm` tree (paths kept); on Kaggle `kaggle/nvt.h` replaces `pascal/nvp.h`
and the sm_75 cubins replace the sm_61 ones, so the 1060's scripts run unchanged. GPU 0 only
(`CUDA_VISIBLE_DEVICES=0`, so llama.cpp does not split layers over the two T4s). Parts, safest first:

1. Qwen3-0.6B Q8_0 (`qwen3_entry.sh`, `SKIP_REF=1`): unit tests, speed and greedy ids vs llama.cpp b12021
   (pinned tag, clone retried; also builds llama.cpp for the later parts).
2. Bonsai-9B Q2_0 vs llama.cpp (`bonsai/bench_bonsai.sh`, 2 rounds).
3. Bonsai-9B MTP (`bonsai/run_mtp.sh`: ND 1, 2, and 2 with a 32k draft vocab).
4. Server mode (`bonsai/run_serve.sh`, `AGENT=0`): engine checks, tokenizer/template, needles, streaming,
   JSON, reuse, speed vs llama-server.
5. T4 tuning sweep (`kaggle/t4_tune.sh`): the engine's env knobs (add rows/warp, k_prep2 G, pushbuffer
   variants, wait polling; prefill T, WR, prep G) interleaved with the defaults, ids checked.
6. Bonsai-27B Q2_0 (D 5120, fits the T4's 15 GB): token-0 per-layer check vs the fp32 NumPy reference
   (`bonsai/run_27b.sh CHECK=1`), then speed and ids vs llama.cpp (`bench_bonsai.sh`, 1 round).
   Q2_0 models with D > 4096 run token by token (prefill and MTP paths are sized for the 9B).

The two T4s run in parallel lanes (each part still uses one GPU, so comparisons stay one GPU vs one):
GPU 0 runs parts 1, 2, 3, 6; GPU 1 runs parts 5 then 4 from a copy of the tree (`NVP_GPU=1` in nvt.h,
`CUDA_VISIBLE_DEVICES=1` for llama.cpp, `CUDA_DEVICE_ORDER=PCI_BUS_ID` so both mean the same card).
`PARTS="2 6"` selects parts. If llama.cpp fails to build, the Bonsai parts still run our engine alone.
The run fails if any part fails; the log ends with a summary block.

### Results so far

- Bundle v2 (2026-12-06): Qwen3 teacher-forced vs fp32: 26/29 positions agree, the 3 others are
  near-ties (gaps 0.100, 0.014, 0.029), so our T4 output is numerically sound. llama.cpp did not build
  (the tag clone fell back to master, whose web-UI asset step fails); fixed by pinning with retries.
- Bundle v3 (c53a3bb, one lane; raw logs on branch claude/kaggle-logs-20261206):
  - Bonsai-27B Q2_0 fully on one T4: token-0 per-layer check vs fp32 NumPy **passed** (worst layer rel err
    0.0078, tolerance 0.01); upload 10.5 s (7.66 GB); decode **27.0 tok/s** (run 1 of 128 tokens).
  - Bonsai-9B Q2_0 one-token decode **82.5 tok/s** (the 1060 does 58-61). Server engine on the T4:
    host-picked = GPU greedy 64/64, checkpoint and live prompt reuse = cold runs, 2K-token prompt batched
    prefill 351 tok/s vs 194 for 4-column passes.
  - Failures, all fixed since: (1) every second run inside one engine process (`BONSAI_REPEAT`), the
    tuning sweep and the MTP path hung. Cause: scratch copies made after a pushbuffer was built ran
    `PB[0..PB.n)` with `PB.n` past 4096, replaying stale scratch commands and the zero-filled gap. Pascal
    treats those zero dwords as no-ops; Turing faults. Fixed in `bonsai_pascal.c` (PB.n reset; `run_now`
    now refuses such a run on every GPU). (2) llama.cpp b12021 itself failed in its web-UI asset step
    (partial download of prebuilt assets): now built with `-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF`.
    (3) a timeout in the ours-only path exited 0 (no pipefail): fixed. `nvt.h` now dumps the channel error
    notifier and the last 32 submits/waits on any timeout, since Kaggle has no Xid log.

## Bundle v5 (2026-12-07, commit 497b73f, logs branch claude/kaggle-logs-v5)

Two lanes, 14 experiments, per-experiment status files + manifest + REPORT.md (`kaggle/v5/`). 10 PASS / 4 FAIL,
and every FAIL turned out to be the harness, not the engine:

| | Ours | llama.cpp b12021 | |
|---|---|---|---|
| Qwen3-0.6B Q8_0 decode | 277-278 tok/s | 163.3 | 1.70x |
| Bonsai-9B Q2_0 decode | 82.8 tok/s | 49.4 | 1.67x; ids: near-tie at 32 (fp32 gap 0.038) |
| Bonsai-9B + MTP (2 drafts, 32K draft vocab) | 146.3 tok/s | | 1.78x the one-token engine, 90-93% accepted |
| Bonsai-27B Q2_0 decode | 26.8 tok/s | 16.7 | 1.60x; 128/128 ids identical; token-0 layers worst 0.78% |
| Server generation | 108-131 tok/s | 48 | |
| Server TTFT, 30K prompt | 112 s | 33 s | **3.4x slower** (llama.cpp's prompt GEMMs use int8 tensor cores) |

- FAIL c_9b_mtp: MTP and the one-token engine split at a near-tie (pos 32, gap 0.058); run_mtp.sh now classifies that.
- FAIL c_9b_mtp_langs: no tokenizer in that step; LLAMA_BIN passed, serve.py tokenizer fallback.
- FAIL f_tune: tune_check hit its 3600 s limit (now 8400); q8_bench "Q4 BAD" was the bench's unsigned h2f (fixed on
  p14psn, merged). End to end the Q4 MTP layer keeps acceptance (344/558 vs 343/562) and decodes 1.056x faster.
- FAIL i_serve: batched prefill vs 4-column passes split twice just past the 0.1-nat logit rule (arbiter prefers defaults).

## Bundle v6 (`./run_kaggle.sh v6`): tensor-core prefill

`bonsai/tc_kernels.cuh` k_q2m16 / k_q2m16r2: the Q2_0 prefill GEMM on Turing int8 tensor cores (mma.m8n8k16),
built to be bit-identical to k_q2g16w4 (same exact per-32 integer sums, same float order). Toggle BONSAI_PF_MMA=1|2
(refused on the Pascal runtime). v6 checks bit-identity on every 9B tensor (q2_bench), A/Bs TTFT at 2K-30K, and runs
the server half of the suite with it against llama-server, plus the v5 reruns. `./run_kaggle.sh v6` (`v5` = full plan).

## Bundle v7 (`./run_kaggle.sh v7`, default plan of bundle_v5.sh): 16 GB tuning + wider passes

Goal: learn how the engine and the autotuner scale to more VRAM. GPU 1 lane: `t_q2bench` (k_q2m32 / k_q2m64 must be
bit-identical to k_q2g16w4 per column) -> `t_tune` (phase A incl. PREFILL 32/64 on tensor cores, W = 32/64 vs 16,
T = tensor cores vs dp4a, C = profiles; 2K/8K/16K/30K) -> `t_autotune` (full mode on a 16 GB T4: context fit up to
128K, pass width, PF_MMA (cc >= 7.5 only), MTP Q4 vs Q8, ND, agents 1-16 with paged K/V at 16x32K and 8x64K; profile
written into the run dir). GPU 0 lane: `a_qwen3` (builds llama.cpp) -> `i_serve_wide` (server with PF_MMA=1 and
64-token passes vs llama-server, then needles at 60K and 120K in a 128K context) -> `c_9b_mtp` rerun.

## Bundle v8: port check (2026-12-12)

`./run_kaggle.sh v8` (slug `llmasm-v8`). Thread "Port our engine improvements to iPhone and T4"; plan in the
project files (`porting/plan.md`). Runs the merged engine line (gkdu7e + PR 32 PTQ1_0 + PR 33 K8/V4 + PR 36
activation reuse + shared-tile attention) on both T4s to see which 1060 gains carry to Turing.

- GPU 0: `a_qwen3` (stock llama.cpp b12021 build), `w_table` (run_table.sh: PrismML fork plain / MTP 1-2 / -np 4 vs ours
  plain / ND 1-2 / adaptive MTP / 4 agents / PTQ1_0 plain + adaptive, TTFT 256 + 30K), `x_27b` (27B PTQ1_0 vs fork),
  `y_kvq` (K8/V4 vs fp16 at 64K and 120K).
- GPU 1: `r_ra_gate` (PR 36), `s_scale` (8/16 agents), `u_shatt` (shared-tile attention), `t_q2bench`, `t_autotune` (v7's 16 GB tuning).
- The sm_75 cubins are built on Kaggle (NVRTC 12.6 from pip); the K/V test texts travel as the private dataset
  `<user>/llmasm-kvq-corpus` (created or versioned by run_kaggle.sh); the 9B PTQ1_0 file is repacked on Kaggle.
- Every experiment writes `status.json` + logs to /kaggle/working as it finishes. `RESUME=out/llmasm-v8 ./run_kaggle.sh v8`
  reruns only the experiments that did not pass.
- Estimated 5-6 h on Kaggle (both GPUs in one session). DRY=1 in a scratch copy checks the plan (never in the checkout:
  it swaps nvt.h and the cubins into the tree).
