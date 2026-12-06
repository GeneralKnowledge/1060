# Porting llm.asm's no-CUDA GPU path to Pascal: pain points

llm.asm talks to the GPU through raw `/dev/nvidia*` RM ioctls and launches kernels with
hand-built QMDs. All of that is tuned for Ampere (SM86) and Ada (SM89). These are the things that
broke on the GTX 1060 (GP106, sm_61, driver 550.163.01), roughly in the order we hit them.

Each row is something a universal port has to look up per GPU generation rather than hard-code.
"How it failed" says how the problem showed up, which is the expensive part to rediscover.

| # | Area | Ampere / llm.asm | Pascal (sm_61) | How it failed |
|---|------|------------------|----------------|---------------|
| 1 | Device open | allocate NV01_DEVICE_0 straight away | open `/dev/nvidia0` and REGISTER_FD it first | NV01_DEVICE_0 status 0x1b |
| 2 | USERD | client-allocated USERD, GPPut written there | RM-owned USERD, mapped through the channel handle; client USERD is never polled | semaphore timeout, GPGet stays 0 |
| 3 | Context share | FERMI_CONTEXT_SHARE_A per channel | none: async ctxshare breaks the compute subchannel | Xid 13 CLASS_SUBCH_MISMATCH on SET_OBJECT |
| 4 | Classes | AMPERE_CHANNEL_GPFIFO_A, AMPERE_COMPUTE_B | PASCAL_CHANNEL_GPFIFO_A c06f, PASCAL_COMPUTE_B c1c0 on subchannel 1 | - |
| 5 | Channel VA space | passed in the channel alloc params | inherited from the channel group; passing it again is rejected | PASCAL_CHANNEL_GPFIFO_A status 0x1f |
| 6 | QMD | v03_00, absolute program address | v02_01: SET_PROGRAM_REGION + 32-bit PROGRAM_OFFSET | - |
| 7 | Param bank | offset differs by generation | 0x140; read EIATTR_PARAM_CBANK from the cubin instead of hard-coding | - |
| 8 | Driver constants | layout our port copied: %ntid at c[0][0x0], %nctaid at c[0][0xc] | %ntid at c[0][0x8], %nctaid at c[0][0x14] | **silent**: blockDim = gridDim = 1 in every kernel. Single-CTA kernels and kernels that never read them were correct; the copy kernel was correct but ran 30x slower; quantize kernels gave wrong numbers. Found with a thread-id probe kernel |
| 9 | CRS stack | (Volta+ has no CRS stack) | QMD SHADER_LOCAL_MEMORY_CRS_SIZE plus local memory: any kernel with divergent branches needs it | Xid 13 "Stack Overflow" (warp ESR) |
| 10 | Local memory size | - | per SM/TPC size × number of SMs must fit the buffer, or high-numbered SMs write past it | Xid 13 "Stack Error", from stacks written into the pushbuffer |
| 11 | Constant cache | - | a reused QMD/cbuf0 slot needs CONSTANT_BUFFER_INVALIDATE (or a fresh slot) | **silent**: later copies used the first copy's params, so weights never arrived and every token came out as id 0 |
| 12 | PTE kind | `format = 6` = GENERIC_MEMORY on Turing+ | 6 is a Z16 depth kind on Pascal; plain linear is 0 (PITCH) | no visible symptom yet; changed defensively |
| 13 | Struct sizes (550 driver) | - | NVOS46 56 B, VASPACE 48 B, CHANNEL_ALLOC 360 B, GPFIFO_SCHEDULE 2 B, card_info 72 B (1-byte NvBool) | ioctl errors or garbage fields |
| 14 | Per-thread local frames | - | a kernel with a local array (bonsai `k_accept`, 16 B frame, `SHADER_LOCAL_MEMORY_LOW_SIZE` 16) faults even though the CRS part of local memory works; layout not understood yet. Workaround: keep kernels local-free (`nvp_launch` refuses them, `NVP_ALLOW_LOCAL=1` overrides) | Xid 13 "Out Of Range Address" on GPC 0 TPC 0, semaphore timeout; cost two runs because it looked like a semaphore bug |
| 15 | Register spills are invisible to the loader | - | a spilling kernel's frame size is not in its own `.nv.info.<kernel>` section, so `k->local` read 0 and the row-14 guard let it through (tune thread 2026-12-06: `k_q2c3_r2` and the `__launch_bounds__`-capped mat-vecs, 6-275 LDL/STL). `mod_load` now counts LDL (0xef40) / STL (0xef50) opcodes and `nvp_launch` refuses spilling kernels; `kernel_audit.py` prints the count | Xid 13 Out Of Range Address + Xid 31 MMU fault at 0x0, semaphore timeout; q2_bench had hung at the same kernel in an earlier run without anyone connecting it |

## What made debugging work

- `check_ref.py` (run_qwen3.sh `CHECK=1`): dump every buffer after each launch of the first token
  and recompute each kernel in NumPy from the GPU's own inputs. The first BAD line names the
  kernel.
- `QWEN3_UNIT=1` (`UNIT=1`): seconds-long kernel tests on known vectors, with no weight upload.
- `test_kernels.cu` probes, especially `t_ids` (block, thread, lane and warp ids per thread),
  which found #8 straight away.
- Report the worst element with its block. A same-value repeat across runs means a deterministic
  bug, not a memory race.
- `build_cubin.py`: NVRTC from pip, no CUDA toolkit. It reproduces the committed cubin bit for bit.

## For a universal port

Keep one per-generation table (classes, QMD version and field layout, driver-constant offsets,
param bank offset, CRS/local memory rules, PTE kind, ctxshare yes/no, USERD ownership). Read
whatever the cubin can supply (EIATTRs: param bank, CRS size, frame size, register count) instead
of hard-coding it. Then run the probe kernels (`t_ids`, `t_wmax`) as a self-test before trusting
any new GPU.

## Optimisations: do they carry forward to newer cards?

The user's idea (2026-12-05): a win found on the 1060 should feed the newer, faster cards too.
Each optimisation is tagged **carries** (applies to all newer generations), **partly** (the idea
carries but the numbers need re-tuning), or **Pascal-only**. Newer cards have more bandwidth and
compute, so anything that saves bytes or CPU-side overhead usually helps them *more*.

| Optimisation (where) | Gain on the 1060 | Carries forward? |
|---|---|---|
| Whole token in one static pushbuffer, dynamic values (token, pos) in a VRAM `State` (qwen3_pascal.c) | No CPU sync between the 284 launches; a large part of 183 vs 112 tok/s at 0.6B | **carries**: the faster the card, the bigger launch overhead is as a share of a token |
| Repack weights into aligned per-row arrays: `[K int8]` + separate `[K/32 fp16]` scales (gguf blocks are 34 B, misaligned) | Two 16-byte `__ldg` loads per 32-weight block | **carries**: every generation prefers 16-byte aligned loads; also the plan for Q2_0 (64 weights = one 16-byte load) and fork PQ2_0/PTQ1_0 |
| One warp per row, 4 rows per 128-thread CTA, lanes stride over blocks, shuffle reduction | ~60-64% of bandwidth for the whole token | **partly**: the shape carries; rows per CTA and unroll depth need re-tuning per SM count and bandwidth |
| Several rows per warp (activations stay in registers across rows): Q2_0 mat-vec R=4 vs R=1 (bonsai/q2_bench.c, 9B shapes) | 132-170 GB/s (69-88%) vs 76-80 GB/s: ~1.9x, the biggest single lever | **partly**: the idea carries; best R depends on register file and bandwidth per SM, re-sweep per card |
| Q2_0 codes kept as 0..3 with int8 activations permuted per 16-group, so `(w >> 2s) & 0x03030303` feeds dp4a directly; subtract `d_x * sum(q_x)` | 4 shift+mask per 32-bit word, no byte shuffles | **carries**: pure ALU savings; matters less on cards with more ALU per byte |
| int8 activations per 32-block + `dp4a` (sm_61+) | 4 MACs per instruction, int path | **partly**: dp4a exists on all later cards; Turing+ could use int8 tensor cores (mma) for prefill, not for one-token decode |
| BAR1 staging for weight upload | Load 0.8 s instead of 22 s (and 251 s before the driver-constant fix) | **carries**: BAR1 is bigger on newer cards (resizable BAR), so even better |
| Fold argmax into the LM-head kernel (`k_lmhead_argmax`, 64-bit atomicMax key) | No logits round trip to the CPU | **carries** |
| Base-3 PTQ1_0 decode costs more than its bytes save (low-bit thread, ggml 26-37% vs 60-64% for PQ2_0) | Prefer formats that decode with masks on Pascal | **partly**: newer cards have more ALU per byte, so the decode cost shrinks; re-measure |

New entries are added here as the Bonsai kernels (Q2_0 mat-vec, DeltaNet, Hadamard transform),
the Kaggle T4 port and the low-bit 27B kernel work report results.

## Model-format pain points (Bonsai / Qwen3.5)

- PrismML's `prism.hadamard` folds a Walsh-Hadamard rotation into every weight: the engine must
  apply `x -> H(s * x)` before each folded matmul, and `e = s * (H z)` after the embedding lookup.
  The GPU engine needs an FWHT kernel (block 4096).
- Two versions exist. The 9B file is v1 (separate folded `output.weight`). The 4B file is v2
  (`tied_output`: no `output.weight`, the latent `token_embd` doubles as the folded output head).
  Read `prism.hadamard.version` and `tied_output`; don't assume one.
- `ssm_out` with `gdn_v_grouped` expects its input regrouped from tiled `[rep, nk, hd]` to
  grouped `[nk, rep, hd]` before the transform.
