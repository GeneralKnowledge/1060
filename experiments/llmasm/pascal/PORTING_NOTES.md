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
