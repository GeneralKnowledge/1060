# How it works

## 1. Talking to the GPU without CUDA

CUDA is a user-space library (libcuda) on top of the NVIDIA kernel driver. Everything it does goes through ioctls
on `/dev/nvidiactl`, `/dev/nvidia<N>` and `/dev/nvidia-uvm`. [llm.asm](https://github.com/alesha-pro/llm.asm)
showed that an inference engine can make those calls itself on Ampere and Ada. `engine/pascal/nvp.h` does the same
for Pascal in one ~550-line C header:

1. **Bring-up.** Open the control device, allocate a resource-manager client, register the device file descriptor,
   allocate the device, subdevice and a GPU virtual address space, register with UVM.
2. **A channel.** A channel group, a GPFIFO channel (`PASCAL_CHANNEL_GPFIFO_A`, class `c06f`) and the compute
   engine (`PASCAL_COMPUTE_B`, `c1c0`) bound to subchannel 1. Work is submitted by writing GPFIFO entries and
   bumping `GPPut` in the channel's user-data page.
3. **Memory.** Video memory, system memory mapped into the GPU, and a BAR1-mapped VRAM window the CPU can write into
   directly. Weights are uploaded through a 4 MB BAR1 staging buffer (0.8 s for Qwen3-0.6B, 2.3 s for the 9B with a
   warm page cache).
4. **Kernels.** CUDA C is compiled ahead of time to an sm_61 cubin (an ELF file) with NVRTC. `nvp.h` parses the ELF,
   uploads the code, reads each kernel's register count, shared memory, parameter layout and spill instructions
   from its `.nv.info` sections, and refuses kernels it can't run safely.
5. **Launches.** Each launch is a hand-built QMD (queue meta data, version 02_01 on Pascal) plus a constant buffer
   holding the kernel parameters, referenced from a pushbuffer of compute-class methods. A host semaphore release at
   the end of a pushbuffer tells the CPU the work is done.

What it took to make this work on Pascal, and how each problem showed up, is in [porting-notes.md](porting-notes.md).
What changes between GPU generations is in [gpu-generations.md](gpu-generations.md). `engine/turing/nvt.h` is the
same API for Turing (driver 580, open kernel module), which runs the same engine unchanged.

## 2. One token = one prebuilt command buffer

The decode of one token is the same sequence of ~320 launches every time; only the token id and position change.
So the engine builds that pushbuffer once, and keeps the changing values in a small `State` struct in VRAM that the
kernels read. Generating N tokens is N GPFIFO entries pointing at the same pushbuffer, and the last kernel of a token
writes the chosen token back into `State` for the next one. The CPU never sits between two kernels of a token.

On the 1060 this alone is a large part of the 1.64x over llama.cpp on Qwen3-0.6B, where launches are a big share of
a 5 ms token.

## 3. Kernels for ternary weights on Pascal

Bonsai stores the 9B's weights as Q2_0: blocks of 64 weights with one fp16 scale and 2-bit codes (0..3 for
-1, 0, +1). The 27B uses PTQ1_0, which packs ternary digits at 1.75 bits per weight.

- **Matrix-vector (decode).** At load, weights are repacked into aligned per-row arrays so that a 64-weight block is
  one 16-byte load. Activations are quantised to int8 per 32 values after the model's Hadamard rotation, and permuted
  so that `(w >> 2s) & 0x03030303` feeds `dp4a` (four int8 multiply-adds in one instruction) directly; the code offset
  is removed with a precomputed `d_x * sum(q_x)`. Each warp computes 4 output rows, keeping the activation in
  registers across rows: 132-170 GB/s, against 76-80 GB/s for one row per warp. Over a whole 9B token the engine
  reads 2.55 GB in 17.5 ms, ~76% of the card's bandwidth.
- **Prep kernels.** Bonsai folds a Walsh-Hadamard rotation into every weight matrix (`prism.hadamard`), so every
  matmul input needs `x -> H(s * x)`. RMSNorm, the sign flip, a 4096-point fast Hadamard transform and int8
  quantisation are one kernel per matmul input.
- **The rest of Qwen3.5.** Three of every four layers (the model's
  `full_attention_interval` is 4) are Gated DeltaNet (a linear-attention recurrence with a
  128 x 128 state per head) with a short convolution; every fourth layer is ordinary attention. These kernels are
  fused where the data allows (convolution + DeltaNet update in one kernel).
- **Argmax in the head.** The output head computes its logits and a 64-bit `atomicMax` key at once, so greedy decoding
  never copies logits to the CPU.
- **Rules from Pascal.** No per-thread local arrays (they fault on this launch path), no register spills (the loader
  refuses them), fp16 arithmetic avoided (1/64 rate on sm_61).

## 4. Speculative decoding with the model's own MTP layer

Bonsai's MTP file carries one extra transformer layer trained to predict the token after next. The engine drafts 1
or 2 tokens with it, then runs the trunk on 2-3 columns in one pass: the weights are read once for all columns,
using multi-column variants of the matrix-vector kernels. The trunk checks each draft; output is identical to one
token at a time, by construction and in every test.

The hard part is the recurrent state: a rejected draft has already updated the DeltaNet and convolution state. Instead
of copying state, each layer keeps a ring of state slots indexed by position, so the slot of a rejected column is
simply never used. An adaptive controller picks 1 or 2 drafts per pass from measured acceptance and pass times. The
MTP layer is requantised from 8-bit to 4-bit at load (acceptance unchanged, 1.08-1.11x faster).

## 5. Prompts

Prompt tokens go through the model 16 at a time, so each weight read serves 16 tokens: a Q2_0 GEMM on `dp4a`, prep
kernels over 16 columns, attention tiled over the prompt with V staged in shared memory, and a DeltaNet kernel that
runs the recurrence across the 16 positions. A 256-token prompt takes 0.86 s (llama.cpp: 1.58 s). On Turing an int8
tensor-core version of the GEMM (`mma.m8n8k16`) is bit-identical to the `dp4a` one.

## 6. The server

`engine/bonsai/bonsai_serve.c` is the engine as a long-running process with a line protocol on stdin/stdout;
`serve.py` (standard library only) puts an OpenAI-style HTTP API in front of it: tokenizer and chat template from
the GGUF, streaming, sampling, stop strings, JSON-schema-constrained output, thinking on or off. A new request reuses
the longest token prefix still cached in the engine, and recurrent-state checkpoints let a chat continue from the
previous turn even when the template re-renders earlier messages.

K/V is fp16, which doubles the context that fits (32K by default for the 9B, 65K validated).

## 7. Many conversations on one copy of the weights

Decode is bound by reading weights, not by arithmetic, so k conversations can share each weight read: every
matrix-vector product of a pass runs the k agents' tokens as k columns (up to 4), and above 4 agents the trunk runs
as a 16-column GEMM. What stays per agent is small: a `State`, its recurrent state (~50 MB for the 9B) and its K/V.

- **Joins.** A newcomer's prompt is read in 16-token passes scheduled between decode passes under a time budget, so
  running conversations pause for at most ~0.2 s.
- **K/V layouts.** Either each agent owns its whole context (interactive mode: 8 x 8.7K), or all agents share one pool
  of 32-token blocks (throughput mode: 16 x 16K), where a request reserves its blocks when it starts and waits if the
  pool is short.
- **Shared prefixes.** System prompts are snapshotted once and reused by every agent.

## 8. Fitting the 27B in 6 GB

Bonsai-2-27B in PTQ1_0 is ~5.9 GB on disk. It fits on the 6 GB card because:

- the token embedding stays in host RAM (the row for each token is copied over);
- the weights go into arenas sized to the exact plan of the model's matrices, avoiding the 2 MiB rounding of large
  allocations;
- the DeltaNet state is updated in place in a single slot, with only the small convolution state double-buffered;
- K/V and attention scratch are allocated last, from whatever VRAM is left, which sets the context (~5.9K tokens).

The ternary codes are repacked on the GPU at load (14 GB/s), so a warm start takes 2-3 s.

## 9. Autotuning

`engine/bonsai/autotune.py` measures, per GPU + driver + model file: the largest context that fits (from VRAM
measured at two sizes), every speed knob one at a time in interleaved A/B rounds, decode speed at depth, and the
agent layouts. A setting is kept only if it is faster in every round by at least 1%, no language gets slower, and its
output matches the defaults (or splits only at a near-tie). The profile is a JSON file that `serve.py` loads at
start. See `engine/bonsai/AUTOTUNE.md`.

## 10. Building and rebuilding the kernels

`make` builds the host programs with gcc. The kernels ship as precompiled cubins (`engine/bonsai/bonsai_kernels.cubin`,
`engine/pascal/qwen3_kernels.cubin`), so no CUDA toolkit is needed. To change a kernel, rebuild them with NVRTC from
pip; version 12.6 reproduces the committed cubins byte for byte:

```bash
python3 -m venv .nvrtc && .nvrtc/bin/pip install "nvidia-cuda-nvrtc-cu12==12.6.*" "nvidia-cuda-runtime-cu12==12.6.*"
make cubin PY=.nvrtc/bin/python3          # rebuild in place
make check-cubin PY=.nvrtc/bin/python3    # rebuild in a scratch dir and compare
```

The first probe (`engine/pascal/probe.c`) and the Turing probes take PTX assembled with `ptxas`, which does need a
CUDA toolkit; nothing else does.
