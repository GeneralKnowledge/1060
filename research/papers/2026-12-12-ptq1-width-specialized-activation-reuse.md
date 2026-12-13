# Width-specialized exact activation reuse for packed-ternary multi-agent decoding

**Status:** implementation proposal plus source-level guardrails; GPU results for the new widths are pending.  
**Target:** Ternary-Bonsai-2 9B, PTQ1_0, NVIDIA Pascal / GP106 (SM 6.1).  
**Date:** 2026-12-12.

## Abstract

Autoregressive decoding is commonly limited by repeatedly reading the model weights. When several independent conversations decode together, the same matrix is applied to several different activation vectors. This creates an opportunity to amortise a packed-weight read across columns while keeping each conversation's recurrent state private.

The 1060 research engine already has an exact PTQ1_0 row-per-lane kernel for 3- and 4-agent passes. It stages each pass's activation chunks in shared memory, reuses the packed ternary weight block across columns, and preserves the single-agent accumulation order. On the laptop, the large-matrix kernel time was reported to fall from 1,052 to 664 microseconds (37%); the measured end-to-end 9B throughput changes were smaller: 83.3 to 85.8 tok/s at three agents and 96.8 to 99.7 tok/s at four agents. The kernel outputs were bit-identical to the corresponding single-agent path. The mixed-width serving test still had sequence-level divergences elsewhere in the stack, so this is not a claim of universally identical multi-agent generation.

This note develops one narrow follow-on: widths five, six and seven currently use an eight-column kernel that computes unused columns. The existing device template is already parameterised by column count. We instantiate width-matched kernels and route each width to its own specialization, leaving the default unchanged. The hypothesis is that removing padded columns reduces register pressure, shared-memory use and redundant work enough to make 5–7-agent activation reuse competitive. It is explicitly unproven until the sm_61 cubin and laptop A/B gates pass.

## 1. The problem

For a weight matrix W, a single decode stream computes y = W x. With n independent active streams, the same matrix is applied to n different activation columns:

    Y = W X,   X = [x0, x1, ..., x(n-1)].

The arithmetic is still per column, but a naïve sequence of independent matrix-vector products can reread W for every stream. A batched GEMM amortises the read, but on Pascal the best batched path can change floating-point accumulation order and therefore change argmax decisions near ties. That matters when the engineering requirement is exact greedy decoding rather than merely similar logits.

For PTQ1_0, each block stores 128 ternary weights in 28 bytes. The decode path uses integer dot products (dp4a) against quantised activations, with per-block scale corrections. This representation is unusually suitable for a hand-written shared-weight kernel: the packed weight block is common to all columns, while each column has its own activation and scale data.

## 2. Existing exact kernel

The current gemv_ptq1rs<NC, 8, false, MODE> template in ptq1_kernels.cuh implements the row-per-lane path:

1. A CTA owns a tile of 32 output rows.
2. For each 32-block activation chunk, threads stage the quantised activation words and scale corrections for all columns into shared memory.
3. Each lane reads the packed PTQ1_0 weight blocks for its output row once, then applies those weights to each staged activation column.
4. Per-column integer partial sums are converted and combined using the same ordered reduction tree as the single-column k_ptq1d_r8 path.
5. MODE selects overwrite (set) or accumulation (add).

The shared staging is not a second copy of the weights and does not add persistent VRAM. It is CTA-local scratch. The dispatch remains restricted to PTQ1_0 matrices with K modulo 4096 equal to zero; other shapes fall back to the existing path.

The current 3- and 4-column wrappers are deliberately launched with a one-CTA-per-SM register bound because the compiler's default allocation spilled. The kernel audit script inspects registers, shared memory, local memory and spills from the sm_61 cubin.

## 3. Measured foundation and its limits

The existing width-3/4 path is the measured foundation:

| Measurement | Existing result |
|---|---:|
| Large 9B matrix kernel time, baseline to shared activation reuse | 1,052 to 664 microseconds |
| Kernel-time reduction | 36.9% |
| Three-agent end-to-end throughput | 83.3 to 85.8 tok/s |
| Four-agent end-to-end throughput | 96.8 to 99.7 tok/s |
| Persistent VRAM increase | none |
| Per-column kernel output vs single-agent reference | bit-identical |

The end-to-end gains are about 3%, not 37%. This gap is expected: only some matrix kernels benefit, and the complete decode pass also includes recurrent-state, attention, normalisation, launch and scheduling costs.

The existing mixed-width test recorded 15/22 exact prompts after the kernel change, with the remaining seven sequence splits not attributable to these row-reuse matrix kernels (including a split already present on two-column passes). The correct claim is therefore **bit-identical matrix-kernel outputs**, not “all multi-agent conversations always produce identical text.”

## 4. Follow-on hypothesis: specialise the column width

The old experimental mode for widths 5–8 selected NC=8 and passed ncol=w, discarding stores for columns w through 7. At widths 5–7 it still performed the unrolled work and allocated the shared staging for eight columns. Existing measurements found the padded width-8 path slower at five to seven columns; width eight was approximately even.

For the template, the statically allocated shared-memory footprint is:

    S(NC) = NC * (32*40*4 + 8*1*32*4) = 6144*NC bytes.

| Columns (NC) | Static shared memory |
|---:|---:|
| 5 | 30,720 B |
| 6 | 36,864 B |
| 7 | 43,008 B |
| 8 | 49,152 B |

The 5-, 6- and 7-column specialisations therefore avoid staging and accumulating unused columns. They also reduce the template's per-column accumulator arrays. This may reduce register pressure and improve occupancy, but shared-memory arithmetic alone cannot predict the result: registers, instruction scheduling, memory coalescing and the GPU's actual occupancy all matter.

### Change in this branch

- Added k_ptq1ra5_{set,add}, k_ptq1ra6_{set,add} and k_ptq1ra7_{set,add} wrappers using the existing template.
- Changed experimental BONSAI_AGENT_PTQ1_RS=2 dispatch to choose NC=w, rather than using the padded eight-column kernel for every width.
- Kept BONSAI_AGENT_PTQ1_RS=1 as the default for the already-measured 3–4-column path.
- Kept =2 opt-in. No default, model format, state layout or allocation changes.
- Added source-level tests for wrapper coverage, dispatch mapping and the shared-memory calculation.
- Corrected the kernel-audit launch-size prefix so k_ptq1ra* kernels are audited as 256-thread blocks rather than inheriting the generic k_ptq1 default of 128.

## 5. Required validation

The new path is not ready to be enabled by default. The next laptop run should be an interleaved A/B on the same model and prompt set:

1. Build the sm_61 cubin with the pinned NVRTC toolchain.
2. Run the kernel audit for k_ptq1ra5_* through k_ptq1ra8_*. Record registers, static shared memory, local memory, spills and theoretical occupancy. Any spill or build failure is a stop.
3. Compare BONSAI_AGENT_PTQ1_RS=0, =1 and =2 at widths 3, 4, 5, 6, 7 and 8. The expected improvement is only at widths 5–7; widths 3–4 must remain unchanged.
4. Compare every output column against the single-agent k_ptq1d_r8 / k_ptq1d_add_r8 reference. Require bitwise equality at the matrix output, not only matching generated token IDs.
5. Run the mixed-width sequence test and report exact / near-tie / genuine splits separately.
6. Measure aggregate and per-agent tok/s, p50/p95 token latency, VRAM, and the effect on the existing interactive/throughput profiles.

A positive result requires a repeatable end-to-end gain at one or more widths without new matrix-output differences, spills, extra persistent VRAM, or regressions at widths 3–4. If it does not win end to end, retain the source as an experiment or remove it; do not promote it based on theoretical occupancy.

## 6. Novelty and related work

The underlying operation WX is ordinary batched matrix multiplication. Reusing a weight tile across multiple activation columns is a standard GPU optimisation, and multi-sequence batching is established in LLM serving. This note does not claim to invent either.

The narrower engineering contribution worth documenting is the combination of:

- a packed, trained-ternary PTQ1_0 representation;
- a Pascal-compatible dp4a implementation with no tensor cores or CUDA framework dependency in the serving engine;
- activation staging across independent decode streams while preserving the single-stream per-column accumulation order;
- integration with private per-agent DeltaNet/convolution state and per-agent K/V;
- a width-specialisation experiment that tests whether avoiding padded columns recovers performance at intermediate batch widths.

A defensible research claim would require public source, exact reproduction instructions, full kernel/resource data, and measurements on at least one additional GPU generation. Until then, describe it as a measured implementation technique on one GP106 laptop, not a new general algorithm.

## 7. Reproduction pointers

- multi_agent.h: dispatch and the BONSAI_AGENT_PTQ1_RS modes.
- ptq1_kernels.cuh: the row-per-lane shared-activation kernel and width wrappers.
- kernel_audit.py: cubin resource and spill audit.
- multi_bench.py and run_multi.sh: multi-agent correctness and throughput harnesses.
- test_ptq1_rs_widths.py: source-level checks added with this experiment.

**No laptop build or GPU run is included in this change.** The new 5–7-column variants remain an unmeasured hypothesis pending explicit execution on the research machine.
