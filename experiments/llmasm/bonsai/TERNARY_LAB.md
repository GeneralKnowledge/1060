# Precomputed ternary execution lab (2026-12-08)

Thread "Cut GPU work per token for ternary Bonsai". Question: can a different representation of a ternary
matrix make y = W x cheaper on the GTX 1060 (sm_61) than the engine's PTQ1_0 shift-add decode, with
**bit-identical outputs** and no expanded (int8 / fp16) weight copy?

Files: `ternary_lab.cu` (kernels, own cubin, not part of the engine), `ternary_lab.c` (bench),
`run_ternary_lab.sh` (one laptop run, ~5-8 min, output `~/littlebit-runs/tlab-*/SUMMARY.md`).

## Why exactness is free here

The engine already quantises activations to int8 per 32-block. Per 32-weight sub-block it computes the
integer `s = sum code_i * q_i` (code = trit + 1), then a fixed float tail. Integer sums do not depend on
order, so every variant computes the same `s` its own way and keeps the float tail, the lane -> (row, block)
assignment and the warp reduction unchanged. The bench compares every variant's output bits with A.
For C and D the chunk-outer loop still adds each row's blocks in A's order (needs K/128 to be a multiple of 32:
true for the 9B FFN, K = 4096 and 12288).

## Variants

| | Kernel | Weights per 128 | Per 4 weights (inner loop) |
|---|---|---|---|
| A | `k_tl_a_r*` = engine `k_ptq1d_r*` | 28 B base-3 | 2 shift-add, 2 AND, 1 PRMT, 1 dp4a, 1 LDS |
| B | `k_tl_b_r*` two planes P/N | 32 B + 2 B scale | 2 x (shift, AND), 2 dp4a (select + add), 1 LDS |
| C | `k_tl_c_r1..r16` 4-weight subset LUT, built per CTA | 32 B + 2 B | 2 x (extract nibble, address, LDS.S16, add) |
| D | `k_tl_d_r1..r16` same LUT, built once per activation (`k_tl_build`), copied per CTA | 32 B + 2 B | as C |
| E | `k_tl_e_r*` 2-bit codes pre-positioned for dp4a | 32 B + 2 B | 1 AND, 1 dp4a, 1 LDS |

C/D table: for each 4 activations, the 16 subset sums as int16; 32 blocks (4096 activations) per chunk =
32 KB, laid out so lane l only reads column l: every lookup is bank-conflict-free whatever the indices.
`s = sum L[P nibble] - L[N nibble] + sum q`. R = rows per warp; rows sharing one table = 8 R (8 to 128).

## Static instruction counts (cloud: NVRTC 12.6 + ptxas, sm_61; no spills, no local memory)

Lane instructions per 128 weights per row (SASS between first and last dot/lookup):

| | regs (R=8) | per 128 weights | vs A | table cost per 128 weights per row |
|---|---|---|---|---|
| A | 32 | ~228 | 1.00 | - |
| B | 40 | ~236 | 1.04 | - |
| E | 32 | ~126 | **0.55** | - |
| C | 80 | ~360 | 1.58 | build 159 instr x 512 tasks per chunk = ~318 / R |
| D | 87 | ~360 | 1.58 | copy ~20 / R + `k_tl_build` once per token (~2.5K warp instructions per chunk) |

Occupancy: A/B/E are limited by staging, C/D by the 33.5 KB table (2 CTAs = 16 warps per SM, 25%).

## What I expect (to be replaced by the laptop numbers)

- The LUT does not beat dp4a on Pascal: dp4a already does 4 multiply-adds in one instruction, while a lookup needs
  index extraction, an address and a load for the same 4 weights, and ternary needs two lookups (P and N).
  Bigger groups don't fit: 8-weight tables are 256 KB per chunk, the 81-entry ternary 4-weight table 166 KB
  (48 KB per CTA). T-MAC wins on CPUs because one vector shuffle does 16-32 lookups; Pascal has no such
  instruction (PRMT selects bytes from only 8).
- E is the candidate: about 45% fewer instructions, 21% more bytes. If A is issue-bound (it reads 90-130 GB/s
  of ~190), E should be faster on the big FFN matrices; if both end up bandwidth-bound, A's smaller size wins.
- Not built: popcount (needs binary activations: lossy), 4/8-weight pattern dictionary (27B trits are uniform
  1/3 with no repeats beyond chance, 2026-12-06), register-held tables via warp shuffles (a shuffle per lookup is
  dearer than a conflict-free LDS).

## Prior art and what carries over (2026-12-08 review)

- **RSR, ICML 2025** (Dehghankar et al., arXiv 2411.06360): Four-Russians in the transposed orientation. Per block of
  k output rows, inputs are bucketed by their k-bit weight pattern (rows sorted offline, permutation + 2^k segment
  bounds stored), each bucket summed once, then a 2^k x k pattern product (RSR++: O(2^k)). Ternary = two binary
  matrices. Cost ~n^2/log n adds. Baselines are plain C++, NumPy, PyTorch (fp, cuBLAS); no low-bit SIMD/dp4a kernel.
  Fit with our engine: exact (integer), but each 32-input sub-block has its own activation scale, so to preserve our
  current computation exactly every bucket pass must restart every 32 inputs (a constraint of exact preservation, not
  of RSR itself). That caps the reuse at 32 inputs per 2^k-entry
  reduction (k <= 4-5 useful), where the dp4a path already costs ~1 instruction per 4 weights; the permutation
  indices also add log2(K) bits per input per k rows. Not built for now; it would need one activation scale per
  long vector (a lossy engine change, parked by the identical-output rule).
- **T-MAC / bitnet.cpp TL1/TL2**: activation tables (TL2: 3 weights -> 4-bit index + sign bit, 1.67 bpw) read with
  pshufb / tbl, i.e. 16-32 lookups per instruction. This is variant C/D; GPUs have no in-register shuffle table
  (PRMT selects from 8 bytes), so each lookup is a shared load plus address work.
- **Tritium** (software project, results 2026-08-25): {pos, neg} u64 masks per 64 weights, exact i32 accumulation,
  bit-identical across oracle, SIMD and RTL. Same representation as B (and E's byte count).

Portable principle being tested: the cheapest exact primitive for "sum 4 selected int8 values" differs by target.
GPUs with a 4-way int8 dot (Pascal+, AMD dot4) -> pre-shape the weights so the dot instruction is fed with minimal
work (E). CPUs with byte shuffles -> activation tables (T-MAC, bitnet.cpp). Multiplier-free hardware -> planes
(Tritium). Targets with neither (e.g. a GPU without packed int8 dot) are where C/D could win. Second architecture: the iPhone
Metal kernel lab (ixOS PR 541), after checking what packed integer dot the Apple GPU family really has and what the
compiler emits; same weights, activations, per-32 scales, float order and bit-exactness requirement.

## Results

Pending the laptop run.
