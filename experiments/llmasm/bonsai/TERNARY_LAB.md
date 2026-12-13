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

## Expectation before the run (kept for the record)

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

## Results (laptop, 243b230, 2026-12-08 ~18:45Z; FAILS=0)

All checks pass: A equals the CPU integer reference, and B, C, D, E are bit-identical to A on every tensor.
Median us per call (3 rounds, alternating order), time relative to A_r8 in brackets.

| 9B tensor | A_r8 (GB/s) | A_r4 | B_r8 / B_r4 | E_r8 / E_r4 | C best (rows/table) | D best |
|---|---|---|---|---|---|---|
| ffn_gate 12288x4096 | 87.8 (125) | 84.9 (0.97) | 1.10 / 1.09 | 1.09 / 1.03 | 185 us (32) 2.1x | 199 (32) 2.3x |
| ffn_up | 82.2 | 79.3 (0.97) | 1.13 / 1.10 | 1.13 / 1.06 | 168 (32) 2.0x | 174 (32) 2.1x |
| ffn_down 4096x12288 | 87.5 | 85.3 (0.98) | 1.19 / 1.13 | 1.29 / 1.09 | 159 (32) 1.8x | 182 (32) 2.1x |
| attn_qkv | 56.6 (130) | 54.2 (0.96) | 1.15 / 1.11 | 1.15 / 1.06 | 107 (32) 1.9x | 115 (32) 2.0x |
| ssm_out | 31.4 | 30.2 (0.96) | 1.26 / 1.15 | 1.15 / 1.07 | 63 (32) 2.0x | 67 (32) 2.1x |
| attn_k (small) | 10.3 | 10.3 | 1.00 / 1.03 | 1.02 / **0.77** | 18.1 1.8x | 18.1 1.8x |

27B (A/B/E only): ffn_gate A_r8 137.1 us (142 GB/s), A_r4 134.9, B 155.9/155.1, E 157.3/152.0; ffn_up similar;
ffn_down A_r8 178.6 (109 GB/s, 37% occupancy), A_r4 173.7, B 184.0/207.2, E 204.6/199.2.
D's table build: 2.6 us per activation (warm). Amortisation sweep C/D: best at 32 rows per table; 8 rows pays the
build, 128 rows doubles the registers and loses (C r16 2.4x+ slower than A).

### Reading

- **Nothing beats A at one column.** The decode mat-vec now reads 125-142 GB/s (most of what this GPU sustains), so
  it is bandwidth-bound: E halves the instructions but reads 21% more bytes and loses 3-9% (E_r4), i.e. E itself
  streams ~145-150 GB/s. At batch 1 on Pascal, bytes per token is the binding cost, and PTQ1_0's 1.75 bpw is
  within 3% of the floor (log2 3 = 1.585 bpw + the fp16 scale = 1.71 bpw).
- **LUTs lose 1.8-2.3x** at their best: ~1.6x the instructions plus 25% occupancy (33.5 KB table per CTA).
  Table build is negligible (2.6 us); amortising it over more rows does not help because the lookups themselves
  cost more than dp4a.
- **Free lead:** A_r4 is 2-4% faster than the engine's A_r8 on every 9B matrix, bit-identical for the 9B (K/128 a
  multiple of 32). Earlier end-to-end runs (before the shift-add fix) had r4 slower, so it needs an e2e check.
- **Where instruction cuts can still pay:** several columns per weight read (agents, MTP drafts, prefill). There
  the bytes are shared and the per-block decode is the issue cost (PTQ1 prefill GEMM is ~20% slower than Q2 for
  this reason). E would trade 21% more weight VRAM for that.

### Multi-column run (9d87ed2, 2026-12-08 ~18:52Z; ALL OK, every column bit-identical to one-column A)

F = E's 34-byte layout read Q2_0-style ((c >> 2t) & 0x03030303 shared by all columns, one accumulator per column).
Total us (per column) for A | E | F; GPU started warm (810 MHz), so compare within the table only.

| 9B tensor | 1 col | 2 cols (r4) | 4 cols (r4) | 8 cols (r2) |
|---|---|---|---|---|
| ffn_gate | 87.8 / 90.9 / 90.2 | 115.8 / 112.4 / **107.3** (0.93) | 201.5 / 201.6 / **195.9** (0.97) | 631.6 / 632.3 / 632.2 |
| ffn_up | 90.2 / 89.8 / 90.0 | 115.1 / 112.5 / **107.3** (0.93) | 198.2 / 196.6 / **191.8** (0.97) | 530.0 / 530.1 / 529.5 |
| ffn_down | 93.3 / 92.4 / 89.8 | 118.0 / 120.8 / **114.8** (0.97) | 207.3 / 210.3 / **198.6** (0.96) | 520.8 / 520.9 / 515.8 |
| attn_qkv | 64.2 / 62.5 / 62.0 | 81.5 / 81.6 / 78.6 (0.96) | 138.8 / 139.9 / 136.5 | 387.2 / 387.6 / 385.3 |
| ssm_out | 38.6 / 36.1 / 35.3 | 50.5 / 49.8 / 46.4 (0.92) | 81.7 / 79.4 / 75.9 (0.93) | 193.4 / 195.4 / 187.9 |

Occupancy: 1 col 100%, 2 cols 75%, 4 cols 50%, 8 cols 25% (123-128 registers, 42 KB staging).

### Conclusion of the lab

- The weight representation buys at most 3-8% (F at 2-4 columns), for 21% more weight VRAM. Under the user's
  metrics (active-weight VRAM and bytes per token count too) that is not worth a second format: **PTQ1_0 (A) stays**
  on Pascal for decode and agents.
- What actually limits several columns here is per-column work: each lane loads its own activations (one shared load
  per 4 weights per column) and runs one dp4a per 4 weights per column. 2 columns cost 1.3x one column, 4 columns
  2.3x, 8 columns 6-7x (register pressure). The lever for agents / MTP / prefill is activation reuse in the kernel
  structure (register tiles, broadcast loads), which the engine's GEMM and agent kernels already work on, not the
  weight encoding.
- Exactness held everywhere (5 single-column representations, 3 multi-column ones, 9B and 27B), which supports the
  hardware-aware selection framing: the same integer sums can be fed through whatever primitive a target has.
- Lead handed on: A with 4 rows per warp was 2-4% faster than the engine's 8 at one column (bit-identical on 9B
  shapes); needs an end-to-end check in the PTQ1_0 thread.

## Activation reuse across columns: exact row-per-lane kernels (2026-12-08 evening)

Problem: agent / MTP passes with 2-4 columns must stay bit-identical to solo decode, so the engine uses lane-per-block
mat-vecs (c2, vc3, vc4, vp3/vp4) whose lanes each read their own activations; at 4 columns they ran 1.37x slower than
the non-exact GEMM (g8w4), and 4 agents ran 73.9 tok/s exact vs 96 with the GEMM.

Idea: lane = row, all lanes of a warp on the same block, activations staged per 32-block chunk in shared memory and read
as broadcasts, each block decoded once for all columns. Bit-identical to solo decode (k_ptq1d_r8) because the kernel
replays the reference's float order exactly: each lane-sum acc_l (blocks l, l+32, l+64 in order) is a register "leaf",
and the 32 leaves are combined in the xor-butterfly's tree (pairs l, l^16 first); with KS warps splitting K the class
trees are merged in the same order ((T0+T4)+(T2+T6))+((T1+T5)+(T3+T7)). Python-checked (4000 random trials), and the
laptop bench checks every column's bits. Kernels: `k_ptq1rs{NC}k{KS}` (row-tiled weights) and `k_ptq1rsn{NC}k8`
(the engine's own layout: no second weight copy). `width_bench.c` / `run_width.sh`.

Laptop run 3 (3480b6a), us per pass, 9B; "exact" = every column bit-identical to solo:

| matrix | W=2 c2 / rsn2 / rs2 | W=3 vc3 / rsn3 / rs3 | W=4 vc4 (vp4) / **rsn4k8** / ~g8w4 | W=8 rsn8k8 / ~g8w4 |
|---|---|---|---|---|
| ffn_gate | 118 / 128 / 101 | 186 / 161 / 137 | 245 / **173** / 180 | 260 / 264 |
| ffn_up | 114 / 125 / 101 | 179 / 152 / 128 | 231 / **161** / 165 | 229 / 239 |
| ffn_down | 138 / 132 / 97 | 216 BAD / 156 / 123 | 347 BAD / **156** / 183 | 232 / 260 |
| attn_qkv | 77 / 89 / 71 | 116 / 105 / 90 | 149 / **111** / 117 | 164 / 167 |
| ssm_out | 41 / 54 / 45 | 61 / 59 / 54 | 80 / **63** / 65 | 94 / 94 |

(~g8w4 = the non-exact GEMM; rs* need the row-tiled copy; solo d_r8 ~85 us on ffn_gate.)

- At 4 columns the exact `rsn4k8` is 0.63x the engine's exact path on these five matrices (1052 -> 664 us) and slightly
  faster than the non-exact GEMM, on the same weights. At 8 columns `rsn8k8` is exact and matches g8w4.
- At 2 columns the engine layout version loses to c2; the tiled version wins (0.74-0.87x) but would need a second copy.
- Found on the way: the engine's `k_ptq1vp3/vp4` (9B ffn_down at 3-4 agents) are not bit-identical to solo (7357 / 9800
  values differ): FMA contraction differs because the row add is predicated. Reported to the PTQ1_0 thread.

### In agent mode (laptop A/B 2026-12-08, agentsrs-20261208T201736Z, 9B PTQ1_0)

`BONSAI_AGENT_PTQ1_RS` sends PTQ1_0 agent passes to `k_ptq1ra3/ra4/ra8` (the rsn kernels with add mode and a runtime
column count), inside the existing `ma_gemvc` dispatcher. Baseline = the default T <= 8 GEMM `k_ptq1g8w4`.

| | default (GEMM) | RS |
|---|---|---|
| 3 agents tok/s | 83.3 | 85.8 (+3.0%) |
| 4 agents tok/s | 96.8 | 99.7 (+3.0%) |
| 4 agents, 8-agent server (scale) | 96.9 | 99.8 |
| width 5 / 6 / 7 / 8 pass ms | 47.8 / 57.6 / 68.0 / 51.4 | 53.4 / 60.3 / 68.7 / 52.7 |
| 8 agents tok/s | 42.0 | 41.6 |
| multi_bench agents vs alone, exact / split | 11 / 11 | 15 / 7 |
| scale uniform-kernel exactness | 8/8 | 8/8 |

End to end the gain at 3-4 agents is +3%, not the kernel's 0.63x: that 0.63x was against the per-column-exact vc3/vc4
path, while the default is already the GEMM (the lab put rsn4 at ~0.95x of it, and mat-vecs are only part of a pass).
The remaining splits come from outside the mat-vecs (2-agent passes on the exact c2 kernel split at the same token).
At 5-7 columns ra8 loses (it computes all 8 columns), at 8 it ties. Default: RS=1 = widths 3-4 only; 2 = also 5-8.
