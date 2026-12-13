# NCM bridge B0: verification and rollback cost on Bonsai-9B (GTX 1060)

Run 2026-12-12 16:41-16:44Z, commit 84de880, `run_lvb.sh` (laptop SUMMARY: `lvb_runs/20261212T1641Z/SUMMARY.md`).
Plan: `/mnt/project-files/ncm-bridge/plan.md` v3.2, step B0. Verification cost only, no drafter. k = drafts, k + 1 columns.
Numbers as relayed from the laptop runner (medians of 5).

## Results
- Adaptive MTP baseline (same prompts): 11.6-14.2 ms/token (70.7-85.9 tok/s), median 12.75 ms.
- c(k), short prompts, ms: k=1 31.0, 2 31.8, 3 32.5, 4 33.5, 8 38.4, 12 44.1, 16 79.9, 32 129.5. ~8K prompt: 41.2 to 164.7.
  - A long-verify pass has ~30 ms fixed cost (it is a batched prefill pass), then ~1.1 ms per extra column up to 13 columns.
  - The jump at k=16 is the chunking: 17 columns = a 16-column pass + a 1-column pass, each with the fixed cost
    (k=32 = 3 passes). A single pass of 17-33 columns would need a wider prefill tile (prefill is capped at 16).
  - For k <= 3 the decode path is cheaper (17.8 / 23.5 / 32.3 ms at 1 / 2 / 3 columns, earlier MTP probe).
- Argmax vs decode-path reference: identical everywhere except one prompt (table1) at k >= 12, column 9:
  top-2 gap 0.016, a near-tie between the 16-column GEMM and the decode mat-vec (same class as batched prefill).
- Save-and-replay rollback: restore 0.88-1.03 ms; replay of a + 1 columns is itself a prefill pass, so even a=0 costs ~29 ms;
  a=8 35.7, a=15 44.7, a=16 72.7, a=31 89.3 ms (short prompts); ~8K prompt 39.0-113.4. Continuation check 4/4 (except the near-tie prompt).
- Ring: full recurrent state 50.2 MiB, 0.89 ms per full-state copy (proxy: about +12 ms per pass at k=12, +15 ms at k=16); 45 slots fit at ctx 16384.
- Break-even accepted tokens per pass vs adaptive MTP (verify only): k=1 2.43, 4 2.63, 8 3.02, 12 3.46, 16 6.27, 32 10.16.

## What it means for the bridge
- Practical draft length on this engine: k <= 15 (one prefill-sized pass). Longer drafts need a wider single-pass tile.
- Rollback: the ring is cheaper than save-and-replay whenever a pass usually ends in a rejection (ring ~+12 ms every pass at k=12
  vs ~30-36 ms on each rejection). With the ring, a k=12 plan drafter needs about (44.1 + ~12) / 12.75 = ~4.4 accepted
  tokens per pass, i.e. ~3.4 accepted drafts on average, before any predictor cost.
- Exactness: a GEMM verifier is identical to decode except at near-ties, so mode L is "identical up to near-ties" unless the
  verifier uses the decode mat-vec kernels (which are much slower per column on Pascal).
