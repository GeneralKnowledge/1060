# Universal Inference Optimisation (UIO): where our existing work sits

*2026-12-13, v0.1. Track proposed by the user on 2026-12-13 (thread "Build model-agnostic inference optimisations").*

The question for this track is which of our results come from **removing duplicated or wasted work** (and so should carry to any weight format, including full precision), and which come from **how Bonsai's weights are stored**. The four groups are the user's.

**Evidence rule.** Every number below was measured on Bonsai (Q2_0 or PTQ1_0, mostly 9B) in our no-CUDA engine on the GTX 1060, unless marked *sim* or *projected*. "Transfers" means the *mechanism* does not depend on the weight format. Whether the *gain* carries to a full-precision model is a hypothesis until it is measured on one, which is priority 2 of this track.

## 1. Model-agnostic: the mechanism never touches the weights

| Work | What it removes | Best evidence so far | Limits on transfer |
|---|---|---|---|
| Shared-tile attention (STA, `BONSAI_AGENT_SHATT`, branch ic3som) | Re-reading the same shared K/V blocks once per agent | Laptop: 16 agents on a shared 64K context, 76.1 vs 20.3 tok/s (3.75x). Bit-identical sequences and states, on vs off, 76/80 with 4 unverified (harness gap). 1.8x at 8K, 3.74x at 64K | Needs attention over **shared physical** K/V blocks and the solo kernel's fixed split structure. Does nothing for recurrent layers |
| Shared prefix and context (prefix cache, pinned generations `PPIN`, `FOLLOW`) | Prefilling the same prefix again | Laptop: 16 agents x 3K sharing a system prompt, group admission 49.6 to 10.9 s, 16/16 exact (FOLLOW, now default). 64K shared context saves 6/14/30 GB of K/V at 4/8/16 agents | The fork point needs the **whole** model state there. Pure attention means K/V alone. A hybrid model also needs a recurrent-state snapshot (50 MB on the 9B) |
| Paged K/V and admission control (`BONSAI_AGENT_PAGED`, VRAM admission) | Reserving a full context per agent | Laptop: 16 x 16K fits in 6 GB, 16/16 exact, 207 tok/s at width 16. Correlated load needs at least 8K of pool per agent for interactive use | None from the weights. Block size and pool policy are tuned per GPU |
| Chunked, fused and adaptive prefill (`ACHUNK`, `AFUSE`, 150 ms budget) | Stalling running agents while a new prompt is prefilled | Laptop: running agents lose about 7% during a join (fused) instead of 70 to 78% (chunk-each) | The kernels are per-position invariant here. Another engine has to show the same thing before claiming the same exactness |
| Lockstep multi-agent decode (shared weight read per pass) | Reading all the weights once per agent per token | Laptop: 9B 8 agents 170, 16 agents 207 tok/s, against about 61 for one agent | Model-agnostic as batching. The size of the gain scales with how bandwidth-bound decode is, so a full-precision model should gain *more* per extra agent |
| Scheduling: work-conserving scheduler (`BONSAI_AGENT_SCHED`), EAS | Idle GPU and interactive work stuck behind background work | Laptop: the scheduler could not help while 64K decode passes took 0.5 s. EAS is *sim* only (direct p95 6.6 vs 59 s at 8x load, timing model) | Purely policy. Its value depends on pass times, which is model-dependent |
| Tool and ability composition, contracts (PR 39, PR 40) | Nothing at the kernel level: work above the model | CPU tests, conformance fixtures | Fully independent of the model's numerics |
| Multimodal specialists (PR 34) | Using the big model for jobs a small specialist does | Cloud test pass, laptop run pending | Fully independent of the model's numerics |
| Autotuner (per GPU, driver and model profile) | Hand-tuned configurations | Laptop: ND=1 +14% on the server | The method transfers. The tuned values do not |

## 2. Transfers and may matter *more* with larger or full-precision models

These are group 1 items whose payoff grows with the cost per token:

- **Shared context and prefix computation.** The prefill saved per shared token is proportional to model FLOPs, so it grows with model size and with precision (fp16 GEMMs do more work per token than our int8 DP4A).
- **EAS + CCI.** The more each pass costs, the more poor batching and idle gaps cost. The Phase 4 experiment is still design-only.
- **K/V compression** (8-bit rotated K/V, branch 0olwcf, PR 33). Laptop: 32K PPL +0.22%, top-1 99.8%. The user's review cites 99.3% top-1 through 120K. This is lossy and opt-in, and it is independent of the weight format: a full-precision model with a long context can be bound by K/V, not by its weights.
- **Heterogeneous compute** (27B planner + 9B workers, multimodal specialists, CPU orchestration). The 27B planner run was paused at about 2 tok/s on the CPU. The idea transfers, but the measured version did not pay off on this laptop.

## 3. Transfers, but each model needs its own version

| Work | Evidence | What has to be redone per model |
|---|---|---|
| MTP (adaptive, 2 drafts, 32K draft vocabulary) | Laptop: 9B 92.6 vs 61.4 tok/s, identical ids | A compatible draft head |
| DFlash drafting | 5.69 tokens per pass on maths, 5.45 on code editing; the end-to-end gain is *projected*, not measured | A trained drafter plus hidden-state access |
| DeltaNet state handling (one in-place slot, checkpoints, state copy at forks) | Laptop: exact prefix and checkpoint reuse | Only for hybrid or recurrent models |
| Custom GEMM and mat-vec kernels (DP4A prefill GEMM, g16w4, width-specialised kernels) | Laptop: 256-token TTFT 0.86 s against llama.cpp's 1.56 s | Shapes, data types, hardware |
| Adaptive layer precision, sensitivity maps | TinyStories lab, 9B map planned | Per-model calibration |
| Per-64 activation scales in agent mode (lossy; the user made it the agent-mode default for Q2_0 on 12-13, PR 43, not merged yet) | Laptop: 4 agents 1.13x, GSM8K and code unchanged | Tied to int8 activation formats |

## 4. Tied to the quantised representation

- PTQ1_0 ternary packing, repacking and unpacking kernels (PR 32), the ternary execution lab.
- Q2_0-specific per-64 scaling and the 2-bit DP4A format.
- Quantisation-specific activation formats (int8 rounding with 32 or 64 scales).
- The 27B Q8 K/V blocker: the 8-bit split-attention kernels needed for GQ=6.
- PR 36's width-specialised PTQ1 activation-reuse kernels. The *idea* (one weight load for many columns) is group 1, but the implementation is PTQ1-specific, and the measured gain was +1.4 to +2.8%.

## What this means for the track

- The strongest group-1 results (STA, FOLLOW, paged K/V, lockstep decode) are all **host-side planning plus attention over shared blocks**. Apart from STA's attention kernel, none of them touch a weight kernel. Shared prefill (priority 1) is of the same kind: a planner change that reuses kernels already proven exact.
- Every group-1 claim so far rests on one hybrid, ternary model. Two things would show the principle is universal: the same toggles on a model without recurrent layers, and a gain on full-precision weights (priority 2). The laptop can only do that with a small full-precision model, and our engine currently runs only Bonsai.
- Hybrid models are the *harder* case for sharing: K/V can be shared after the fact, but recurrent state cannot. So a mechanism that works exactly on Bonsai should be easier, not harder, on a pure transformer. Late joining (below) is the clearest example.
